"""Item statistics and sparse session-based item-to-item retrieval."""

from functools import lru_cache

import numpy as np
from numba import njit

import walks
from history import DAY, WINDOW

ITEM_NAMES = """visitors views favorites messages age silence v1h v6h v1d v3d v7d
f1d f7d m1d m7d last_fav last_msg trend group_rank city_rank""".split()
(
    NUSER,
    VIEW,
    FAV,
    MSG,
    AGE,
    SILENCE,
    V1H,
    V6H,
    V1D,
    V3D,
    V7D,
    F1D,
    F7D,
    M1D,
    M7D,
    LFAV,
    LMSG,
    TREND,
    GRANK,
    LRANK,
) = range(len(ITEM_NAMES))
NI = len(ITEM_NAMES)
NEVER = 31 * DAY
LIMIT = 100


@njit(cache=True)
def time_penalties():
    # The source has whole seconds. A shared table avoids repeated fractional
    # powers in nested loops without rounding times or changing the formulas.
    gaps = np.empty((7 * DAY + 1, 3), np.float64)
    for d in range(len(gaps)):
        gaps[d, 0] = (1 + d / 900) ** 0.38
        gaps[d, 1] = (1 + d / 7200) ** 0.22
        gaps[d, 2] = (1 + d / 86400) ** 0.45
    steps = np.empty(33, np.float64)
    for j in range(len(steps)):
        steps[j] = (1 + j / 12) ** 0.65
    return gaps, steps


@njit(cache=True)
def event_penalties(time, cut):
    result = np.empty((len(time), 2), np.float64)
    for k in range(len(time)):
        if time[k] < cut:
            result[k, 0] = (1 + (cut - time[k]) / 259200) ** 0.45
            result[k, 1] = (1 + (cut - time[k]) / 86400) ** 0.65
    return result


@njit(cache=True)
def shortlist(values):
    # Only sort the part of the list that can enter the top 100. Include
    # all ties at the boundary, preserving the original traversal order.
    size = len(values)
    if size <= 2 * LIMIT:
        return np.argsort(-values, kind="mergesort")[:LIMIT]
    threshold = np.partition(values, size - LIMIT)[size - LIMIT]
    keep = np.flatnonzero(values >= threshold)
    return keep[np.argsort(-values[keep], kind="mergesort")[:LIMIT]]


@lru_cache(maxsize=1)
def tables():
    return time_penalties()


def index(ptr, item, time, event, end, cut, loc):
    return (
        *index_core(ptr, item, time, event, end, cut, loc),
        *tables(),
        event_penalties(time, cut),
    )


@njit(cache=True)
def index_core(ptr, item, time, event, end, cut, loc):
    """Build inverted lists of unique buyers; keep the latest touch for each pair."""
    n = len(loc)
    stats = np.zeros((n, NI), np.float32)
    stats[:, SILENCE] = NEVER
    stats[:, LFAV] = NEVER
    stats[:, LMSG] = NEVER
    owner = np.full(n, -1, np.int32)
    counts = np.zeros(n + 1, np.int32)
    # First pass also computes as-of item counters.
    for u in range(len(end)):
        for j in range(ptr[u], end[u]):
            i = item[j]
            dt = cut - time[j]
            a = stats[i]
            if owner[i] != u:
                owner[i] = u
                counts[i + 1] += 1
            a[AGE] = max(a[AGE], dt)
            a[SILENCE] = min(a[SILENCE], dt)
            if event[j] == 0:
                a[VIEW] += 1
                a[V1H] += dt <= 3600
                a[V6H] += dt <= WINDOW
                a[V1D] += dt <= DAY
                a[V3D] += dt <= 3 * DAY
                a[V7D] += dt <= 7 * DAY
            elif event[j] == 1:
                a[FAV] += 1
                a[F1D] += dt <= DAY
                a[F7D] += dt <= 7 * DAY
                a[LFAV] = min(a[LFAV], dt)
            else:
                a[MSG] += 1
                a[M1D] += dt <= DAY
                a[M7D] += dt <= 7 * DAY
                a[LMSG] = min(a[LMSG], dt)
    stats[:, NUSER] = counts[1:]
    iptr = np.cumsum(counts).astype(np.int32)
    slots = iptr[:-1].copy()
    visitors = np.empty(iptr[-1], np.int32)
    touch = np.empty(iptr[-1], np.int32)
    owner[:] = -1
    for u in range(len(end)):
        for j in range(end[u] - 1, ptr[u] - 1, -1):
            i = item[j]
            if owner[i] != u:
                k = slots[i]
                visitors[k] = u
                touch[k] = j
                slots[i] = k + 1
                owner[i] = u
    # Keep the most recent neighbors for very high-degree items.
    for i in range(n):
        lo, hi = iptr[i], iptr[i + 1]
        if hi - lo > 32:
            idx = np.argsort(-time[touch[lo:hi]], kind="mergesort")[:160]
            visitors[lo : lo + len(idx)] = visitors[lo:hi][idx]
            touch[lo : lo + len(idx)] = touch[lo:hi][idx]
        a = stats[i]
        # Retrieval prior only. Weights can be corrected by the second stage.
        recent = a[V6H] + 0.35 * a[V1D] + 0.12 * a[V3D] + 0.035 * a[V7D]
        intent = 2 * a[F1D] + 0.5 * a[F7D] + 5 * a[M1D] + 1.35 * a[M7D]
        a[TREND] = (recent + intent + 0.006 * a[VIEW] + 0.20 * a[MSG]) / (
            1 + a[SILENCE] / DAY
        ) ** 0.65
    order = np.argsort(-stats[:, TREND], kind="mergesort").astype(np.int32)
    nloc = np.max(loc) + 1
    start = np.zeros(nloc + 1, np.int32)
    for l in loc:
        start[l + 1] += 1
    start = np.cumsum(start).astype(np.int32)
    local = np.empty(n, np.int32)
    ranks = np.zeros(nloc, np.int32)
    for k, i in enumerate(order):
        l = loc[i]
        local[start[l] + ranks[l]] = i
        ranks[l] += 1
        stats[i, LRANK], stats[i, GRANK] = ranks[l], k + 1
    graph = walks.graph(ptr, item, time, event, end, cut, n)
    return stats, iptr, visitors, touch, order, start, local, graph


PAIR_NAMES = """my_views my_favs contacted last_touch first_touch fav_age last_view
my_views_6h my_views_1d recency_rank anchor_co anchor_weight anchor_after
anchor_intent co_count co_weight co_sqrt_pop co_recent co_fav co_msg
co_peak seed_count min_gap
similar_users similar_peak similar_favorites similar_messages similar_recent
strong_matches co_contact co_contact_norm co_exact_transition
last_gap max_gap fav_rank before_msg after_msg latest_session
weighted_knn knn_contact knn_peak knn_recent""".split()
(
    MYV,
    MYF,
    BAN,
    LAST,
    FIRST,
    FAGE,
    LVIEW,
    MY6,
    MY24,
    RANK,
    ACO,
    AW,
    AFTER,
    AI,
    CO,
    CW,
    ADJ,
    CRECENT,
    CFAV,
    CMSG,
    PEAK,
    NSEED,
    GAP,
    USIM,
    UBEST,
    UFAV,
    UMSG,
    UREC,
    STRONG,
    BOTH,
    BRATE,
    NEXT,
    LASTGAP,
    MAXGAP,
    FRANK,
    BMSG,
    AMSG,
    SESSION,
    KNN,
    KMSG,
    KPEAK,
    KREC,
) = range(len(PAIR_NAMES))
NP = len(PAIR_NAMES)
CONTEXT_NAMES = """same_city city_share user_events user_distinct user_favs user_msgs
user_recent anchor_age anchor_users anchor_actions category_logical_id
view_rate favorite_rate message_rate recent_message_rate momentum newest_gap
co_cosine anchor_cosine retrieval_score
knn_lift my_span time_to_anchor my_fav_share item_repeat_rate my_repeat_share
user_contact_rate my_fav_to_view last_msg_ratio anchor_favorite anchor_contact
relative_knn relative_retrieval relative_sim relative_co relative_msg
rank_knn rank_co rank_sim""".split()
NF = NI + NP + len(CONTEXT_NAMES)
FEATURES = ITEM_NAMES + PAIR_NAMES + CONTEXT_NAMES + walks.PATH_NAMES + walks.EXTRA_NAMES
FULL = len(FEATURES)


@njit(cache=True)
def add(i, marked, touched, size):
    if not marked[i]:
        marked[i] = True
        touched[size] = i
        size += 1
    return size


@njit(cache=True)
def profile(u, a, ptr, item, time, event, end, cut, loc, pairs, marked, touched, city, seeds):
    size = 0
    nseed = 1
    seeds[0] = a
    nf = nm = recent = 0
    session = True
    latest_message = -1
    for j in range(end[u] - 1, ptr[u] - 1, -1):
        i = item[j]
        dt = cut - time[j]
        gap = time[j + 1] - time[j] if j + 1 < end[u] else dt
        if gap > 1800 and j + 1 < end[u]:
            session = False
        b = pairs[i]
        if latest_message >= 0 and latest_message - dt <= 0 and dt - latest_message <= 600:
            b[BMSG] = 1
        b[SESSION] += session
        if not marked[i]:
            size = add(i, marked, touched, size)
            b[LAST] = dt
            b[LASTGAP] = min(3600, gap)
            b[RANK] = size
            if i != a and nseed < len(seeds):
                seeds[nseed] = i
                nseed += 1
        b[FIRST] = dt
        city[loc[i]] += 1
        recent += dt <= WINDOW
        if event[j] == 0:
            b[MAXGAP] = max(b[MAXGAP], min(gap, 3600))
            b[MYV] += 1
            b[MY6] += dt <= WINDOW
            b[MY24] += dt <= DAY
            if b[LVIEW] == 0:
                b[LVIEW] = dt
        elif event[j] == 1:
            nf += 1
            b[MYF] += 1
            if b[FAGE] == 0:
                b[FRANK] = nf
                b[FAGE] = dt
        else:
            nm += 1
            latest_message = dt
            b[BAN] = 1
    if nm > 0:
        msg = -1
        for j in range(ptr[u], end[u]):
            if event[j] == 2:
                msg = cut - time[j]
            if msg >= 0 and msg - (cut - time[j]) <= 600:
                pairs[item[j], AMSG] = 1
    return size, nseed, nf, nm, recent


@njit(cache=True)
def expand(
    u,
    a,
    cut,
    ptr,
    item,
    time,
    event,
    end,
    seeds,
    nseed,
    pairs,
    marked,
    touched,
    size,
    stats,
    iptr,
    visitors,
    touch,
    neighbor_seen,
    seed_seen,
    stamp,
    gaps,
    discount,
):
    """Accumulate directed and symmetric evidence around neighboring users' visits."""
    for s in range(nseed):
        seed = seeds[s]
        strength = 1.0 if s == 0 else 0.8 / (1 + 0.24 * s)
        strength *= 1 + 0.45 * (pairs[seed, MYF] > 0) + 0.75 * pairs[seed, BAN]
        strength /= (1 + pairs[seed, LAST] / DAY) ** 0.5
        denom = np.sqrt(3 + min(160, stats[seed, NUSER]))
        seed_stamp = stamp
        cap = 160 if s == 0 else 64
        for k in range(iptr[seed], min(iptr[seed + 1], iptr[seed] + cap)):
            v = visitors[k]
            if u == v:
                continue
            j = touch[k]
            stamp += 1
            # At most 12 preceding and 12 following events, never crossing the cut.
            for step in range(1, 25):
                z = j + (step + 1) // 2 if step % 2 == 1 else j - step // 2
                if z < ptr[v] or z >= end[v]:
                    continue
                i = item[z]
                if i == seed or i == a or neighbor_seen[i] == stamp:
                    continue
                gap = abs(time[j] - time[z])
                if gap > 7 * DAY:
                    continue
                neighbor_seen[i] = stamp
                size = add(i, marked, touched, size)
                b = pairs[i]
                w = 1.0 / (gaps[gap, 0] * (1 + 0.12 * abs(z - j)) * discount[z, 0])
                if event[z] == 2:
                    b[CMSG] += w
                elif event[z] == 1:
                    b[CFAV] += w
                if s == 0:
                    b[ACO] += 1
                    b[AW] += w
                    b[AFTER] += time[z] > time[j]
                    b[AI] += event[z] > 0
                if seed_seen[i] != seed_stamp:
                    seed_seen[i] = seed_stamp
                    b[NSEED] += 1
                if b[CO] == 0 or gap < b[GAP]:
                    b[GAP] = gap
                b[CO] += 1
                b[CW] += w * strength
                b[ADJ] += w * strength / denom
                b[CRECENT] += cut - time[z] <= DAY
                b[PEAK] = max(b[PEAK], w * strength)
        stamp += 1
    return size, stamp


@njit(cache=True)
def score(b, x, same, share):
    familiarity = 0.0
    if b[RANK] > 0:
        familiarity = 2.3 * (1 + 1.6 * (b[MYF] > 0) + 0.27 * np.log1p(b[MYV]))
        familiarity /= (1 + b[LAST] / (2 * DAY)) ** 0.45 * (1 + 0.025 * b[RANK])
    i2i = (
        2.5 * b[ADJ]
        + 0.45 * b[PEAK]
        + 0.12 * b[AW]
        + 0.12 * b[NSEED]
        + 0.42 * b[CMSG]
        + 0.09 * b[CFAV]
    )
    i2i /= (2 + x[NUSER]) ** 0.16
    i2i += (0.17 * b[USIM] + 0.48 * b[UMSG] + 0.16 * b[UFAV] + 0.35 * b[BOTH] + 0.08 * b[NEXT]) / (
        3 + x[NUSER]
    ) ** 0.21
    pop = (
        0.028 * np.log1p(x[TREND])
        + 0.12 / (1 + 0.018 * x[GRANK])
        + 0.05 * same / (1 + 0.04 * x[LRANK])
    )
    return familiarity + (i2i + pop) * (1 + 0.28 * same + 0.38 * share)


@njit(cache=True)
def neighbors(
    u,
    cut,
    ptr,
    item,
    time,
    event,
    end,
    seeds,
    nseed,
    pairs,
    marked,
    touched,
    size,
    iptr,
    visitors,
    touch,
    similarity,
    pivot,
    shared,
    contact,
    visit_list,
    gaps,
    steps,
    discount,
):
    # Combine evidence from several seeds before scanning each neighbor only once.
    count = 0
    for s in range(nseed):
        seed = seeds[s]
        degree = iptr[seed + 1] - iptr[seed]
        base = (1 + 0.7 * pairs[seed, BAN] + 0.3 * (pairs[seed, MYF] > 0)) / (1 + 0.14 * s)
        base /= (1 + degree / 20) ** 0.3
        for k in range(iptr[seed], min(iptr[seed + 1], iptr[seed] + (160 if s == 0 else 64))):
            v = visitors[k]
            if u == v:
                continue
            j = touch[k]
            if shared[v] == 0:
                visit_list[count] = v
                count += 1
                pivot[v] = j
            shared[v] += 1
            if pairs[seed, BAN] and event[j] == 2:
                contact[v] += 1
            similarity[v] += base * (1 + 0.3 * event[j]) / (1 + (cut - time[j]) / DAY) ** 0.35
    for p in range(count):
        v = visit_list[p]
        j = pivot[v]
        activity = end[v] - ptr[v]
        strength = similarity[v] / (1 + activity / 15) ** 0.52
        # The second score favors specialists with several matching interests.
        knn = (similarity[v] ** 1.7) / (1 + activity / 8) ** 0.85
        for z in range(max(ptr[v], j - 24), min(j + 33, end[v])):
            gap = abs(time[j] - time[z])
            if gap > 7 * DAY:
                continue
            i = item[z]
            size = add(i, marked, touched, size)
            b = pairs[i]
            w = strength / (gaps[gap, 1] * steps[abs(j - z)])
            kernel = knn / (gaps[gap, 2] * discount[z, 1])
            b[KNN] += kernel
            b[KMSG] += kernel * (event[z] == 2)
            b[KPEAK] = max(b[KPEAK], kernel)
            b[KREC] += kernel * (cut - time[z] <= WINDOW)
            b[USIM] += w
            b[UBEST] = max(b[UBEST], w)
            b[UFAV] += w * (event[z] == 1)
            b[UMSG] += w * (event[z] == 2)
            b[UREC] += w * (cut - time[z] <= WINDOW)
            b[STRONG] += shared[v] >= 2
            b[BOTH] += contact[v] * (event[z] == 2)
            b[BRATE] += w * contact[v] * (event[z] == 2)
            b[NEXT] += z == j + 1
        shared[v], contact[v], similarity[v] = 0, 0, 0.0
    return size


@njit(cache=True)
def relative_features(X):
    # Within-slate strength makes the same raw count comparable across groups.
    if len(X) == 0:
        return
    base = NI + NP
    for j, col in enumerate((base + 20, base + 19, NI + USIM, NI + ADJ, MSG)):
        values = X[:, col]
        mx = np.max(values)
        for k in range(len(X)):
            X[k, base + 31 + j] = values[k] / (mx + 1e-6)
    for j, col in enumerate((base + 20, NI + ADJ, NI + USIM)):
        rank = np.argsort(-X[:, col], kind="mergesort")
        for r, k in enumerate(rank):
            X[k, base + 36 + j] = r + 1 if X[k, col] > 0 else 101


@njit(cache=True)
def extra_ranks(X):
    base = NF + walks.NW
    for j, col in enumerate((NF + walks.SUMSIM, base, base + 2, base + 30)):
        pos = np.argsort(-X[:, col], kind="mergesort")
        for r, k in enumerate(pos):
            X[k, base + 4 + j] = r + 1 if X[k, col] > 0 else 101


@njit(cache=True, nogil=True)
def batch(query, ptr, item, time, event, end, cut, loc, cat, idx, enhanced=True):
    stats, iptr, visitors, touch, order, start, local, graph, gaps, steps, discount = idx
    walk = walks.scratch(len(loc), len(end))
    reverse = (iptr, visitors, touch)
    geo = np.zeros((len(start), 2), np.int32)
    n = len(loc)
    pairs = np.zeros((n, NP), np.float32)
    marked = np.zeros(n, np.bool_)
    touched = np.empty(n, np.int32)
    city = np.zeros(len(start), np.int32)
    seeds = np.zeros(16, np.int32)
    neighbor_seen = np.zeros(n, np.int64)
    seed_seen = np.zeros(n, np.int64)
    similarity = np.zeros(len(end), np.float32)
    pivot = np.empty(len(end), np.int32)
    shared = np.zeros(len(end), np.int32)
    contact = np.zeros(len(end), np.int32)
    visit_list = np.empty(160 + 15 * 64, np.int32)
    stamp = 1
    scores = np.empty(n, np.float64)
    X = np.empty((len(query) * LIMIT, FULL), np.float32)
    candidates = np.empty(len(query) * LIMIT, np.int32)
    boundaries = np.zeros(len(query) + 1, np.int32)
    cursor = 0
    for q in range(len(query)):
        u, a, t, _ = query[q]
        size, nseed, nf, nm, recent = profile(
            u, a, ptr, item, time, event, end, cut, loc, pairs, marked, touched, city, seeds
        )
        distinct = size
        n_events = end[u] - ptr[u]
        size, stamp = expand(
            u,
            a,
            cut,
            ptr,
            item,
            time,
            event,
            end,
            seeds,
            min(nseed, 9),
            pairs,
            marked,
            touched,
            size,
            stats,
            iptr,
            visitors,
            touch,
            neighbor_seen,
            seed_seen,
            stamp,
            gaps,
            discount,
        )
        if enhanced:
            size = neighbors(
                u,
                cut,
                ptr,
                item,
                time,
                event,
                end,
                seeds,
                nseed,
                pairs,
                marked,
                touched,
                size,
                iptr,
                visitors,
                touch,
                similarity,
                pivot,
                shared,
                contact,
                visit_list,
                gaps,
                steps,
                discount,
            )
        size = walks.paths(u, graph, reverse, walk, marked, touched, size)
        size = walks.propagate(u, graph, reverse, walk, marked, touched, size, pairs, RANK)
        for k in range(min(n, LIMIT + nm + 1)):
            size = add(order[k], marked, touched, size)
        l = loc[a]
        for k in range(start[l], min(start[l + 1], start[l] + 60)):
            size = add(local[k], marked, touched, size)
        m1 = f1 = 0
        since = NEVER
        for j in range(ptr[u], end[u]):
            if event[j] == 2:
                since = cut - time[j]
                m1 += since <= DAY
                geo[loc[item[j]], 0] += 1
            if event[j] == 1:
                f1 += cut - time[j] <= DAY
                geo[loc[item[j]], 1] += 1
        valid = 0
        pool = np.empty(size, np.int32)
        for k in range(size):
            i = touched[k]
            b = pairs[i]
            if i == a or b[BAN] > 0:
                continue
            pool[valid] = i
            scores[valid] = score(b, stats[i], loc[i] == l, city[loc[i]] / n_events)
            boost = (b[KNN] + 2 * b[KMSG] + b[KREC]) / (2 + stats[i, NUSER]) ** 0.30
            scores[valid] += (
                0.11 * boost + 0.11 * np.log1p(stats[i, M1D]) + 0.035 * np.log1p(stats[i, F1D])
            )
            if b[MYF] > 0:
                scores[valid] += 1.5
            y = walk[0][i]
            degree = stats[i, NUSER]
            local_prior = 1 + 0.25 * (loc[i] == l) + 0.5 * city[loc[i]] / n_events
            walk_score = y[walks.MASS] + y[walks.FRESH] + y[walks.MSG] + 0.5 * y[walks.FAV]
            scores[valid] += local_prior * (
                4 * walk_score / np.sqrt(2 + degree)
                + 0.06 * y[walks.FROMMSG]
                + 0.08 * y[walks.COMMON]
                + 2.5 * y[walks.RELAY] / np.sqrt(2 + degree)
            )
            if b[RANK] > 0:
                scores[valid] += 0.80 / (1 + 0.012 * b[RANK])
            valid += 1
        ranking = shortlist(scores[:valid])
        for k in range(min(valid, LIMIT)):
            j = ranking[k]
            i = pool[j]
            b, x = pairs[i], stats[i]
            candidates[cursor] = i
            row = X[cursor]
            row[:NI], row[NI : NI + NP] = x, b
            side = row[NI + NP :]
            side[0], side[1] = loc[i] == l, city[loc[i]] / n_events
            side[2], side[3], side[4], side[5], side[6] = n_events, distinct, nf, nm, recent
            side[7], side[8], side[9], side[10] = cut - t, stats[a, NUSER], pairs[a, MYV], cat
            side[11] = x[V1D] / (1 + min(24, x[AGE] / 3600))
            side[12] = (x[FAV] + 0.5) / (x[VIEW] + 8)
            side[13] = (x[MSG] + 0.25) / (x[VIEW] + 12)
            side[14] = (x[M1D] + 0.15) / (x[V1D] + 6)
            side[15] = (x[V6H] + 1) / (x[V3D] + 4)
            side[16] = abs(x[AGE] - stats[a, AGE])
            side[17] = b[ADJ] / np.sqrt(2 + x[NUSER])
            side[18] = b[ACO] / np.sqrt((2 + stats[a, NUSER]) * (2 + x[NUSER]))
            side[19] = scores[j]
            side[20] = b[KNN] / (1 + x[NUSER]) ** 0.45
            side[21] = b[FIRST] - b[LAST]
            side[22] = abs(cut - t - b[LAST]) if b[RANK] else NEVER
            side[23] = b[MYF] / (1 + nf)
            side[24] = x[VIEW] / (1 + x[NUSER])
            side[25] = b[MYV] / n_events
            side[26] = nm / (1 + distinct)
            side[27] = b[FAGE] - b[LVIEW] if b[MYF] else 0
            side[28] = (1 + x[M1D]) / (3 + x[M7D])
            side[29], side[30] = pairs[a, MYF], pairs[a, BAN]
            y = walk[0][i]
            row[NF : NF + walks.NW] = y
            z = row[NF + walks.NW :]
            z[0] = y[walks.MASS] / np.sqrt(3 + x[NUSER])
            z[1] = y[walks.MSG] / (0.01 + y[walks.MASS])
            z[2] = y[walks.RELAY] / np.sqrt(3 + x[NUSER])
            z[3] = y[walks.RMSG] / (0.001 + y[walks.RELAY])
            z[8] = (cut - time[ptr[u]]) / DAY
            z[9], z[10] = m1, f1
            z[11], z[12] = geo[loc[i], 0], geo[loc[i], 1]
            z[13] = b[FRANK] / (1 + nf)
            z[14] = x[NUSER] / (1 + x[AGE] / DAY)
            z[15] = x[SILENCE] * (1 + x[NUSER]) / (DAY + x[AGE])
            z[16] = (x[M7D] + 0.15) / (6 + x[V7D])
            z[17] = (x[M1D] + 0.05) / (1 + x[V1D])
            z[18] = (x[F7D] + 0.3) / (6 + x[V7D])
            z[19] = (n_events - nf - nm) / (1 + distinct)
            z[20] = b[LAST] - x[SILENCE] if b[RANK] else NEVER
            z[21] = since
            z[22] = recent / n_events
            z[23], z[24] = graph[5][i, 0], graph[5][i, 1]
            z[25] = distinct / n
            z[26] = n
            z[27] = abs(np.log1p(x[AGE]) - np.log1p(stats[a, AGE]))
            z[28] = x[V6H] / (1 + min(6, x[AGE] / 3600))
            z[29] = (x[AGE] - x[SILENCE]) / 3600
            z[30] = (x[MSG] + 0.2) / (2 + x[NUSER])
            z[31:36] = graph[5][i, 2:7]
            z[36] = min(x[LMSG], x[LFAV])
            z[37] = graph[5][i, 7]
            cursor += 1
        boundaries[q + 1] = cursor
        relative_features(X[boundaries[q] : cursor])
        extra_ranks(X[boundaries[q] : cursor])
        for k in range(size):
            i = touched[k]
            walk[0][i, :] = 0
            geo[loc[i], :] = 0
            pairs[i, :] = 0
            city[loc[i]] = 0
            marked[i] = False
    return X[:cursor], candidates[:cursor], boundaries

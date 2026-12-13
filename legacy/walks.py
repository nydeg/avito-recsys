"""Bounded diffusion through the historical buyer–item graph.

All indices are local to one catalogue group. A user is connected to each
touched item exactly once, with its latest time and strongest known action.
"""

import numpy as np
from numba import njit

from history import DAY

PATH_NAMES = """diffusion diffusion_max diffusion_contacts diffusion_favorites diffusion_fresh
common_intent from_contact from_favorite similarity_peak similarity_sum
relay relay_max relay_contacts relay_count repeat_neighbors similarity_recent""".split()
(
    MASS,
    PEAK,
    MSG,
    FAV,
    FRESH,
    COMMON,
    FROMMSG,
    FROMFAV,
    MAXSIM,
    SUMSIM,
    RELAY,
    RMAX,
    RMSG,
    RCOUNT,
    REPEAT,
    NEAR,
) = range(len(PATH_NAMES))
NW = len(PATH_NAMES)
EXTRA_NAMES = """diffusion_adjusted diffusion_contact_share relay_adjusted
relay_contact_share overlap_rank graph_rank relay_rank contact_rank
user_days user_contacts_1d user_favorites_1d location_contacts location_favorites
favorite_recency_rank item_exposure_rate normalized_inactivity contact_rate_7d
contact_rate_1d favorite_rate_7d personal_return_rate candidate_last_action_lag
latest_contact_lag user_recent_share item_fresh_contacts item_fresh_favorites
group_fraction group_scale log_age_match opening_velocity observed_hours
message_share peer_contact_density peer_repeated_interest
peer_profile_length peer_high_intent peer_favorite_density
peak_intent_age message_visitor_share""".split()


@njit(cache=True)
def graph(ptr, item, time, event, end, cut, n):
    # CSR by buyer; within a row, sort by most recent touch first.
    slot = np.full(n, -1, np.int32)
    starts = np.zeros(len(end) + 1, np.int32)
    ids = np.empty(len(item), np.int32)
    age = np.empty(len(item), np.int32)
    signal = np.empty(len(item), np.int8)
    repeats = np.empty(len(item), np.int32)
    weight = np.empty(len(item), np.float32)
    peer = np.zeros((n, 9), np.float32)
    count = 0
    for v in range(len(end)):
        m = 0
        f = 0
        for j in range(end[v] - 1, ptr[v] - 1, -1):
            i = item[j]
            if slot[i] < starts[v]:
                slot[i] = count
                ids[count] = i
                age[count] = cut - time[j]
                signal[count] = 0
                repeats[count] = 0
                count += 1
            ix = slot[i]
            signal[ix] = max(signal[ix], event[j])
            repeats[ix] += 1
            if event[j] == 2:
                m += 1
                peer[i, 0] += cut - time[j] <= 21600
            if event[j] == 1:
                f += 1
                peer[i, 1] += cut - time[j] <= 21600
        starts[v + 1] = count
        degree = count - starts[v]
        for j in range(starts[v], count):
            i = ids[j]
            b = peer[i]
            b[2] += m / (degree + 2)
            b[3] += repeats[j] >= 2
            b[4] += np.log1p(degree)
            b[5] += m > 0
            b[6] += f / (degree + 2)
            b[7] += signal[j] == 2
            b[8] += 1
            weight[j] = (
                1 + 0.32 * (repeats[j] > 1) + 0.54 * (signal[j] == 1) + 1.55 * (signal[j] == 2)
            ) / np.sqrt(1 + age[j] / (DAY * 2))
    for i in range(n):
        if peer[i, 8]:
            peer[i, 2:8] /= peer[i, 8]
    return starts, ids[:count], age[:count], signal[:count], weight[:count], peer


@njit(cache=True)
def scratch(n, users):
    return (
        np.zeros((n, NW), np.float32),
        np.zeros((users, 5), np.float32),
        np.empty(users, np.int32),
        np.zeros(n, np.bool_),
        np.empty(n, np.int32),
    )


@njit(cache=True)
def paths(u, g, reverse, work, marked, touched, size):
    starts, ids, age, signal, weights, _ = g
    iptr, visitors, touch = reverse
    features, people, active, seeded, seeds = work
    ns = 0
    # Allocate space in the profile to older favorites and prior contacts.
    for j in range(starts[u], starts[u + 1]):
        if ns >= 48:
            break
        if j - starts[u] >= 28 and signal[j] == 0:
            continue
        i = ids[j]
        seeds[ns] = i
        seeded[i] = True
        ns += 1
    # Co-visitation probabilities are accumulated once per buyer. A match on a
    # very popular item carries less evidence than a match on a niche one.
    count = 0
    for j in range(starts[u], starts[u + 1]):
        i = ids[j]
        if not seeded[i]:
            continue
        deg = iptr[i + 1] - iptr[i]
        value = weights[j] / (1 + 0.024 * (j - starts[u])) / (3 + deg) ** 0.65
        limit = 120 if signal[j] else 60
        for k in range(iptr[i], min(iptr[i + 1], iptr[i] + limit)):
            v = visitors[k]
            if v == u:
                continue
            b = people[v]
            if b[1] == 0:
                active[count] = v
                count += 1
            b[0] += value
            b[1] += 1
            b[2] += value * (signal[j] == 2)
            b[3] += value * (signal[j] == 1)
            b[4] += age[j] <= DAY
    for j in range(ns):
        seeded[seeds[j]] = False
    for a in range(count):
        v = active[a]
        b = people[v]
        degree = starts[v + 1] - starts[v]
        mass = b[0] / (degree + 4) ** 0.77
        sim = b[1] / np.sqrt((4 + degree) * (4 + ns))
        for j in range(starts[v], min(starts[v + 1], starts[v] + 72)):
            i = ids[j]
            # Older low-intent interactions at the tail add little evidence.
            if j - starts[v] >= 32 and signal[j] == 0:
                continue
            if not marked[i]:
                touched[size] = i
                marked[i] = True
                size += 1
            x = features[i]
            value = mass * weights[j]
            x[MASS] += value
            x[PEAK] = max(x[PEAK], value)
            x[MSG] += value * (signal[j] == 2)
            x[FAV] += value * (signal[j] == 1)
            x[FRESH] += value * (age[j] <= DAY)
            x[COMMON] += b[2] * (signal[j] == 2)
            x[FROMMSG] += b[2] * weights[j]
            x[FROMFAV] += b[3] * weights[j]
            x[MAXSIM] = max(x[MAXSIM], sim)
            x[SUMSIM] += sim
            x[REPEAT] += b[1] >= 2
            x[NEAR] += value * (b[4] > 0) * (age[j] <= DAY)
        people[v, :] = 0
    return size


@njit(cache=True)
def propagate(u, g, reverse, work, marked, touched, size, personal, rank_col):
    # Move through a second, bounded set of intermediate items to reach ads
    # with no direct common buyer. Never use the requesting buyer as a bridge.
    starts, ids, age, signal, weights, _ = g
    iptr, visitors, _ = reverse
    features, people, active, _, _ = work
    keys = np.zeros(12, np.float64)
    bridges = np.full(12, -1, np.int32)
    for k in range(size):
        i = touched[k]
        if personal[i, rank_col] or features[i, MASS] == 0:
            continue
        value = features[i, MASS] / np.sqrt(4 + iptr[i + 1] - iptr[i])
        if value <= keys[-1]:
            continue
        j = 11
        while j > 0 and value > keys[j - 1]:
            keys[j], bridges[j] = keys[j - 1], bridges[j - 1]
            j -= 1
        keys[j], bridges[j] = value, i
    count = 0
    for j in range(12):
        i = bridges[j]
        if i < 0:
            break
        for k in range(iptr[i], min(iptr[i + 1], iptr[i] + 32)):
            v = visitors[k]
            if u == v:
                continue
            if people[v, 1] == 0:
                active[count] = v
                count += 1
            people[v, 1] += 1
            people[v, 0] += keys[j]
    for a in range(count):
        v = active[a]
        value = people[v, 0] / np.sqrt(starts[v + 1] - starts[v] + 6)
        for j in range(starts[v], min(starts[v + 1], starts[v] + 26)):
            i = ids[j]
            if not marked[i]:
                touched[size] = i
                marked[i] = True
                size += 1
            x = features[i]
            z = value * weights[j]
            x[RELAY] += z
            x[RMAX] = max(x[RMAX], z)
            x[RMSG] += z * (signal[j] == 2)
            x[RCOUNT] += 1
        people[v, :] = 0
    return size

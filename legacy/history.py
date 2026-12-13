"""One catalogue group at a time. Future labels are built separately."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numba import njit

from prepare import ANCHOR, GROUP, PARTS, QT, USER, check

DAY = 86400
WINDOW = DAY // 4


@dataclass
class Group:
    gid: int
    category: int
    ids: np.ndarray
    loc: np.ndarray
    users: np.ndarray
    ptr: np.ndarray
    item: np.ndarray
    time: np.ndarray
    event: np.ndarray
    query: np.ndarray


def read_block(path, cols, sort):
    if not path.exists():
        return np.empty((0, cols), np.int32)
    raw = np.fromfile(path, np.int32).reshape(-1, cols)
    frame = pl.DataFrame(raw, orient="row")
    return frame.sort([frame.columns[s] for s in sort]).to_numpy(order="c")


def groups(work, selected=None):
    info = pl.read_parquet(work / "groups.parquet").sort("g")
    query = pl.read_parquet(work / "requests.parquet").join(info, on=GROUP)
    queries = {
        k[0]: q.select(USER, ANCHOR, QT, "qid").to_numpy()
        for k, q in query.partition_by("g", as_dict=True).items()
    }
    cats = info[GROUP[0]].rank(method="dense").to_numpy()
    for b in range(PARTS):
        if selected is not None and b not in selected:
            continue
        # The sort fixes tie breaks at identical event times regardless of input order.
        h = read_block(work / f"h{b}.bin", 6, [0, 1, 3, 4, 2])
        cat = read_block(work / f"items{b}.bin", 4, [0, 1])
        hkeys, ckeys = h[:, 0].copy(), cat[:, 0].copy()
        for g in np.unique(hkeys):
            left, right = np.searchsorted(hkeys, [g, g + 1])
            rows = h[left:right]
            a, z = np.searchsorted(ckeys, [g, g + 1])
            ids = cat[a:z, 1].copy()
            loc = np.unique(cat[a:z, 2], return_inverse=True)[1].astype(np.int32)
            item = index_items(ids, rows[:, 2])
            check(np.array_equal(ids[item], rows[:, 2]), "Item index mismatch")
            p = np.r_[0, np.flatnonzero(np.diff(rows[:, 1])) + 1, len(rows)].astype(np.int32)
            users = rows[p[:-1], 1].copy()
            q = np.empty((0, 4), np.int32)
            if g in queries:
                x = queries[g]
                q = np.column_stack(
                    (
                        np.searchsorted(users, x[:, 0].astype(np.int32)),
                        np.searchsorted(ids, x[:, 1].astype(np.int32)),
                        x[:, 2] // 10**6,
                        x[:, 3],
                    )
                ).astype(np.int32)
                check(
                    np.array_equal(users[q[:, 0]], x[:, 0])
                    and np.array_equal(ids[q[:, 1]], x[:, 1]),
                    "Request keys not found",
                )
            yield Group(
                int(g),
                int(cats[g]),
                ids,
                loc,
                users,
                p,
                item,
                rows[:, 3].copy(),
                rows[:, 4].copy(),
                q,
            )


@njit(cache=True)
def bounds(ptr, time, cut):
    # Exclusive end of every user's visible history.
    end = ptr[1:].copy()
    for u in range(len(end)):
        j = end[u]
        while j > ptr[u] and time[j - 1] >= cut:
            j -= 1
        end[u] = j
    return end


@njit(cache=True)
def make_targets(ptr, item, time, event, end, cut, n_items):
    """Last 6h view, then DISTINCT eligible first contacts in [cut,cut+24h)."""
    prev = np.full(n_items, -1, np.int32)
    q = np.empty((len(end), 4), np.int32)
    positives = np.empty(len(item), np.int32)
    offsets = np.zeros(len(end) + 1, np.int32)
    n = 0
    nq = 0
    allq = 0
    ties = 0
    for u in range(len(end)):
        anchor = -1
        at = cut - WINDOW - 1
        for j in range(end[u] - 1, ptr[u] - 1, -1):
            if time[j] < cut - WINDOW or time[j] < at:
                break
            if event[j] == 0:
                if anchor >= 0:
                    ties += 1
                    break
                anchor = item[j]
                at = time[j]
        if anchor < 0:
            continue
        allq += 1
        if end[u] == ptr[u + 1] or time[end[u]] >= cut + DAY:
            continue
        for j in range(ptr[u], end[u]):
            if event[j] == 2:
                prev[item[j]] = u
        for j in range(end[u], ptr[u + 1]):
            if time[j] >= cut + DAY:
                break
            i = item[j]
            if event[j] == 2 and i != anchor and prev[i] != u:
                positives[n] = i
                prev[i] = u
                n += 1
        if n > offsets[nq]:
            q[nq, 0], q[nq, 1], q[nq, 2], q[nq, 3] = u, anchor, at, nq
            nq += 1
            offsets[nq] = n
    return q[:nq].copy(), offsets[: nq + 1].copy(), positives[:n].copy(), allq, ties


@njit(cache=True)
def check_views(query, ptr, item, time, event):
    for u, a, t, _ in query:
        found = False
        for j in range(ptr[u + 1] - 1, ptr[u] - 1, -1):
            if time[j] < t:
                break
            if event[j] == 0:
                if time[j] > t:
                    return False
                if item[j] == a:
                    found = True
        if not found:
            return False
    return True


@njit(cache=True)
def describe(query, offsets, pos, ptr, item, time, event, end, cut, n_items):
    first = np.full(n_items, cut, np.int32)
    for j in range(len(item)):
        i = item[j]
        if time[j] < first[i]:
            first[i] = time[j]
    # Number of queries, targets, previously seen, favorites, new to whole system.
    res = np.zeros(9, np.int64)
    res[0], res[1] = len(query), len(pos)
    for u, _a, _t, k in query:
        for i in pos[offsets[k] : offsets[k + 1]]:
            seen, fav, recent, msg = False, False, False, False
            for j in range(ptr[u], end[u]):
                if item[j] == i:
                    seen = True
                    fav |= event[j] == 1
                    recent |= time[j] >= cut - WINDOW
                    msg |= event[j] == 2
            res[2] += seen
            res[3] += fav
            res[4] += first[i] == cut
            res[5] += recent
            res[6] += msg
            res[7] += first[i] >= cut - DAY and first[i] < cut
            res[8] += first[i] >= cut - WINDOW and first[i] < cut
    return res


@njit(cache=True)
def index_items(ids, keys):
    # All keys are known, signed int32. A sentinel in the INDEX permits every id.
    size = 1
    while size < 2 * len(ids):
        size *= 2
    table = np.full(size, -1, np.int32)
    for i, x in enumerate(ids):
        p = x & (size - 1)
        while table[p] != -1:
            p = (p + 1) & (size - 1)
        table[p] = i
    out = np.empty(len(keys), np.int32)
    for j, x in enumerate(keys):
        p = x & (size - 1)
        while table[p] != -1 and ids[table[p]] != x:
            p = (p + 1) & (size - 1)
        assert table[p] != -1
        out[j] = table[p]
    return out

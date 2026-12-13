"""Validate all sources. Redistribute one bounded item partition at a time."""

import json

import numpy as np
import polars as pl
from polars import col as C

META = ["microcat_id", "location_id", "region_id"]
ITEM, USER = "item_id", "user_id"
TIME = "event_time_offset_us"
EVENT = "event_type"
ANCHOR = "anchor_item_id"
QT = "anchor_view_offset_us"
REQUEST = ["request_id", USER, ANCHOR, QT]
GROUP = [META[0], META[2]]
TYPES = {"view": 0, "favorite": 1, "first_text_message": 2}
NA = -2147483648
PARTS = 48
RAW = ["u", "id", "t", "e", "m", "l", "r"]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")


def sources(src):
    parts = sorted(src.glob("history_part_*.parquet"))
    if len(parts) == 0:
        parts = [src / "history.parquet"]
    else:
        check(not (src / "history.parquet").exists(), "Provide history once")
        numbers = sorted(int(p.stem.split("_")[-1]) for p in parts)
        check(numbers == list(range(1, len(parts) + 1)), "Missing/duplicate part")
    return parts


def scatter(frame, by, work, prefix):
    """Fixed-width temporary files. Each row is a sequence of native int32."""
    for key, block in (
        frame.with_columns(by.alias("_b"))
        .partition_by("_b", as_dict=True, maintain_order=False)
        .items()
    ):
        with (work / f"{prefix}{key[0]}.bin").open("ab") as out:
            block.drop("_b").to_numpy(order="c").tofile(out)


def catalogue(src, work, log):
    cat = pl.read_parquet(src / "catalog.parquet").select(ITEM, *META)
    log["catalog_rows"] = cat.height
    log["catalog_nulls"] = cat.null_count().row(0, named=True)
    check(not any(cat[c].null_count() for c in [ITEM, *META[:2]]), "Invalid catalog keys")
    check(cat[META[2]].min() > NA, "Reserved region code")
    log["catalog_distinct"] = {c: cat[c].n_unique() for c in cat.columns}
    check(log["catalog_distinct"][ITEM] == cat.height, "Nonunique item_id")
    log["ambiguous_locations"] = (
        cat.group_by(META[1]).agg(C(META[2]).n_unique()).filter(C(META[2]) > 1).height
    )
    groups = cat.drop_nulls().group_by(GROUP).len().sort(GROUP).with_row_index("g")
    log["groups"] = groups.height
    log["small_groups"] = groups.filter(C("len") < 11).height
    log["largest_catalog_group"] = groups["len"].max()
    # Distribute large groups evenly to cap memory on skewed data.
    sizes = np.zeros(PARTS, np.int64)
    bucket = np.empty(groups.height, np.int32)
    for g, n in groups.sort(["len", "g"], descending=[True, False]).select("g", "len").iter_rows():
        b = sizes.argmin()
        sizes[b] += n
        bucket[g] = b
    groups = groups.with_columns(pl.Series("b", bucket))
    groups.write_parquet(work / "groups.parquet")
    scatter(cat.fill_null(NA), C(ITEM) % PARTS, work, "cat")
    return groups


def requests(src, work, log):
    frames = []
    for name in ["requests", "requests_extra"]:
        q = pl.read_parquet(src / f"{name}.parquet").select(REQUEST)
        log[name] = dict(
            rows=q.height,
            unique_users=q[USER].n_unique(),
            unique_anchors=q[ANCHOR].n_unique(),
            nulls=q.null_count().row(0, named=True),
            min_time=q[QT].min(),
            max_time=q[QT].max(),
        )
        check(not any(q.null_count().row(0)), f"Nulls in {name}")
        check(
            q["request_id"].n_unique() == q.height and q["request_id"].str.len_chars().min() > 0,
            "Bad request id",
        )
        check(
            q[QT].min() >= -21600 * 10**6 and q[QT].max() < 0 and (q[QT] % 10**6).max() == 0,
            "Request timestamps",
        )
        frames.append(q)
    main, extra = frames
    check(main.join(extra, on=REQUEST, how="anti").height == 0, "Main is not a subset of extra")
    meta = (
        pl.read_parquet(src / "catalog.parquet")
        .filter(C(ITEM).is_in(extra[ANCHOR].unique().implode()))
        .rename({ITEM: ANCHOR})
    )
    q = extra.with_row_index("qid").join(meta, on=ANCHOR, how="left")
    check(not any(q.null_count().row(0)), "Unmapped anchors")
    check(q.unique([USER, *GROUP]).height == extra.height, "Duplicate request key")
    q.write_parquet(work / "requests.parquet")
    return q


def partition_history(src, work, log):
    log["parts"] = {}
    daily = np.zeros((28, 3), dtype=np.int64)
    log["time_min_s"], log["time_max_s"] = 0, -28 * 86400
    cols = [USER, ITEM, TIME, EVENT, *META]
    nulls = dict.fromkeys(cols, 0)
    for path in sources(src):
        n = 0
        for data in (
            pl.scan_parquet(path)
            .select(cols)
            .collect_batches(chunk_size=500_000, engine="streaming")
        ):
            for k, v in data.null_count().row(0, named=True).items():
                nulls[k] += v
            check(not any(nulls[c] for c in cols[:-1]), "Null value outside region")
            check(data[META[2]].min() is None or data[META[2]].min() > NA, "Reserved region code")
            check((data[TIME] % 10**6).max() == 0, "Subsecond timestamp")
            frame = data.with_columns(
                (C(TIME) // 10**6).cast(pl.Int32),
                C(EVENT).replace_strict(TYPES, return_dtype=pl.Int32),
                C(META[2]).fill_null(NA),
            ).cast(pl.Int32)
            frame.columns = RAW
            lo, hi = frame["t"].min(), frame["t"].max()
            check(lo >= -28 * 86400 and hi < 0, "Out-of-range timestamp")
            log["time_min_s"] = min(lo, log["time_min_s"])
            log["time_max_s"] = max(hi, log["time_max_s"])
            ix = (frame["t"].to_numpy() // 86400 + 28) * 3 + frame["e"].to_numpy()
            daily += np.bincount(ix, minlength=84).reshape(28, 3)
            scatter(frame, C("id") % PARTS, work, "raw")
            n += frame.height
        log["parts"][path.name] = n
        print("Read", path.name, n)
    log["history_nulls"] = nulls
    log["events"] = dict(zip(TYPES, daily.sum(axis=0).tolist(), strict=True))
    log["daily_view_fav_msg"] = daily.tolist()
    log["users"] = (
        pl.scan_parquet(sources(src)).select(C(USER).n_unique()).collect(engine="streaming").item()
    )


def compact(work, groups, q, log):
    def read_bin(prefix, fields):
        p = work / f"{prefix}{part}.bin"
        if not p.exists():
            return pl.DataFrame(schema={f: pl.Int32 for f in fields})
        data = np.fromfile(p, np.int32).reshape(-1, len(fields))
        p.unlink()
        return pl.DataFrame(data, schema=fields, orient="row")

    def add(key, count):
        log[key] = log.get(key, 0) + int(count)

    # Partition by item, so duplicates and prior messages coincide across files.
    for part in range(PARTS):
        cat = read_bin("cat", [ITEM, *META]).join(groups, on=GROUP, how="left").rename({ITEM: "id"})
        valid = cat.filter(C("g").is_not_null()).select(
            "id", C(META[1]).alias("l"), C("g").cast(pl.Int32), "b"
        )
        scatter(valid.select("g", "id", "l", "b"), C("b"), work, "items")
        raw = read_bin("raw", RAW)
        clean = raw.unique(maintain_order=False)
        add("exact_duplicate_rows", raw.height - clean.height)
        del raw
        add("unique_history_items", clean["id"].n_unique())
        msgs = clean.filter(C("e") == 2)
        add("repeat_messages", msgs.height - msgs.unique(["id", "u"]).height)
        del msgs
        df = clean.join(cat.drop("len"), on="id", how="left")
        del clean, cat
        add("outside_catalog", df[META[0]].null_count())
        add("catalog_null_region_events", (df[META[2]] == NA).sum())
        add("active_items_with_history", df.filter(C("g").is_not_null())["id"].n_unique())
        for x, y in zip("mlr", META, strict=True):
            add("changed_" + y, (df[x] != df[y]).sum())
        v = df.filter(C("g").is_not_null())
        del df
        recent = v.filter((C("e") == 0) & (C("t") >= -21600))
        recent = recent.join(
            q.filter(C(ANCHOR) % PARTS == part).select(ANCHOR, USER, QT),
            left_on=["id", "u"],
            right_on=[ANCHOR, USER],
            how="inner",
        )
        anchored = recent.filter(C("t") == C(QT) // 10**6).unique(["id", "u"])
        add("exact_anchor_views", anchored.height)
        for x, y in zip("mlr", META, strict=True):
            add("anchor_changed_" + y, (anchored[x] != anchored[y]).sum())
        rows = v.select(C("g").cast(pl.Int32), "u", "id", "t", "e", "b").unique()
        add("same_key_different_meta", v.height - rows.height)
        add("usable_events", rows.height)
        scatter(rows, C("b"), work, "h")
        if part % 8 == 7:
            print("Checked item partitions", part + 1, "/", PARTS)
    check(log["exact_anchor_views"] == q.height, "Missing anchor in history")


def prepare(src, work, reports):
    work.mkdir(parents=True, exist_ok=True)
    check(not any(work.iterdir()), "Use a new empty cache directory")
    log = {}
    groups = catalogue(src, work, log)
    q = requests(src, work, log)
    partition_history(src, work, log)
    compact(work, groups, q, log)
    print({k: v for k, v in log.items() if k != "daily_view_fav_msg"})
    save(reports / "audit.json", log)
    (work / "ready").touch()

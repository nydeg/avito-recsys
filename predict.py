"""Batch inference at T=0. Same graph kernels and feature order as training.
Run from repository root; no target labels or historical training pools required.
"""
from pathlib import Path
import argparse, sys, os, gc, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from numba import njit

DAY = 86400
MICRO = 1_000_000
KEY = ["user_id", "microcat_id", "region_id"]
ANCHOR = "anchor_item_id"
ANCHOR_TIME = "anchor_view_offset_us"
BATCH = 128
MARKETS_PER_SHARD = 32
# Kaggle: set AVITO_LEGACY to the dataset's legacy directory before importing.
LEGACY_DIR = Path(os.getenv("AVITO_LEGACY", str(Path(__file__).resolve().parent / "legacy") if "__file__" in globals() else "legacy"))
sys.path.insert(0, str(LEGACY_DIR.resolve()))
import retrieval as old
import walks

def group_requests(frame, anchor_time=ANCHOR_TIME, anchor=ANCHOR):
    # We keep the original qid and all ground truth attached to this anchor.
    return (frame.drop_nulls(KEY)
            .sort([*KEY,anchor_time,anchor],descending=[False,False,False,True,False])
            .unique(subset=KEY,keep="first",maintain_order=True).sort("qid"))


def make_asof_catalog(path):
    raw=pl.scan_parquet(path)
    groups=raw.select(KEY[1:]).drop_nulls().unique().sort(KEY[1:]).collect().with_row_index("market").cast({"market":pl.Int32})
    return (raw.sort("item_id").with_row_index("i").with_columns(pl.col("i").cast(pl.Int32))
            .join(groups.lazy(),on=KEY[1:],how="left",maintain_order="left")
            .with_columns(pl.col("market").fill_null(-1)).collect(engine="streaming").rechunk())



def local_stock(stock,recent,request_block):
    ids=stock["i"].to_numpy()
    locations=np.unique(stock["location_id"].fill_null(-2147483648).to_numpy(),return_inverse=True)[1].astype(np.int32)
    event_item=np.searchsorted(ids,recent["i"].to_numpy()).astype(np.int32)
    u=recent["u"].to_numpy()
    unique,starts=np.unique(u,return_index=True)
    ptr=np.r_[starts,len(u)].astype(np.int32)
    users=np.searchsorted(unique,request_block["user_id"].to_numpy()).astype(np.int32)
    anchors=np.searchsorted(ids,request_block["anchor"].to_numpy()).astype(np.int32)
    assert np.array_equal(unique[users],request_block["user_id"].to_numpy())
    assert np.array_equal(ids[anchors],request_block["anchor"].to_numpy())
    local_q=np.stack([users,anchors,request_block[ANCHOR_TIME].to_numpy()//MICRO,request_block["qid"].to_numpy()],axis=1).astype(np.int32)
    return ids,locations,ptr,event_item,recent["t"].to_numpy(),recent["kind"].cast(pl.Int32).to_numpy(),local_q




OLD_NAMES = ("legacy_order","diffusion","relay","weighted_userknn","legacy_covis","legacy_personal","legacy_pop")
LEGACY, DIFFUSION, RELAY, USERKNN, OLD_COVIS, OLD_PERSONAL, OLD_POP = range(len(OLD_NAMES))
LEGACY_LIMIT=200
N_CHANNELS=len(OLD_NAMES)


@njit(inline="always")
def legacy_signals(p, stat, w, same, share):
    degree=stat[old.NUSER]
    local_prior=1+.25*same+.5*share
    mass=w[walks.MASS]+w[walks.FRESH]+w[walks.MSG]+.5*w[walks.FAV]
    diffusion=local_prior*(4*mass/np.sqrt(2+degree)+.06*w[walks.FROMMSG]+.08*w[walks.COMMON])
    relay=local_prior*2.5*w[walks.RELAY]/np.sqrt(2+degree)
    knn=.11*(p[old.KNN]+2*p[old.KMSG]+p[old.KREC])/(2+degree)**.30
    covis=(2.5*p[old.ADJ]+.45*p[old.PEAK]+.12*p[old.AW]+.12*p[old.NSEED]
           +.42*p[old.CMSG]+.09*p[old.CFAV])/(2+degree)**.16
    personal=0.
    if p[old.RANK]>0:
        personal=(2.3*(1+1.6*(p[old.MYF]>0)+.27*np.log1p(p[old.MYV]))
                  /((1+p[old.LAST]/(2*old.DAY))**.45*(1+.025*p[old.RANK])))
        personal+=.80/(1+.012*p[old.RANK])+1.5*(p[old.MYF]>0)
    pop=(.028*np.log1p(stat[old.TREND])+.12/(1+.018*stat[old.GRANK])+.05*same/(1+.04*stat[old.LRANK]))
    pop=pop*(1+.28*same+.38*share)+.11*np.log1p(stat[old.M1D])+.035*np.log1p(stat[old.F1D])
    return diffusion, relay, knn, covis, personal, pop


@njit
def highest(scores, limit, positive_only):
    if not len(scores):
        return np.empty(0,np.int64)
    if len(scores)>2*limit:
        boundary=np.partition(scores,len(scores)-limit)[len(scores)-limit]
        keep=np.flatnonzero(scores>=boundary)
    else:
        keep=np.arange(len(scores),dtype=np.int64)
    if positive_only:
        keep=keep[scores[keep]>0]
    return keep[np.argsort(-scores[keep],kind="mergesort")[:limit]]

EXTRA_NAMES = ['raw_diffusion', 'raw_relay', 'similarity_sum', 'weighted_knn', 'similar_users', 'co_weight', 'co_recent', 'co_fav', 'co_msg', 'seed_count', 'my_views', 'my_favs', 'last_touch', 'my_views_1d', 'my_span', 'my_fav_share', 'my_repeat_share', 'visitors', 'views', 'favorites', 'messages', 'age', 'silence', 'views_1d', 'views_7d', 'messages_1d', 'messages_7d', 'normalized_inactivity', 'item_exposure_rate', 'log_age_match', 'user_recent_share', 'same_city', 'city_share', 'user_events', 'user_distinct', 'user_favs', 'user_msgs', 'relative_retrieval', 'relative_knn', 'relative_diffusion', 'relative_relay', 'relative_sim', 'relative_co', 'relative_msg', 'diffusion_signal', 'relay_signal', 'weighted_userknn_signal', 'covis_signal', 'personal_signal', 'pop_signal']

@njit(nogil=True)
def legacy_candidates_compact(query, ptr, item, time_values, event, end, cut, loc, idx, reference, diagnostic, only_source):
    stat, iptr, visitors, touch, order, start, local, graph, gaps, steps, discount=idx
    n=len(loc); nu=len(end)
    walk=walks.scratch(n,nu)
    reverse=(iptr,visitors,touch)
    pairs=np.zeros((n,old.NP),np.float32)
    marked=np.zeros(n,np.bool_)
    touched=np.empty(n,np.int32)
    city=np.zeros(len(start),np.int32)
    seeds=np.zeros(16,np.int32)
    neighbor_seen=np.zeros(n,np.int64)
    seed_seen=np.zeros(n,np.int64)
    similarity=np.zeros(nu,np.float32)
    pivot=np.empty(nu,np.int32)
    shared=np.zeros(nu,np.int32)
    contact=np.zeros(nu,np.int32)
    visit_list=np.empty(160+15*64,np.int32)
    out=np.full((len(query),N_CHANNELS,LEGACY_LIMIT),-1,np.int32)
    raw=np.full(out.shape,np.nan,np.float32)
    extra=np.zeros((len(query),LEGACY_LIMIT, 50),np.float32)
    ref_signal=np.zeros((len(query),reference.shape[1],3),np.float32)
    ref_familiar=np.zeros(reference.shape,np.bool_)
    stamp=1
    for q in range(len(query)):
        u,a,t,_=query[q]
        size,ns,nf,nm,recent=old.profile(u,a,ptr,item,time_values,event,end,cut,loc,pairs,marked,touched,city,seeds)
        distinct=size
        if only_source==LEGACY:
            size,stamp=old.expand(u,a,cut,ptr,item,time_values,event,end,seeds,min(ns,9),pairs,marked,touched,
                                    size,stat,iptr,visitors,touch,neighbor_seen,seed_seen,stamp,gaps,discount)
        if only_source==LEGACY or only_source==USERKNN:
            size=old.neighbors(u,cut,ptr,item,time_values,event,end,seeds,ns,pairs,marked,touched,size,
                               iptr,visitors,touch,similarity,pivot,shared,contact,visit_list,gaps,steps,discount)
        if only_source==LEGACY or only_source==DIFFUSION or only_source==RELAY:
            size=walks.paths(u,graph,reverse,walk,marked,touched,size)
        if only_source==LEGACY or only_source==RELAY:
            size=walks.propagate(u,graph,reverse,walk,marked,touched,size,pairs,old.RANK)
        l=loc[a]
        if only_source==LEGACY:
            for k in range(min(n,100+nm+1)):
                size=old.add(order[k],marked,touched,size)
            for k in range(start[l],min(start[l+1],start[l]+60)):
                size=old.add(local[k],marked,touched,size)
        native_size=size
        if only_source==LEGACY:
            for k in range(min(n,LEGACY_LIMIT+nm+1)):
                size=old.add(order[k],marked,touched,size)
        quality=np.empty((N_CHANNELS,size),np.float64)
        pool=np.empty(size,np.int32)
        used, native_valid=0,0
        n_events=end[u]-ptr[u]
        for k in range(size):
            i=touched[k]
            p=pairs[i]
            if i==a or p[old.BAN]>0:
                continue
            pool[used]=i
            same=loc[i]==l
            share=city[loc[i]]/n_events
            ds,rs,ks,covis,personal,pop=legacy_signals(p,stat[i],walk[0][i],same,share)
            if diagnostic or only_source!=LEGACY:
                quality[DIFFUSION,used]=ds
                quality[RELAY,used]=rs
                quality[USERKNN,used]=ks
                quality[OLD_COVIS,used]=covis
                quality[OLD_PERSONAL,used]=personal
                quality[OLD_POP,used]=pop
            if only_source==LEGACY:
                # Archived scalar score, keeping the native Top-100 exactly.
                value=old.score(p,stat[i],same,share)
                degree=stat[i,old.NUSER]
                boost=(p[old.KNN]+2*p[old.KMSG]+p[old.KREC])/(2+degree)**.30
                value+=.11*boost+.11*np.log1p(stat[i,old.M1D])+.035*np.log1p(stat[i,old.F1D])
                if p[old.MYF]>0:
                    value+=1.5
                y=walk[0][i]
                mass=y[walks.MASS]+y[walks.FRESH]+y[walks.MSG]+.5*y[walks.FAV]
                value+=(1+.25*same+.5*share)*(4*mass/np.sqrt(2+degree)
                         +.06*y[walks.FROMMSG]+.08*y[walks.COMMON]+2.5*y[walks.RELAY]/np.sqrt(2+degree))
                if p[old.RANK]>0:
                    value+=.80/(1+.012*p[old.RANK])
                quality[LEGACY,used]=value
            native_valid+=k<native_size
            used+=1
        if only_source==LEGACY:
            picks=highest(quality[LEGACY,:native_valid],100,False)
            count=0
            initial=np.zeros(used,np.bool_)
            for j in picks:
                initial[j]=True
                out[q,LEGACY,count],raw[q,LEGACY,count]=pool[j],quality[LEGACY,j]
                count+=1
            for j in highest(quality[LEGACY,:used],LEGACY_LIMIT,False):
                if not initial[j] and count<LEGACY_LIMIT:
                    out[q,LEGACY,count],raw[q,LEGACY,count]=pool[j],quality[LEGACY,j]
                    count+=1
        if only_source==LEGACY:
            # Read the raw graph accumulators before the original cleanup.
            for k in range(LEGACY_LIMIT):
                i=out[q,LEGACY,k]
                if i<0:
                    break
                p=pairs[i]; x=stat[i]; w=walk[0][i]
                same=loc[i]==l; share=city[loc[i]]/n_events
                ds,rs,ks,cs,ps,pp=legacy_signals(p,x,w,same,share)
                extra[q,k,0]=w[walks.MASS]
                extra[q,k,1]=w[walks.RELAY]
                extra[q,k,2]=w[walks.SUMSIM]
                extra[q,k,3]=p[old.KNN]
                extra[q,k,4]=p[old.USIM]
                extra[q,k,5]=p[old.CW]
                extra[q,k,6]=p[old.CRECENT]
                extra[q,k,7]=p[old.CFAV]
                extra[q,k,8]=p[old.CMSG]
                extra[q,k,9]=p[old.NSEED]
                extra[q,k,10]=p[old.MYV]
                extra[q,k,11]=p[old.MYF]
                extra[q,k,12]=p[old.LAST] if p[old.RANK] > 0 else old.NEVER
                extra[q,k,13]=p[old.MY24]
                extra[q,k,14]=p[old.FIRST] - p[old.LAST]
                extra[q,k,15]=p[old.MYF] / (1 + nf)
                extra[q,k,16]=p[old.MYV] / n_events
                extra[q,k,17]=x[old.NUSER]
                extra[q,k,18]=x[old.VIEW]
                extra[q,k,19]=x[old.FAV]
                extra[q,k,20]=x[old.MSG]
                extra[q,k,21]=x[old.AGE]
                extra[q,k,22]=x[old.SILENCE]
                extra[q,k,23]=x[old.V1D]
                extra[q,k,24]=x[old.V7D]
                extra[q,k,25]=x[old.M1D]
                extra[q,k,26]=x[old.M7D]
                extra[q,k,27]=x[old.SILENCE] * (1 + x[old.NUSER]) / (old.DAY + x[old.AGE])
                extra[q,k,28]=x[old.NUSER] / (1 + x[old.AGE] / old.DAY)
                extra[q,k,29]=abs(np.log1p(x[old.AGE]) - np.log1p(stat[a, old.AGE]))
                extra[q,k,30]=recent / n_events
                extra[q,k,31]=1.0 if same else 0.0
                extra[q,k,32]=share
                extra[q,k,33]=float(n_events)
                extra[q,k,34]=float(distinct)
                extra[q,k,35]=float(nf)
                extra[q,k,36]=float(nm)
                extra[q,k,37]=float(raw[q, LEGACY, k])
                extra[q,k,38]=p[old.KNN] / (1 + x[old.NUSER]) ** 0.45
                extra[q,k,39]=ds
                extra[q,k,40]=rs
                extra[q,k,41]=w[walks.SUMSIM]
                extra[q,k,42]=p[old.ADJ]
                extra[q,k,43]=x[old.MSG]
                extra[q,k,44]=ds
                extra[q,k,45]=rs
                extra[q,k,46]=ks
                extra[q,k,47]=cs
                extra[q,k,48]=ps
                extra[q,k,49]=pp
            # Relative values use all 200 candidates, before any sampling.
            for f in range(37,44):
                mx=np.max(extra[q,:,f])
                for k in range(LEGACY_LIMIT):
                    extra[q,k,f]/=(mx+1e-6)
        if diagnostic or only_source!=LEGACY:
            for source in range(1,N_CHANNELS):
                if not diagnostic and source!=only_source:
                    continue
                picks=highest(quality[source,:used],LEGACY_LIMIT,True)
                for k,j in enumerate(picks):
                    out[q,source,k],raw[q,source,k]=pool[j],quality[source,j]
        if diagnostic:
            for k,i in enumerate(reference[q]):
                if i<0:
                    break
                same=loc[i]==l
                share=city[loc[i]]/n_events
                ds,rs,ks,_,_,_=legacy_signals(pairs[i],stat[i],walk[0][i],same,share)
                ref_signal[q,k,0],ref_signal[q,k,1],ref_signal[q,k,2]=ds,rs,ks
                ref_familiar[q,k]=pairs[i,old.RANK]>0
        for k in range(size):
            i=touched[k]
            walk[0][i,:]=0
            pairs[i,:]=0
            marked[i]=False
            city[loc[i]]=0
    return out, raw, extra

@njit
def scores_on_slate(final,source_lists,source_values):
    ranks=np.zeros((len(final),final.shape[1],source_lists.shape[1]),np.uint8)
    scores=np.zeros(ranks.shape,np.float32)
    for q in range(len(final)):
        positions={np.int32(-1):np.int32(-1)}
        for p,i in enumerate(final[q]):
            if i<0:
                break
            positions[i]=np.int32(p)
        for s in range(source_lists.shape[1]):
            for rank,i in enumerate(source_lists[q,s]):
                if i<0:
                    break
                if i in positions:
                    p=positions[i]
                    ranks[q,p,s]=rank+1
                    scores[q,p,s]=source_values[q,s,rank]
    return ranks,scores




def pack_inference(request_block, final, raw_lists, raw_scores, extra, local_ids, warm, q, ptr, item, kind, item_ids):
    ranks, values = scores_on_slate(final, raw_lists, raw_scores)
    chunks = []
    for j,row in enumerate(request_block.iter_rows(named=True)):
        local = final[j][final[j]>=0]
        dense = local_ids[local]
        ids = item_ids[dense]
        u,a,_,_ = q[j]
        banned = item[ptr[u]:ptr[u+1]][kind[ptr[u]:ptr[u+1]]==2]
        assert len(np.unique(ids))==len(ids) and not np.isin(local,banned).any() and not (local==a).any()
        selected = np.arange(len(ids))
        if not len(selected): continue
        r = ranks[j,selected]; s = values[j,selected]
        record = {
            "qid":np.full(len(selected),row["qid"],np.uint32),
            "item_id":ids[selected],"retrieval_rank":(selected+1).astype(np.uint8),
            "cold":~warm[dense[selected]],
            "source_count":(r[:,1:]>0).sum(axis=1).astype(np.uint8),
            "rrf":np.sum(np.where(r[:,1:]>0,1/(60+r[:,1:].astype(np.float32)),0),axis=1).astype(np.float32),
            "best_source_rank":np.min(np.where(r[:,1:]>0,r[:,1:].astype(np.int16),201),axis=1).astype(np.int16),
        }
        for k,name in enumerate(OLD_NAMES):
            record[f"rank_{name}"]=np.where(r[:,k]>0,r[:,k].astype(np.float32),np.nan)
            record[f"score_{name}"]=np.where(r[:,k]>0,s[:,k],np.nan).astype(np.float32)
        for k,name in enumerate(EXTRA_NAMES): record[name]=extra[j,selected,k]
        chunks.append(pl.DataFrame(record))
    return pl.concat(chunks) if chunks else None


BASE_FEATURES = ['retrieval_rank', 'cold', 'source_count', 'rrf', 'best_source_rank', 'score_legacy_order', 'rank_diffusion', 'rank_relay', 'rank_weighted_userknn', 'rank_legacy_covis', 'rank_legacy_personal', 'rank_legacy_pop', 'raw_diffusion', 'raw_relay', 'similarity_sum', 'weighted_knn', 'similar_users', 'co_weight', 'co_recent', 'co_fav', 'co_msg', 'seed_count', 'my_views', 'my_favs', 'last_touch', 'my_views_1d', 'my_span', 'my_fav_share', 'my_repeat_share', 'visitors', 'views', 'favorites', 'messages', 'age', 'silence', 'views_1d', 'views_7d', 'messages_1d', 'messages_7d', 'normalized_inactivity', 'item_exposure_rate', 'log_age_match', 'user_recent_share', 'same_city', 'city_share', 'user_events', 'user_distinct', 'user_favs', 'user_msgs', 'relative_retrieval', 'relative_knn', 'relative_diffusion', 'relative_relay', 'relative_sim', 'relative_co', 'relative_msg', 'diffusion_signal', 'relay_signal', 'weighted_userknn_signal', 'covis_signal', 'personal_signal', 'pop_signal']
DERIVED = ['familiar', 'item_contact_rate', 'item_save_rate', 'recent_contact_share', 'recent_view_share']
FEATURES = BASE_FEATURES + DERIVED

def matrix(frame):
    return (frame.with_columns(
                 ((pl.col('my_views') > 0) | (pl.col('my_favs') > 0)).cast(pl.Float32).alias('familiar'),
                 ((pl.col('messages') + .5)/(pl.col('visitors') + 20)).alias('item_contact_rate'),
                 ((pl.col('favorites') + .5)/(pl.col('visitors') + 20)).alias('item_save_rate'),
                 (pl.col('messages_1d')/(1+pl.col('messages_7d'))).alias('recent_contact_share'),
                 (pl.col('views_1d')/(1+pl.col('views_7d'))).alias('recent_view_share'))
             .with_columns(pl.col(FEATURES).cast(pl.Float32)).select(FEATURES).to_numpy(order="c"))


def verify_answer(path, req, catalog, history):
    """Re-read the CSV and audit exact IDs, filters, order and length."""
    ans = pl.read_csv(path, schema_overrides={"request_id": pl.String, "item_ids": pl.String})
    assert ans.columns == ["request_id", "item_ids"]
    assert ans["request_id"].equals(req["request_id"])
    rec = (pl.col("item_ids").fill_null("").str.split(" ")
           .list.eval(pl.element().filter(pl.element() != ""))
           .cast(pl.List(catalog.schema["item_id"])))
    q = req.select("request_id", "user_id", ANCHOR).with_columns(ans["item_ids"]).with_columns(rec.alias("rec"))
    assert q["rec"].list.len().max() <= 10
    assert q["rec"].list.n_unique().equals(q["rec"].list.len())
    assert not q.select(pl.col("rec").list.contains(pl.col(ANCHOR)).any()).item()
    groups = catalog.select("item_id", *KEY[1:])
    pairs = (q.join(groups.rename({"item_id": ANCHOR}), on=ANCHOR, how="left")
             .select("user_id", *KEY[1:], pl.col("rec").alias("item_id"))
             .explode("item_id").drop_nulls("item_id"))
    assert pairs.join(groups, on=["item_id", *KEY[1:]], how="anti").is_empty(), "Invalid catalogue/market"
    prior = (history.filter((pl.col("event_time_offset_us") < 0) & (pl.col("event_type") == "first_text_message"))
             .select("user_id", "item_id").join(pairs.lazy().select("user_id", "item_id").unique(), on=["user_id", "item_id"], how="semi")
             .limit(1).collect(engine="streaming"))
    assert prior.is_empty(), "Previously contacted item"
    print("CSV audit passed:", path.name, ans.height, "requests", flush=True)


def predict(data, model_path, out, work, extra=False):
    data, model_path, out, work = map(Path, (data, model_path, out, work))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    model = lgb.Booster(model_file=str(model_path))
    if model.feature_name() != FEATURES:
        raise ValueError("Wrong model: expected final 67-feature LambdaRank, not the old Ranking v1 weights")
    parts = sorted(data.glob("history_part_*.parquet")) or [data / "history.parquet"]
    history = pl.scan_parquet(parts)
    catalog = make_asof_catalog(data / "catalog.parquet")
    item_ids = catalog["item_id"].to_numpy()
    name = "requests_extra" if extra else "requests"
    req = pl.read_parquet(data / f"{name}.parquet").select("request_id", "user_id", ANCHOR, ANCHOR_TIME)
    assert req["request_id"].n_unique() == req.height
    queries = req.with_row_index("qid").join(catalog.select(pl.col("item_id").alias(ANCHOR), pl.col("i").alias("anchor"), *KEY[1:], "market"), on=ANCHOR, how="left")
    assert queries.height == req.height and queries["anchor"].null_count() == 0
    assert queries["market"].min() >= 0
    # Separate inference cache: no reuse of development prefix (which stops at -2 days).
    # Rebuild for the supplied history/catalog; never read events at or after T=0.
    cache = work / "events_inference.parquet"
    t = "event_time_offset_us"
    prefix = history.filter(pl.col(t) < 0)
    assert not prefix.select((pl.col(t) % MICRO != 0).any()).collect().item()
    (prefix.join(catalog.lazy().select("item_id", "i", "market"), on="item_id", how="inner")
        .select(pl.col("user_id").alias("u"), "i", "market", (pl.col(t)//MICRO).cast(pl.Int32).alias("t"),
                pl.col("event_type").replace_strict({"view":0,"favorite":1,"first_text_message":2},return_dtype=pl.UInt8).alias("kind"))
        .sink_parquet(cache, compression="zstd", row_group_size=524288))
    events = pl.scan_parquet(cache)
    warm = np.zeros(catalog.height, dtype=bool)
    warm[events.select("i").unique().collect(engine="streaming")["i"].to_numpy()] = True
    markets = queries["market"].unique().sort().to_list()
    answers = [None] * req.height
    count, fallback = 0, 0
    start_time = time.perf_counter()
    for start in range(0,len(markets),MARKETS_PER_SHARD):
        block = markets[start:start+MARKETS_PER_SHARD]
        stock = catalog.filter(pl.col("market").is_in(block)).select("i","market","location_id").sort("market","i")
        stage = (events.filter(pl.col("market").is_in(block)).select("market","u","t","kind","i")
                 .unique().sort("market","u","t","kind","i").collect(engine="streaming"))
        for market in block:
            request_block = queries.filter(pl.col("market")==market).sort("user_id","qid")
            local_ids,loc,ptr,item,times,kind,q = local_stock(stock.filter(pl.col("market")==market),stage.filter(pl.col("market")==market),request_block)
            end=ptr[1:]; idx=old.index(ptr,item,times,kind,end,0,loc)
            for lo in range(0,len(q),BATCH):
                hi=min(lo+BATCH,len(q)); qq=q[lo:hi]
                lists,values,features=legacy_candidates_compact(qq,ptr,item,times,kind,end,0,loc,idx,np.empty((len(qq),0),np.int32),True,LEGACY)
                frame=pack_inference(request_block.slice(lo,hi-lo),lists[:,LEGACY],lists,values,features,local_ids,warm,qq,ptr,item,kind,item_ids)
                if frame is not None:
                    scores=model.predict(matrix(frame),num_threads=min(os.cpu_count() or 4,8))
                    top=(frame.select("qid","item_id").with_columns(pl.Series("score",scores))
                         .sort(["qid","score","item_id"],descending=[False,True,False])
                         .group_by("qid").agg(pl.col("item_id").head(10)))
                    by_q=dict(top.iter_rows())
                else:
                    by_q={}
                for u,a,_,qid in qq:
                    chosen=list(by_q.get(int(qid), []))
                    banned=np.unique(item[ptr[u]:end[u]][kind[ptr[u]:end[u]]==2])
                    banned_ids=set(item_ids[local_ids[banned]].tolist())
                    anchor=int(item_ids[local_ids[a]])
                    assert anchor not in chosen and not banned_ids.intersection(chosen) and len(set(chosen))==len(chosen)
                    # Fill only genuinely short lists from the same market, without changing scored order.
                    if len(chosen)<10:
                        skip=banned_ids|set(chosen)|{anchor}
                        for k in idx[4]:
                            candidate=int(item_ids[local_ids[k]])
                            if candidate not in skip:
                                chosen.append(candidate); skip.add(candidate); fallback+=1
                                if len(chosen)==10: break
                    assert len(chosen)==min(10,len(local_ids)-len(banned_ids|{anchor}))
                    answers[int(qid)]=" ".join(map(str,chosen))
                    count+=1
            del idx, local_ids,loc,ptr,item,times,kind,q
        del stock,stage; gc.collect()
        print(f"Scored {count}/{req.height}, {time.perf_counter()-start_time:.1f} s",flush=True)
    assert count==req.height and all(x is not None for x in answers)
    answer=req.select("request_id").with_columns(pl.Series("item_ids",answers,dtype=pl.String))
    path=out / ("answer_extra.csv" if extra else "answer.csv")
    answer.write_csv(path)
    verify_answer(path, req, catalog, history)
    if extra:
        main=pl.read_parquet(data/"requests.parquet").select("request_id")
        main=main.join(answer,on="request_id",how="left",maintain_order="left")
        assert main["item_ids"].null_count()==0
        main.write_csv(out/"answer.csv")
        verify_answer(out/"answer.csv", pl.read_parquet(data/"requests.parquet"), catalog, history)
    assert (out/"answer.csv").stat().st_size <= 5_000_000
    print("Saved",path,"fallback items",fallback)
    return out/"answer.csv"

if __name__ == "__main__" and "__file__" in globals():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--model",type=Path,default=Path("artifacts/ranking_graph/ranking_model.txt"))
    parser.add_argument("--out",type=Path,default=Path("output"))
    parser.add_argument("--work",type=Path,default=Path("artifacts/inference"))
    parser.add_argument("--extra",action="store_true",help="Score requests_extra and extract main answer by request_id")
    args=parser.parse_args()
    predict(args.data,args.model,args.out,args.work,args.extra)

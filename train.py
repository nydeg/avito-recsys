from IPython.display import display
from pathlib import Path
import json, os, gc, time
import numpy as np
import polars as pl
import lightgbm as lgb
import matplotlib.pyplot as plt

ROOT = Path(os.getenv("AVITO_POOLS", "ranking_inputs_graph_compact"))
OUTPUT = Path(os.getenv("AVITO_MODEL_DIR", "artifacts/ranking_graph"))
OUTPUT.mkdir(parents=True, exist_ok=True)
TRAIN = (-16, -12, -8, -6)
VALID = (-4, -3)
SEED = 42
THREADS = min(os.cpu_count() or 4, 8)
STOP_QUERIES = 2500
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDCG = np.r_[0., np.cumsum(DISCOUNT)]

BASE_FEATURES = ['retrieval_rank', 'cold', 'source_count', 'rrf', 'best_source_rank', 'score_legacy_order', 'rank_diffusion', 'rank_relay', 'rank_weighted_userknn', 'rank_legacy_covis', 'rank_legacy_personal', 'rank_legacy_pop', 'raw_diffusion', 'raw_relay', 'similarity_sum', 'weighted_knn', 'similar_users', 'co_weight', 'co_recent', 'co_fav', 'co_msg', 'seed_count', 'my_views', 'my_favs', 'last_touch', 'my_views_1d', 'my_span', 'my_fav_share', 'my_repeat_share', 'visitors', 'views', 'favorites', 'messages', 'age', 'silence', 'views_1d', 'views_7d', 'messages_1d', 'messages_7d', 'normalized_inactivity', 'item_exposure_rate', 'log_age_match', 'user_recent_share', 'same_city', 'city_share', 'user_events', 'user_distinct', 'user_favs', 'user_msgs', 'relative_retrieval', 'relative_knn', 'relative_diffusion', 'relative_relay', 'relative_sim', 'relative_co', 'relative_msg', 'diffusion_signal', 'relay_signal', 'weighted_userknn_signal', 'covis_signal', 'personal_signal', 'pop_signal']
DERIVED = ['familiar', 'item_contact_rate', 'item_save_rate', 'recent_contact_share', 'recent_view_share']
FEATURES = BASE_FEATURES + DERIVED
META = ['cut_day','qid','item_id','label']


def load_manifest(day):
    folder = ROOT / f'day_{day}'
    meta = json.loads((folder / 'complete.json').read_text())
    manifest = pl.read_parquet(folder / 'queries.parquet').select('qid','target_item_ids','target_cold').sort('qid')
    assert manifest.height == meta['positive_queries']
    assert manifest['qid'].n_unique() == manifest.height
    assert sum(len(x) for x in manifest['target_item_ids'].to_list()) == meta['targets']
    assert sum(sum(x) for x in manifest['target_cold'].to_list()) == meta['cold_targets']
    return manifest, meta


def load_pairs(day):
    folder = ROOT / f'day_{day}'
    manifest, meta = load_manifest(day)
    files = sorted(folder.glob('part_*.parquet'))
    pairs = (pl.scan_parquet(files).select(META + BASE_FEATURES)
             .with_columns(
                 ((pl.col('my_views') > 0) | (pl.col('my_favs') > 0)).cast(pl.Float32).alias('familiar'),
                 ((pl.col('messages') + .5)/(pl.col('visitors') + 20)).alias('item_contact_rate'),
                 ((pl.col('favorites') + .5)/(pl.col('visitors') + 20)).alias('item_save_rate'),
                 (pl.col('messages_1d')/(1+pl.col('messages_7d'))).alias('recent_contact_share'),
                 (pl.col('views_1d')/(1+pl.col('views_7d'))).alias('recent_view_share'))
             .with_columns(pl.col(FEATURES).cast(pl.Float32))
             .sort('qid','retrieval_rank').collect(engine='streaming'))
    assert pairs.height == meta['saved_pairs']
    assert pairs['cut_day'].unique().to_list() == [day]
    assert pairs.select(pl.struct('qid','item_id').n_unique()).item() == pairs.height
    truth = manifest.explode('target_item_ids','target_cold').rename({'target_item_ids':'item_id'}).with_columns(pl.lit(1).alias('target'))
    audit = pairs.select('qid','item_id','label','cold').join(truth,on=['qid','item_id'],how='left')
    assert audit.height == pairs.height
    assert audit.select((pl.col('label') != pl.col('target').fill_null(0)).any()).item() == False
    assert audit.filter(pl.col('label')==1).select((pl.col('cold') != pl.col('target_cold').cast(pl.Float32)).any()).item() == False
    return pairs, manifest, meta


def group_sizes(frame):
    q = frame['qid'].to_numpy()
    return np.diff(np.r_[0,np.flatnonzero(q[1:] != q[:-1])+1,len(q)]).astype(np.int32)


def matrix(frame):
    return frame.select(FEATURES).to_numpy(order='c')

print('Features:',len(FEATURES))

def target_counts(manifest):
    total = np.array([len(x) for x in manifest['target_item_ids'].to_list()], dtype=np.int64)
    cold = np.array([sum(x) for x in manifest['target_cold'].to_list()], dtype=np.int64)
    return {'all': total, 'warm': total-cold, 'cold': cold}


def query_indices(qids, manifest_qids):
    group = np.searchsorted(manifest_qids,qids)
    assert np.all(group < len(manifest_qids)) and np.array_equal(manifest_qids[group],qids)
    return group


def ranked_positions(scores, items, groups):
    order = np.lexsort((items,-np.asarray(scores),groups))
    g = groups[order]
    starts = np.r_[0,np.flatnonzero(g[1:] != g[:-1])+1]
    positions = np.arange(len(order)) - np.repeat(starts,np.diff(np.r_[starts,len(order)])) + 1
    return order,positions


def evaluate_arrays(day, method, scores, items, qids, labels, cold, familiar, manifest, all_queries):
    counts = target_counts(manifest)
    groups = query_indices(qids,manifest['qid'].to_numpy())
    order,pos = ranked_positions(scores,items,groups)
    g = groups[order]; y = labels[order].astype(bool); c = cold[order].astype(bool)
    n = manifest.height
    results = []
    def sums(mask, weights=None):
        return np.bincount(g[mask],weights=None if weights is None else weights[mask],minlength=n)
    gain = np.where(pos<=10,DISCOUNT[np.minimum(pos,10)-1],0.)
    for seg, num in counts.items():
        rel = y if seg=='all' else y & (c==(seg=='cold'))
        cohort = num>0
        den = IDCG[np.minimum(num[cohort],10)]
        h1,h10,found = sums(rel&(pos==1)),sums(rel&(pos<=10)),sums(rel)
        dcg = sums(rel,gain)
        ndcg = dcg[cohort]/den
        results.append(dict(day=day,method=method,segment=seg,queries=int(cohort.sum()),targets=int(num.sum()),
                            ndcg_10=float(ndcg.mean()),recall_10=float((h10[cohort]/num[cohort]).mean()),
                            hit_1=float((h1[cohort]>0).mean()),hit_10=float((h10[cohort]>0).mean()),
                            recall_200=float((found[cohort]/num[cohort]).mean()),
                            oracle_200=float((IDCG[np.minimum(found[cohort],10)]/den).mean()),
                            ndcg_all_queries=float(ndcg.sum()/all_queries) if seg=='all' else None))
    diag=[]
    for seg,mask in [('familiar',familiar[order].astype(bool)),('new_warm',~familiar[order].astype(bool)&~c),('cold',c)]:
        found = y & mask
        diag.append(dict(day=day,method=method,segment=seg,found=int(found.sum()),top10=int((found&(pos<=10)).sum()),
                         top10_share=float((found&(pos<=10)).sum()/found.sum()) if found.any() else None))
    return results,diag


def evaluate(day,method,frame,scores,manifest,meta):
    return evaluate_arrays(day,method,scores,frame['item_id'].to_numpy(),frame['qid'].to_numpy(),
                           frame['label'].to_numpy(),frame['cold'].to_numpy(),frame['familiar'].to_numpy(),
                           manifest,meta['all_queries'])

train_x,train_y,train_groups = [],[],[]
for day in TRAIN:
    frame,manifest,meta = load_pairs(day)
    stats = frame.group_by('qid').agg(pl.len().alias('n'),pl.col('label').sum().alias('p'))
    assert stats.filter((pl.col('p')==0)|(pl.col('p')==pl.col('n'))).is_empty()
    train_x.append(matrix(frame)); train_y.append(frame['label'].to_numpy()); train_groups.append(group_sizes(frame))
    print(day,frame.height,'pairs',stats.height,'groups',int(frame['label'].sum()),'positives')
    del frame, manifest, stats
X = np.concatenate(train_x); y = np.concatenate(train_y); groups = np.concatenate(train_groups)
del train_x,train_y,train_groups
train_set = lgb.Dataset(X,label=y,group=groups,feature_name=FEATURES)
print('Train:', X.shape, 'groups:', len(groups))

val,manifest,meta = load_pairs(-4)
selected = np.random.default_rng(SEED).choice(manifest['qid'].to_numpy(),min(STOP_QUERIES,manifest.height),replace=False)
stop_manifest = manifest.filter(pl.col('qid').is_in(selected.tolist())).sort('qid')
stop = val.filter(pl.col('qid').is_in(selected.tolist()))
stop_items = stop['item_id'].to_numpy()
stop_labels = stop['label'].to_numpy()
stop_g = query_indices(stop['qid'].to_numpy(),stop_manifest['qid'].to_numpy())
stop_den = IDCG[np.minimum(target_counts(stop_manifest)['all'],10)]
stop_set = lgb.Dataset(matrix(stop),label=stop_labels,group=group_sizes(stop),reference=train_set,feature_name=FEATURES)

def stop_metric(scores,_):
    order,pos = ranked_positions(scores,stop_items,stop_g)
    take = (pos<=10)&(stop_labels[order]>0)
    dcg = np.bincount(stop_g[order][take],weights=DISCOUNT[pos[take]-1],minlength=len(stop_den))
    return 'ndcg10_full_idcg',float(np.mean(dcg/stop_den)),True

del val,manifest,meta,stop
params = dict(objective='lambdarank',metric='None',learning_rate=.075,num_leaves=31,max_depth=6,
              min_data_in_leaf=100,max_bin=95,lambdarank_truncation_level=13,num_threads=THREADS,
              seed=SEED,force_col_wise=True,verbosity=-1,deterministic=True)
curve={}
start=time.perf_counter()
model=lgb.train(params,train_set,num_boost_round=180,valid_sets=[stop_set],valid_names=['stop_-4'],
                feval=stop_metric,callbacks=[lgb.early_stopping(22),lgb.log_evaluation(25),lgb.record_evaluation(curve)])
print('Best iteration:',model.best_iteration,'seconds:',round(time.perf_counter()-start,1))
model.save_model(str(OUTPUT/'ranking_model.txt'))
(OUTPUT/'features.json').write_text(json.dumps(FEATURES,indent=2))
(OUTPUT/'training_curve.json').write_text(json.dumps(curve,indent=2))
del X,y,groups,train_set,stop_set
gc.collect()
plt.plot(curve['stop_-4']['ndcg10_full_idcg']); plt.axvline(model.best_iteration-1,ls='--');plt.xlabel('Iteration');plt.ylabel('NDCG@10');plt.show()

rows,diagnostics=[],[]
for day in VALID:
    frame,manifest,meta=load_pairs(day)
    baseline,diag=evaluate(day,'retrieval',frame,-frame['retrieval_rank'].to_numpy(),manifest,meta)
    # Контрольные значения из двух фактически выполненных экспортов.
    reference={-4:{'all':(.173085,.519769,.538045),'warm':(.218559,.673541,.688387),'cold':(0.,.004063,.004063)},
               -3:{'all':(.157935,.490203,.508455),'warm':(.207670,.665128,.679890),'cold':(0.,.002535,.002535)}}
    for row in baseline:
        for metric,ref in zip(['ndcg_10','recall_200','oracle_200'],reference[day][row['segment']]):
            assert abs(row[metric]-ref)<1e-5,(day,row['segment'],metric,row[metric],ref)
    scores=model.predict(matrix(frame),num_iteration=model.best_iteration)
    ranked,rankdiag=evaluate(day,'lambdarank',frame,scores,manifest,meta)
    rows+=baseline+ranked; diagnostics+=diag+rankdiag
    frame.select('qid','item_id','label','cold','familiar','retrieval_rank').with_columns(pl.Series('score',scores)).write_parquet(OUTPUT/f'predictions_{day}.parquet',compression='zstd')
    del frame,manifest,scores;gc.collect()
metrics=pl.DataFrame(rows)
metrics.write_csv(OUTPUT/'validation_metrics.csv')
diag=pl.DataFrame(diagnostics)
diag.write_csv(OUTPUT/'ranking_diagnostics.csv')
mean=(metrics.group_by('method','segment').agg(pl.col('ndcg_10','recall_10','hit_1','hit_10','recall_200','oracle_200','ndcg_all_queries').mean()).sort('segment','method'))
mean.write_csv(OUTPUT/'mean_metrics.csv')
display(metrics)
display(mean)
display(diag)

segments=['all','warm']
methods=['retrieval','lambdarank']
fig,ax=plt.subplots(figsize=(7,4))
for i,method in enumerate(methods):
    values=[mean.filter((pl.col('method')==method)&(pl.col('segment')==seg))['ndcg_10'].item() for seg in segments]
    ax.bar(np.arange(2)+(i-.5)*.32,values,width=.32,label=method)
ax.scatter(np.arange(2),[.220,.245],marker='_',s=600,label='target',color='black')
ax.set_xticks(np.arange(2),['All targets','Warm targets']);ax.set_ylabel('NDCG@10');ax.legend();plt.show()
importance=pl.DataFrame({'feature':FEATURES,'gain':model.feature_importance(importance_type='gain')}).sort('gain',descending=True)
importance.write_csv(OUTPUT/'feature_importance.csv')
top=importance.head(15).reverse()
plt.figure(figsize=(8,5));plt.barh(top['feature'].to_list(),top['gain'].to_list());plt.xlabel('Gain');plt.tight_layout();plt.show()
display(importance.head(20))

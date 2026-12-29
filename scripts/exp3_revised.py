# Revised Exp 3 (2026-12-29): Gemini design, Enid implementation/fixes.
# LWD-free per-day wet-run features, direct BU Tweedie/L2 LightGBM,
# Train-only DPD+rain rule calibration, locked station split 33/7/7.
import pyarrow.parquet as pq, collections, math, json, csv, random
import numpy as np
import lightgbm as lgb
from scipy.stats import norm

P='/path/to/Workspace/plb_pipeline/output/agroclim_hourly.parquet'
OUT='/path/to/Workspace/plb_pipeline/output/'
SEED=42

t=pq.read_table(P, columns=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac'])
def col(name,lo,hi):
    a=np.array([np.nan if v is None else float(v) for v in t[name].to_pylist()],dtype=np.float32)
    a[(a<lo)|(a>hi)]=np.nan
    return a
station_all=np.array([str(x) for x in t['station_id'].to_pylist()])
ts_all=np.array([str(x) for x in t['timestamp'].to_pylist()])
temp_all=col('temp_c',-25,45); rh_all=col('rh_pct',0,100)
rain_all=col('rain_mm',0,150); lwd_all=col('lwd_frac',0,1)

def longest_run_bool(mask):
    best=cur=0
    for v in mask:
        cur=cur+1 if v else 0; best=max(best,cur)
    return best

# ---- Build noon-to-noon weekly 144h windows (identical to exp3_check.py) ----
rows=[]; TEMP=[]; RH=[]; RAIN=[]; DPD=[]; WET_LWD=[]
for st in sorted(set(station_all.tolist())):
    idx=np.where(station_all==st)[0]
    idx=idx[np.argsort(ts_all[idx])]
    s_ts=ts_all[idx]; s_temp=temp_all[idx]; s_rh=rh_all[idx]; s_rain=rain_all[idx]; s_lwd=lwd_all[idx]
    a,b=17.27,237.7
    with np.errstate(invalid='ignore',divide='ignore'):
        alpha=(a*s_temp/(b+s_temp))+np.log(np.clip(s_rh,0.01,100)/100.0)
        s_dpd=s_temp-(b*alpha/(a-alpha))
    starts=[i for i,x in enumerate(s_ts) if x[11:13]=='12']
    for s in starts[::7]:
        if s+144>len(idx): continue
        tw=s_temp[s:s+144]; rw=s_rh[s:s+144]; lw=s_lwd[s:s+144]
        valid=~np.isnan(tw)&~np.isnan(rw)&~np.isnan(lw)
        if valid.sum()<137: continue
        if longest_run_bool(~valid)>3: continue
        yr=int(s_ts[s][:4]); mo=int(s_ts[s][5:7])
        rows.append(dict(station_id=st,start=s_ts[s],year=yr,
                         split='train' if yr<=2019 else 'valid' if yr<=2022 else 'test',
                         season=int(4<=mo<=9)))
        TEMP.append(tw); RH.append(rw); RAIN.append(s_rain[s:s+144])
        DPD.append(s_dpd[s:s+144]); WET_LWD.append(lw>=0.5)
TEMP=np.array(TEMP,np.float32); RH=np.array(RH,np.float32)
RAIN=np.array(RAIN,np.float32); DPD=np.array(DPD,np.float32)
WET_LWD=np.array(WET_LWD,bool)
N=len(rows)
print('windows',N)
assert N==62052, N
stations=np.array([r['station_id'] for r in rows])
years=np.array([r['year'] for r in rows])
split=np.array([r['split'] for r in rows])
season=np.array([r['season'] for r in rows],bool)

# ---- Vectorized SimCast BU (locked MS table, mean temp during longest wet run) ----
def bu_from_wet(wet, temp):
    # wet,temp: (N,144) -> BU total (N,)
    W=wet.reshape(-1,6,24); T=temp.reshape(-1,6,24)
    n6=W.shape[0]*6
    Wf=W.reshape(n6,24); Tf=T.reshape(n6,24)
    cur_len=np.zeros(n6,int); cur_tsum=np.zeros(n6,float); cur_tn=np.zeros(n6,int)
    best_len=np.zeros(n6,int); best_mt=np.full(n6,np.nan)
    for h in range(25):
        if h<24:
            w=Wf[:,h]; tt=Tf[:,h]
            cont=w
            cur_len=np.where(cont,cur_len+1,0)
            ok=cont&~np.isnan(tt)
            cur_tsum=np.where(cont,cur_tsum+np.where(ok,tt,0.0),0.0)
            cur_tn=np.where(cont,cur_tn+ok.astype(int),0)
            better=cont&(cur_len>best_len)
        else:
            better=np.zeros(n6,bool)
        # run ends at h (or window end): evaluate completed run
        ended=(~cont) if h<24 else np.ones(n6,bool)
        # completed run length is cur_len before reset; recompute via stored prev
        if h>0:
            cand_len=prev_len; cand_mt=np.where(prev_tn>0,prev_tsum/np.maximum(prev_tn,1),np.nan)
            upd=ended&(cand_len>best_len)
            best_len=np.where(upd,cand_len,best_len)
            best_mt=np.where(upd,cand_mt,best_mt)
        prev_len=cur_len.copy(); prev_tsum=cur_tsum.copy(); prev_tn=cur_tn.copy()
    wet_h=best_len.astype(float); mt=best_mt
    bu=np.zeros(n6,float)
    valid=(wet_h>=7)&~np.isnan(mt)&(mt>=3)&(mt<=27)
    def band(mask, cuts, vals):
        idx=np.searchsorted(np.array(cuts,float), wet_h, side='left')
        return np.where(mask, np.array(vals,float)[idx], 0.0)
    bu=np.where(valid&(mt>=23), band(valid&(mt>=23),[9,18],[0,1,2]), bu)
    bu=np.where(valid&(mt>=13)&(mt<23), band(valid&(mt>=13)&(mt<23),[9,12,15,18,21],[1,2,3,4,5,6]), bu)
    bu=np.where(valid&(mt>=8)&(mt<13), band(valid&(mt>=8)&(mt<13),[9,12,15,18,21],[0,1,2,3,4,5]), bu)
    bu=np.where(valid&(mt<8), band(valid&(mt<8),[12,18],[0,1,2]), bu)
    return bu.reshape(-1,6).sum(axis=1)

y=bu_from_wet(WET_LWD,TEMP)
print('strata',collections.Counter(np.where(y<=4,'low',np.where(y<=14,'moderate','high')).tolist()))
assert collections.Counter(np.where(y<=4,'low',np.where(y<=14,'moderate','high')).tolist())=={'low':42716,'moderate':16551,'high':2785}

# Verify BU against locked noon CSV by (station,start)
ref={}
with open(OUT+'agroclim_simcast_windows_noon.csv') as f:
    for r in csv.DictReader(f): ref[(r['station_id'],r['start'])]=float(r['bu_total'])
mism=sum(1 for i,r in enumerate(rows) if ref.get((r['station_id'],r['start']))!=y[i])
print('BU mismatches vs noon CSV:',mism)
assert mism==0

# ---- Station split lock: 47 eligible, 33/7/7, Region x High-tercile, seed 42 ----
st_meta={}
with open(OUT+'agroclim_stations.csv') as f:
    for r in csv.DictReader(f): st_meta[r['station_id']]=r
REGION={}
for codes,reg in [
 ('02 08 14 18 27 28 36 37 41 45 50 51 59 60 61 62 75 76 77 78 80 91 95','North'),
 ('16 17 22 29 35 44 49 53 56 72 79 85 86','West'),
 ('10 21 25 39 52 54 55 57 67 68 70 71 88 90','East'),
 ('09 12 19 23 24 31 32 33 40 46 47 64 65 81 82 87','South-West'),
 ('01 03 04 05 06 07 11 13 15 20 26 30 34 38 42 43 48 63 66 69 73 74 83 84','South-East')]:
    for c in codes.split(): REGION[c]=reg
st_stats=[]
for sid in sorted(st_meta):
    m=stations==sid
    st_stats.append(dict(station_id=sid,prefix=sid[:2],region=REGION.get(sid[:2],'Unknown'),
        city=st_meta[sid]['city'],latitude=st_meta[sid]['latitude'],longitude=st_meta[sid]['longitude'],
        lwd_missing_pct=st_meta[sid]['lwd_missing_pct'],
        n=int(m.sum()),train_n=int((m&(years<=2019)).sum()),
        valid_n=int((m&(years>=2020)&(years<=2022)).sum()),test_n=int((m&(years>=2023)).sum()),
        high_n=int((m&(y>14)).sum()),
        high_rate=float((y[m]>14).mean()) if m.sum() else 0.0))
def exclusion(s):
    if s['station_id']=='74281004': return 'excluded_lwd_100pct_missing'
    if s['prefix']=='97': return 'excluded_overseas_97xxx'
    if s['train_n']<50: return 'excluded_min_train_coverage_lt50'
    return ''
eligible=[s for s in st_stats if not exclusion(s)]
print('eligible stations',len(eligible))
assert len(eligible)==47
rates=sorted(s['high_rate'] for s in eligible)
q1,q2=rates[len(rates)//3],rates[2*len(rates)//3]
for s in eligible:
    s['high_tercile']='low' if s['high_rate']<=q1 else 'mid' if s['high_rate']<=q2 else 'high'
regions=sorted(set(s['region'] for s in eligible))
terciles=['low','mid','high']
overall_high=float(np.mean([s['high_rate'] for s in eligible]))
rng=random.Random(SEED)
best=None
for it in range(30000):
    order=eligible[:]; rng.shuffle(order)
    valid_st,test_st=order[:7],order[7:14]
    score=0.0
    for grp in (valid_st,test_st):
        for reg in regions:
            exp=7*sum(1 for s in eligible if s['region']==reg)/len(eligible)
            score+=(sum(1 for s in grp if s['region']==reg)-exp)**2
        for tc in terciles:
            exp=7*sum(1 for s in eligible if s['high_tercile']==tc)/len(eligible)
            score+=(sum(1 for s in grp if s['high_tercile']==tc)-exp)**2
        score+=200*(np.mean([s['high_rate'] for s in grp])-overall_high)**2
        pref=collections.Counter(s['prefix'] for s in grp)
        score+=3*sum(max(0,c-1) for c in pref.values())
    if best is None or score<best[0]: best=(score,[s['station_id'] for s in valid_st],[s['station_id'] for s in test_st])
_,valid_ids,test_ids=best
split_of={}
for s in st_stats:
    ex=exclusion(s)
    split_of[s['station_id']]=ex if ex else ('valid' if s['station_id'] in valid_ids else 'test' if s['station_id'] in test_ids else 'train')
print('station split score',round(best[0],3))
for name in ('train','valid','test'):
    grp=[s for s in eligible if split_of[s['station_id']]==name]
    print(name,len(grp),'regions',dict(collections.Counter(s['region'] for s in grp)),
          'terciles',dict(collections.Counter(s['high_tercile'] for s in grp)),
          'mean_high_rate',round(float(np.mean([s['high_rate'] for s in grp])),4),
          'windows',sum(s['n'] for s in grp))
    print(' ',[s['station_id'] for s in grp])
with open(OUT+'station_split.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['station_id','station_split','region','prefix_department','city','latitude','longitude','lwd_missing_pct','windows_n','train_windows_le2019','valid_windows_2020_22','test_windows_2023_25','high_n','high_rate','high_tercile'])
    for s in st_stats:
        w.writerow([s['station_id'],split_of[s['station_id']],s['region'],s['prefix'],s['city'],s['latitude'],s['longitude'],s['lwd_missing_pct'],s['n'],s['train_n'],s['valid_n'],s['test_n'],s['high_n'],round(s['high_rate'],4),s.get('high_tercile','')])
eligible_ids=set(s['station_id'] for s in eligible)
is_elig=np.array([s in eligible_ids for s in stations])
st_split=np.array([split_of[s] for s in stations])
print('eligible windows',int(is_elig.sum()),'of',N)

# ---- Metrics ----
def strata(bu): return np.where(bu<=4,0,np.where(bu<=14,1,2))
def qwk(yt,yp):
    O=np.zeros((3,3))
    for a_,b_ in zip(yt,yp): O[a_,b_]+=1
    W=np.array([[(i-j)**2/4 for j in range(3)] for i in range(3)],float)
    E=np.outer(O.sum(1),O.sum(0))/max(O.sum(),1)
    return 1-(W*O).sum()/max((W*E).sum(),1e-12)
def metrics(mask,pred):
    yt,yp=y[mask],np.clip(pred[mask],0,None)
    st_,sp=strata(yt),strata(yp)
    high=st_==2; tp=int(((sp==2)&high).sum()); fp=int(((sp==2)&~high).sum())
    f1s=[]
    for k in range(3):
        tp_k=int(((sp==k)&(st_==k)).sum()); fp_k=int(((sp==k)&(st_!=k)).sum()); fn_k=int(((sp!=k)&(st_==k)).sum())
        pr=tp_k/(tp_k+fp_k) if tp_k+fp_k else 0; rc=tp_k/(tp_k+fn_k) if tp_k+fn_k else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return dict(n=int(mask.sum()),high_n=int(high.sum()),high_pct=round(float(high.mean()*100),2) if len(yt) else None,
        mae_bu=round(float(np.mean(np.abs(yt-yp))),3),rmse_bu=round(float(np.sqrt(np.mean((yt-yp)**2))),3),
        mean_pred_bu=round(float(yp.mean()),3),mean_true_bu=round(float(yt.mean()),3),
        qwk=round(float(qwk(st_,sp)),3),macro_f1=round(float(np.mean(f1s)),3),
        high_recall=f"{tp}/{int(high.sum())}",high_recall_pct=round(tp/max(int(high.sum()),1)*100,1),
        high_precision_pct=round(tp/max(tp+fp,1)*100,1),
        high_fpr_pct=round(fp/max(int((~high).sum()),1)*100,2),
        decision_flip_pct=round(float((st_!=sp).mean()*100),2))
def per_station(mask,pred):
    maes=[]; recs=[]
    for sid in sorted(set(stations[mask].tolist())):
        m=mask&(stations==sid)
        maes.append(float(np.mean(np.abs(y[m]-np.clip(pred[m],0,None)))))
        hn=int((y[m]>14).sum())
        if hn>=5: recs.append(float(((strata(np.clip(pred[m],0,None))==2)&(y[m]>14)).sum()/hn))
    def ms(v): return dict(mean=round(float(np.mean(v)),3),sd=round(float(np.std(v,ddof=1)),3) if len(v)>1 else None,n_stations=len(v)) if v else None
    return dict(mae_per_station=ms(maes),high_recall_per_station_min5high=ms(recs))
def clustered_ci(mask,pred,reps=1000):
    sids=sorted(set(stations[mask].tolist()))
    agg=[]
    for sid in sids:
        m=mask&(stations==sid)
        agg.append([m.sum(),np.abs(y[m]-np.clip(pred[m],0,None)).sum(),(y[m]>14).sum(),
                    ((strata(np.clip(pred[m],0,None))==2)&(y[m]>14)).sum()])
    agg=np.array(agg,float); S=len(sids)
    rng=np.random.default_rng(SEED)
    counts=rng.multinomial(S,[1/S]*S,size=reps).astype(float)
    tot=counts@agg
    mae=tot[:,1]/tot[:,0]; rec=np.where(tot[:,2]>0,tot[:,3]/np.maximum(tot[:,2],1),np.nan)
    return dict(mae_ci95=[round(float(np.nanpercentile(mae,2.5)),3),round(float(np.nanpercentile(mae,97.5)),3)],
                high_recall_ci95=[round(float(np.nanpercentile(rec,2.5)*100),1),round(float(np.nanpercentile(rec,97.5)*100),1)],
                n_stations=S,reps=reps)

# ---- LWD-free features (Gemini per-day design) ----
def longest_run_axis(W):
    # W (N,6,24) bool -> (N,6) longest run
    cur=np.zeros(W.shape[:2],int); best=np.zeros(W.shape[:2],int)
    for h in range(24):
        cur=np.where(W[:,:,h],cur+1,0); best=np.maximum(best,cur)
    return best
def build_features(delta,rain_thresh):
    wet=(DPD<=delta)|(RAIN>=rain_thresh)
    W=wet.reshape(N,6,24); RHw=RH.reshape(N,6,24); Tw=TEMP.reshape(N,6,24)
    DPDw=DPD.reshape(N,6,24); RAINw=RAIN.reshape(N,6,24)
    with np.errstate(invalid='ignore'):
        feats=[longest_run_axis(W),W.sum(axis=2),longest_run_axis(RHw>=90),
               np.nanmean(Tw,axis=2),np.nanmin(Tw,axis=2),np.nanmax(Tw,axis=2),
               np.nanmean(RHw,axis=2),np.nanmin(DPDw,axis=2),np.nansum(RAINw,axis=2)]
    X=np.concatenate(feats,axis=1).astype(float)  # 54, grouped by feature type
    # reorder to per-day blocks d0..d5 x 9 features
    X=X.reshape(N,9,6).transpose(0,2,1).reshape(N,54)
    summary=np.column_stack([wet.sum(axis=1),longest_run_axis(W).max(axis=1),
                             np.nansum(RAIN,axis=1),np.nanmean(TEMP,axis=1)])
    proxy_bu=bu_from_wet(wet,TEMP)
    return np.column_stack([X,summary]),proxy_bu
FEATURE_NAMES=[]
for d in range(6):
    FEATURE_NAMES+=[f'wet_run_d{d}',f'wet_hours_d{d}',f'rh90_run_d{d}',f'temp_mean_d{d}',
                    f'temp_min_d{d}',f'temp_max_d{d}',f'rh_mean_d{d}',f'dpd_min_d{d}',f'rain_sum_d{d}']
FEATURE_NAMES+=['wet_hours_total','wet_run_max','rain_total','temp_mean']

def calibrate(train_mask):
    results=[]
    for delta in (1.0,1.5,2.0,2.5,3.0,3.5):
        for rt in (0.1,0.2,0.5):
            wet=(DPD<=delta)|(RAIN>=rt)
            pred=bu_from_wet(wet,TEMP)
            m=metrics(train_mask,pred)
            results.append(dict(delta=delta,rain_thresh=rt,mae=m['mae_bu'],
                                high_recall_pct=m['high_recall_pct'],high_fpr_pct=m['high_fpr_pct'],qwk=m['qwk']))
    feasible=[r for r in results if r['high_recall_pct']>=45.0]
    if feasible:
        best=min(feasible,key=lambda r:(r['mae'],r['high_fpr_pct']))
    else:
        best=max(results,key=lambda r:(r['high_recall_pct'],-r['mae']))
        best=dict(best,warning='no grid point reached High recall >=45% on Train')
    return best,results

# ---- Train / evaluate two tracks ----
def train_lgb(X,tr_mask,va_mask,objective):
    params=dict(objective=objective,learning_rate=0.05,num_leaves=31,min_data_in_leaf=40,
                feature_fraction=0.85,bagging_fraction=0.85,bagging_freq=1,seed=SEED,verbose=-1)
    if objective=='tweedie': params['tweedie_variance_power']=1.4
    ds=lgb.Dataset(X[tr_mask],label=y[tr_mask])
    dv=lgb.Dataset(X[va_mask],label=y[va_mask],reference=ds)
    model=lgb.train(params,ds,num_boost_round=2000,valid_sets=[dv],
                    callbacks=[lgb.early_stopping(100,verbose=False)])
    pred=np.clip(model.predict(X,num_iteration=model.best_iteration),0,None)
    return pred,int(model.best_iteration)

tracks={
 'temporal':dict(
   train=is_elig&(years<=2019),valid=is_elig&(years>=2020)&(years<=2022),
   slices={'temporal_test_2023_25':is_elig&(years>=2023)}),
 'spatial':dict(
   train=(st_split=='train')&(years<=2019),valid=(st_split=='valid')&(years<=2019),
   slices={'pure_spatial_test_le2019':(st_split=='test')&(years<=2019),
           'spatio_temporal_test_2023_25':(st_split=='test')&(years>=2023)}),
}
summary={'_meta':dict(windows_total=int(N),eligible_windows=int(is_elig.sum()),
  eligible_stations=len(eligible),station_split={'train':33,'valid':7,'test':7},
  valid_stations=sorted(valid_ids),test_stations=sorted(test_ids),
  strata_locked='low BU<=4, moderate 5-14, high BU>=15',
  design='Gemini 2026-12-29 review; Enid fixes: locked SimCast wet-run temp, numpy metrics, per-track calibration',
  features=FEATURE_NAMES)}
all_preds={}
for track,cfg in tracks.items():
    print('\n=== TRACK',track,'train',int(cfg['train'].sum()),'valid',int(cfg['valid'].sum()))
    best_rule,grid=calibrate(cfg['train'])
    print('calibrated rule (Train only):',best_rule)
    X,proxy_bu=build_features(best_rule['delta'],best_rule['rain_thresh'])
    X_proxy=np.column_stack([X,proxy_bu])
    preds={}
    preds['rule_calibrated_DPD_rain']=proxy_bu
    preds['rule_DPD2_old']=bu_from_wet(DPD<=2,TEMP)
    preds['rule_RH90_old']=bu_from_wet(RH>=90,TEMP)
    best_iters={}
    for name,Xuse,obj in [('lgb_tweedie_proxy',X_proxy,'tweedie'),
                          ('lgb_tweedie_noproxy',X,'tweedie'),
                          ('lgb_l2_proxy',X_proxy,'regression_l2')]:
        pred,bi=train_lgb(Xuse,cfg['train'],cfg['valid'],obj)
        preds[name]=pred; best_iters[name]=bi
        print(name,'best_iter',bi,'valid',metrics(cfg['valid'],pred))
    # P(R|E) for primary model: sigma from Valid residuals
    mu=preds['lgb_tweedie_proxy']
    sigma=float(np.std(y[cfg['valid']]-mu[cfg['valid']],ddof=1))
    p_low=norm.cdf((4.5-mu)/sigma); p_high=1-norm.cdf((14.5-mu)/sigma)
    p_mod=np.clip(1-p_low-p_high,0,1)
    probs=np.column_stack([p_low,p_mod,p_high])
    # valid-tuned P(High) threshold by High F1
    def high_f1(mask,thr):
        ph=probs[mask,2]>=thr; th=y[mask]>14
        tp=int((ph&th).sum()); fp=int((ph&~th).sum()); fn=int((~ph&th).sum())
        return 2*tp/max(2*tp+fp+fn,1)
    thr_grid=[round(0.01*i,2) for i in range(1,21)]
    best_thr=max(thr_grid,key=lambda th:high_f1(cfg['valid'],th))
    summary[track]=dict(calibrated_rule=best_rule,calibration_grid=grid,best_iterations=best_iters,
                        sigma_valid=round(sigma,3),valid_tuned_phigh_threshold=best_thr,
                        valid_tuned_phigh_f1_valid=round(high_f1(cfg['valid'],best_thr),3),slices={})
    for sname,smask in cfg['slices'].items():
        summary[track]['slices'][sname]={}
        for period,pmask in [('all_months',np.ones(N,bool)),('apr_sep',season)]:
            m=smask&pmask
            entry={}
            for pname,pred in preds.items():
                entry[pname]=metrics(m,pred)
                if period=='all_months':
                    entry[pname]['per_station']=per_station(m,pred)
                    entry[pname]['station_clustered_ci95']=clustered_ci(m,pred)
                print(track,sname,period,pname,entry[pname]['mae_bu'],entry[pname]['qwk'],entry[pname]['high_recall'],entry[pname]['high_fpr_pct'])
            # probability quality for primary model
            yt=strata(y[m]); onehot=np.eye(3)[yt]
            rps=float(np.mean(np.sum((np.cumsum(probs[m],axis=1)-np.cumsum(onehot,axis=1))**2,axis=1)/2))
            entry['lgb_tweedie_proxy']['prob_rps']=round(rps,4)
            ph=probs[m,2]>=best_thr; th_=(y[m]>14)
            entry['lgb_tweedie_proxy']['valid_tuned_phigh_operating_point']=dict(
                threshold=best_thr,high_recall=f"{int((ph&th_).sum())}/{int(th_.sum())}",
                high_recall_pct=round(float((ph&th_).sum()/max(th_.sum(),1)*100),1),
                high_fpr_pct=round(float((ph&~th_).sum()/max((~th_).sum(),1)*100),2),
                high_precision_pct=round(float((ph&th_).sum()/max(ph.sum(),1)*100),1))
            entry['lgb_tweedie_proxy']['phigh_sweep']=[
                dict(threshold=th,
                     high_recall_pct=round(float(((probs[m,2]>=th)&(y[m]>14)).sum()/max((y[m]>14).sum(),1)*100),1),
                     high_fpr_pct=round(float(((probs[m,2]>=th)&(y[m]<=14)).sum()/max((y[m]<=14).sum(),1)*100),2))
                for th in (0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2)]
            summary[track]['slices'][sname][period]=entry
    for pname,pred in preds.items(): all_preds[f'{track}_{pname}']=pred
    all_preds[f'{track}_p_high_tweedie_proxy']=probs[:,2]

with open(OUT+'exp3_revised_summary.json','w') as f: json.dump(summary,f,indent=1)
cols=sorted(all_preds)
with open(OUT+'exp3_revised_predictions.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['station_id','station_split','start','year','season_apr_sep','bu_true']+cols)
    for i,r in enumerate(rows):
        w.writerow([r['station_id'],split_of[r['station_id']],r['start'],r['year'],r['season'],y[i]]+
                   [round(float(all_preds[c][i]),4) for c in cols])
print('\nsaved station_split.csv exp3_revised_summary.json exp3_revised_predictions.csv')

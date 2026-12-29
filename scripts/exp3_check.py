import pyarrow.parquet as pq, collections, math, json, csv, random
import numpy as np
import lightgbm as lgb

P='/path/to/Workspace/plb_pipeline/output/agroclim_hourly.parquet'
OUT='/path/to/Workspace/plb_pipeline/output/'
t=pq.read_table(P, columns=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac'])
def col(name,lo,hi):
    a=np.array([np.nan if v is None else float(v) for v in t[name].to_pylist()],dtype=float)
    a[(a<lo)|(a>hi)]=np.nan
    return a
station=np.array(t['station_id'].to_pylist())
ts=np.array([str(x) for x in t['timestamp'].to_pylist()])
temp=col('temp_c',-25,45); rh=col('rh_pct',0,100); rain=col('rain_mm',0,150); lwd=col('lwd_frac',0,1)

def bu_day(wet_h,mt):
    if wet_h<7 or mt is None or (isinstance(mt,float) and math.isnan(mt)) or mt<3 or mt>27: return 0
    if mt>=23: return 0 if wet_h<=9 else 1 if wet_h<=18 else 2
    if mt>=13: return 1 if wet_h<=9 else 2 if wet_h<=12 else 3 if wet_h<=15 else 4 if wet_h<=18 else 5 if wet_h<=21 else 6
    if mt>=8:  return 0 if wet_h<=9 else 1 if wet_h<=12 else 2 if wet_h<=15 else 3 if wet_h<=18 else 4 if wet_h<=21 else 5
    return 0 if wet_h<=12 else 1 if wet_h<=18 else 2

def bu_window(wet,temp_w):
    total=0
    for day in range(6):
        w=wet[day*24:(day+1)*24]; tt=temp_w[day*24:(day+1)*24]
        best_len=0; best_mt=None; cur_len=0; cur_t=[]
        for i in range(25):
            if i<24 and w[i]:
                cur_len+=1
                if not np.isnan(tt[i]): cur_t.append(tt[i])
            else:
                if cur_len>best_len:
                    best_len=cur_len; best_mt=float(np.mean(cur_t)) if cur_t else None
                cur_len=0; cur_t=[]
        total+=bu_day(best_len,best_mt)
    return total

def longest_run(mask):
    best=cur=0
    for v in mask:
        cur=cur+1 if v else 0; best=max(best,cur)
    return best

rows=[]; X=[]
for st in sorted(set(station.tolist())):
    idx=np.where(station==st)[0]
    order=np.argsort(ts[idx]); idx=idx[order]
    s_ts=ts[idx]; s_temp=temp[idx]; s_rh=rh[idx]; s_rain=rain[idx]; s_lwd=lwd[idx]
    starts=[i for i,x in enumerate(s_ts) if x[11:13]=='12']
    for s in starts[::7]:
        if s+144>len(idx): continue
        tw=s_temp[s:s+144]; rw=s_rh[s:s+144]; pw=s_rain[s:s+144]; lw=s_lwd[s:s+144]
        valid=~np.isnan(tw)&~np.isnan(rw)&~np.isnan(lw)
        if valid.sum()<137: continue
        if longest_run(~valid)>3: continue
        v=valid
        # dewpoint / DPD / VPD on valid hours
        a,b=17.27,237.7
        tv=tw[v]; rv=rw[v]
        alpha=(a*tv/(b+tv))+np.log(np.clip(rv,0.01,100)/100.0)
        td=b*alpha/(a-alpha); dpd=tv-td
        es=0.6108*np.exp(17.27*tv/(tv+237.3)); vpd=es*(1-rv/100.0)
        feat=[tv.mean(),tv.min(),tv.max(),tv.std(),float(((tv>=10)&(tv<=24)).sum()),
              rv.mean(),rv.max(),float((rv>=90).sum()),float(longest_run(rw>=90)),
              float(np.nansum(pw)),float((pw>0.1).sum()),
              float(dpd.mean()),float(dpd.min()),float((dpd<=2).sum()),
              float(vpd.mean()),float(vpd.min()),float(1-valid.sum()/144)]
        # wet masks over full 144h (NaN -> not wet), same as earlier scripts
        wet_lwd=(lw>=0.5)
        wet_rh=(rw>=90)
        with np.errstate(invalid='ignore',divide='ignore'):
            alpha_all=(a*tw/(b+tw))+np.log(np.clip(rw,0.01,100)/100.0)
            td_all=b*alpha_all/(a-alpha_all); dpd_all=tw-td_all
        wet_dpd=(dpd_all<=2)&~np.isnan(dpd_all)
        bu_true=bu_window(wet_lwd,tw)
        yr=int(s_ts[s][:4]); mo=int(s_ts[s][5:7])
        split='train' if yr<=2019 else 'valid' if yr<=2022 else 'test'
        rows.append(dict(station_id=str(st),start=s_ts[s],split=split,season=int(4<=mo<=9),
                         bu_true=bu_true,rule_rh90=bu_window(wet_rh,tw),rule_dpd2=bu_window(wet_dpd,tw)))
        X.append(feat)
X=np.array(X,float); y=np.array([r['bu_true'] for r in rows],float)
split=np.array([r['split'] for r in rows]); season=np.array([r['season'] for r in rows],bool)
stations=np.array([r['station_id'] for r in rows])
print('windows',len(y),collections.Counter(split.tolist()))
print('strata locked <=4/5-14/>14',collections.Counter(np.where(y<=4,'low',np.where(y<=14,'moderate','high')).tolist()))
assert len(y)==62052, len(y)

def stratum(bu,low_max=4):
    return np.where(bu<=low_max,0,np.where(bu<=14,1,2))
def qwk(yt,yp):
    O=np.zeros((3,3)); 
    for a_,b_ in zip(yt,yp): O[a_,b_]+=1
    W=np.array([[(i-j)**2/4 for j in range(3)] for i in range(3)],float)
    E=np.outer(O.sum(1),O.sum(0))/max(O.sum(),1)
    return 1-(W*O).sum()/max((W*E).sum(),1e-12)
def metrics(yt,yp,low_max=4):
    yp=np.clip(yp,0,None); st_,sp=stratum(yt,low_max),stratum(yp,low_max)
    high=st_==2; tp=int(((sp==2)&high).sum()); fp=int(((sp==2)&~high).sum())
    f1s=[]
    for k in range(3):
        tp_k=int(((sp==k)&(st_==k)).sum()); fp_k=int(((sp==k)&(st_!=k)).sum()); fn_k=int(((sp!=k)&(st_==k)).sum())
        pr=tp_k/(tp_k+fp_k) if tp_k+fp_k else 0; rc=tp_k/(tp_k+fn_k) if tp_k+fn_k else 0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return dict(n=int(len(yt)),high_n=int(high.sum()),high_pct=round(float(high.mean()*100),2),
        mae_bu=round(float(np.mean(np.abs(yt-yp))),3),rmse_bu=round(float(np.sqrt(np.mean((yt-yp)**2))),3),
        qwk=round(float(qwk(st_,sp)),3),macro_f1=round(float(np.mean(f1s)),3),
        high_recall=f"{tp}/{int(high.sum())}",high_recall_pct=round(tp/max(int(high.sum()),1)*100,1),
        high_precision_pct=round(tp/max(tp+fp,1)*100,1),
        decision_flip_pct=round(float((st_!=sp).mean()*100),2))

def train_lgb(train_mask,valid_mask):
    ds=lgb.Dataset(X[train_mask],label=np.log1p(y[train_mask]))
    dv=lgb.Dataset(X[valid_mask],label=np.log1p(y[valid_mask]),reference=ds)
    params=dict(objective='regression',learning_rate=0.05,num_leaves=63,subsample=0.9,subsample_freq=1,
                colsample_bytree=0.9,seed=42,verbose=-1)
    m=lgb.train(params,ds,num_boost_round=600,valid_sets=[dv],callbacks=[lgb.early_stopping(50,verbose=False)])
    return np.expm1(m.predict(X,num_iteration=m.best_iteration)),int(m.best_iteration)

# Temporal: all stations, train<=2019 valid 2020-22 test>=2023
pred_t,best_t=train_lgb(split=='train',split=='valid')
# Spatial: 8 held-out stations, seed 42 sample of sorted station ids; train/valid years on other stations, test years on held-out
all_st=sorted(set(stations.tolist()))
held=sorted(random.Random(42).sample(all_st,8))
is_held=np.isin(stations,held)
pred_s,best_s=train_lgb((split=='train')&~is_held,(split=='valid')&~is_held)
print('held_out_stations',held)
print('best_iteration temporal',best_t,'spatial',best_s)

preds={'LightGBM_LWDfree_temporal':pred_t,'LightGBM_LWDfree_spatial':pred_s,
       'rule_RH90':np.array([r['rule_rh90'] for r in rows],float),
       'rule_DPD2':np.array([r['rule_dpd2'] for r in rows],float)}
subsets={'temporal_test':split=='test','spatial_test_heldout_2023_25':(split=='test')&is_held}
summary={}
for sname,smask in subsets.items():
    for period,pmask in [('all_months',np.ones(len(y),bool)),('apr_sep',season)]:
        m=smask&pmask
        for pname,pred in preds.items():
            if pname.startswith('LightGBM') and ((sname=='temporal_test')!=(pname.endswith('temporal'))): continue
            key=f"{sname}|{period}|{pname}"
            summary[key]=metrics(y[m],pred[m])
            summary[key]['alt_cutoff_low_lt7']={k:metrics(y[m],pred[m],low_max=6)[k] for k in ['qwk','decision_flip_pct','high_recall']}
            print(key,summary[key])
summary['_meta']=dict(windows=int(len(y)),held_out_stations=held,best_iteration_temporal=best_t,best_iteration_spatial=best_s,
    features=17,strata_locked='low BU<=4, moderate 5-14, high BU>14',season='window start month Apr-Sep',
    decision_flip='predicted stratum != true stratum')
with open(OUT+'exp3_check_summary.json','w') as f: json.dump(summary,f,indent=1)
with open(OUT+'exp3_check_predictions.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['station_id','start','split','season_apr_sep','held_out','bu_true','pred_lightgbm_temporal','pred_lightgbm_spatial','rule_rh90','rule_dpd2'])
    for i,r in enumerate(rows):
        w.writerow([r['station_id'],r['start'],r['split'],r['season'],int(is_held[i]),r['bu_true'],round(float(pred_t[i]),3),round(float(pred_s[i]),3),r['rule_rh90'],r['rule_dpd2']])
print('saved exp3_check_summary.json exp3_check_predictions.csv')

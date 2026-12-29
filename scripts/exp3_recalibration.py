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

# P(R|E) recalibration (Gemini design, Enid numpy/scipy implementation;
# sklearn unavailable on laptop) + delta=1.5 / leave-neighbour-out sensitivity.
from scipy.optimize import minimize
summary=json.load(open(OUT+'exp3_revised_summary.json'))
split_of={}
with open(OUT+'station_split.csv') as f:
    for r in csv.DictReader(f): split_of[r['station_id']]=r['station_split']
st_split=np.array([split_of[s] for s in stations])
is_elig=np.isin(st_split,['train','valid','test'])
pred_rows=list(csv.DictReader(open(OUT+'exp3_revised_predictions.csv')))
assert len(pred_rows)==N
assert all(pred_rows[i]['station_id']==rows[i]['station_id'] and pred_rows[i]['start']==rows[i]['start'] for i in range(N))
def strata(bu): return np.where(bu<=4,0,np.where(bu<=14,1,2))
yt=strata(y)
def raw_probs(mu,sigma):
    p_low=norm.cdf((4.5-mu)/sigma); p_high=1-norm.cdf((14.5-mu)/sigma)
    p_mod=np.clip(1-p_low-p_high,0,1)
    P=np.column_stack([p_low,p_mod,p_high]); return P/P.sum(axis=1,keepdims=True)
def prob_metrics(mask,P):
    onehot=np.eye(3)[yt[mask]]; p=P[mask]
    rps=float(np.mean(np.sum((np.cumsum(p,axis=1)-np.cumsum(onehot,axis=1))**2,axis=1)/2))
    brier=float(np.mean(np.sum((p-onehot)**2,axis=1)))
    eces=[]
    for k in range(3):
        ece=0.0
        for lo in np.arange(0,1,0.1):
            m=(p[:,k]>=lo)&(p[:,k]<lo+0.1 if lo<0.9 else p[:,k]<=1.0)
            if m.sum(): ece+=m.mean()*abs(p[m,k].mean()-onehot[m,k].mean())
        eces.append(ece)
    arg=np.argmax(p,axis=1); high=yt[mask]==2
    return dict(n=int(mask.sum()),rps=round(rps,4),brier=round(brier,4),
                ece_classwise_mean=round(float(np.mean(eces)),4),
                argmax_high_recall=f"{int(((arg==2)&high).sum())}/{int(high.sum())}",
                argmax_high_recall_pct=round(float(((arg==2)&high).sum()/max(high.sum(),1)*100),1),
                mean_p_high=round(float(p[:,2].mean()),4),true_high_rate=round(float(high.mean()),4))
def fit_platt(P,yv):
    X=np.column_stack([np.log(np.clip(P,1e-6,1-1e-6)),np.ones(len(P))])
    Y=np.eye(3)[yv]
    def loss(w):
        W=w.reshape(4,3); Z=X@W; Z=Z-Z.max(axis=1,keepdims=True)
        logp=Z-np.log(np.exp(Z).sum(axis=1,keepdims=True))
        return -float(np.mean(np.sum(Y*logp,axis=1)))+1e-4*float(np.sum(W[:3]**2))
    res=minimize(loss,np.zeros(12),method='L-BFGS-B')
    return res.x.reshape(4,3)
def apply_platt(P,W):
    X=np.column_stack([np.log(np.clip(P,1e-6,1-1e-6)),np.ones(len(P))])
    Z=X@W; Z=Z-Z.max(axis=1,keepdims=True); E=np.exp(Z)
    return E/E.sum(axis=1,keepdims=True)
def pava(x,yv):
    order=np.argsort(x); xs,ys=x[order],yv[order].astype(float)
    vals=[]; wgts=[]; starts=[]
    for i,v in enumerate(ys):
        vals.append(v); wgts.append(1.0); starts.append(i)
        while len(vals)>1 and vals[-2]>vals[-1]:
            w=wgts[-2]+wgts[-1]; v=(vals[-2]*wgts[-2]+vals[-1]*wgts[-1])/w
            vals=vals[:-2]+[v]; wgts=wgts[:-2]+[w]; starts=starts[:-1]
    fitted=np.empty(len(ys))
    bounds=starts+[len(ys)]
    for j in range(len(vals)): fitted[bounds[j]:bounds[j+1]]=vals[j]
    return xs,fitted
def fit_isotonic(P,yv):
    return [pava(P[:,k],(yv==k).astype(float)) for k in range(3)]
def apply_isotonic(P,cals):
    out=np.zeros_like(P)
    for k,(xs,fit) in enumerate(cals):
        out[:,k]=np.interp(P[:,k],xs,fit)
    out=np.clip(out,1e-6,None); return out/out.sum(axis=1,keepdims=True)

tracks={
 'temporal':dict(mu_col='temporal_lgb_tweedie_proxy',sigma=summary['temporal']['sigma_valid'],
   valid=is_elig&(years>=2020)&(years<=2022),
   slices={'temporal_test_2023_25':is_elig&(years>=2023)}),
 'spatial':dict(mu_col='spatial_lgb_tweedie_proxy',sigma=summary['spatial']['sigma_valid'],
   valid=(st_split=='valid')&(years<=2019),
   slices={'pure_spatial_test_le2019':(st_split=='test')&(years<=2019),
           'spatio_temporal_test_2023_25':(st_split=='test')&(years>=2023)}),
}
out={'_meta':dict(method='Gemini: multinomial Platt (vector scaling) vs per-class isotonic; Enid fix: 5-fold CV inside Valid for selection (not fit-and-eval on same Valid), then fit full Valid, apply Test; numpy/scipy implementation, sklearn unavailable')}
calibrated={}
for track,cfg in tracks.items():
    mu=np.array([float(r[cfg['mu_col']]) for r in pred_rows])
    P=raw_probs(mu,cfg['sigma']); va=cfg['valid']
    # 5-fold stratified CV inside Valid
    rng=np.random.default_rng(SEED); fold=np.zeros(N,int)
    idx=np.where(va)[0]
    for k in range(3):
        ii=idx[yt[idx]==k]; rng.shuffle(ii); fold[ii]=np.arange(len(ii))%5
    oof_platt=np.zeros_like(P); oof_iso=np.zeros_like(P)
    for fd in range(5):
        tr=va&(fold!=fd); te=va&(fold==fd)
        oof_platt[te]=apply_platt(P[te],fit_platt(P[tr],yt[tr]))
        oof_iso[te]=apply_isotonic(P[te],fit_isotonic(P[tr],yt[tr]))
    cv={'raw':prob_metrics(va,P),'platt':prob_metrics(va,oof_platt),'isotonic':prob_metrics(va,oof_iso)}
    chosen='platt' if cv['platt']['rps']<=cv['isotonic']['rps'] else 'isotonic'
    print(track,'valid CV',cv,'chosen',chosen)
    P_platt=apply_platt(P,fit_platt(P[va],yt[va]))
    P_iso=apply_isotonic(P,fit_isotonic(P[va],yt[va]))
    P_chosen=P_platt if chosen=='platt' else P_iso
    calibrated[track]=P_chosen
    entry=dict(sigma=cfg['sigma'],valid_cv=cv,chosen_calibrator=chosen,slices={})
    for sname,smask in cfg['slices'].items():
        entry['slices'][sname]={name:prob_metrics(smask,PP) for name,PP in
                                [('raw',P),('platt',P_platt),('isotonic',P_iso)]}
        print(track,sname,entry['slices'][sname])
    out[track]=entry

# Sensitivity 1: delta=1.5 vs locked delta=2.0 rule on test slices
def rule_metrics(mask,pred):
    high=y[mask]>14; sp=strata(np.clip(pred[mask],0,None))
    return dict(n=int(mask.sum()),mae=round(float(np.mean(np.abs(y[mask]-pred[mask]))),3),
        high_recall=f"{int(((sp==2)&high).sum())}/{int(high.sum())}",
        high_recall_pct=round(float(((sp==2)&high).sum()/max(high.sum(),1)*100),1),
        high_fpr_pct=round(float(((sp==2)&~high).sum()/max((~high).sum(),1)*100),2))
slices_all={'temporal_test_2023_25':is_elig&(years>=2023),
            'pure_spatial_test_le2019':(st_split=='test')&(years<=2019),
            'spatio_temporal_test_2023_25':(st_split=='test')&(years>=2023)}
out['delta_sensitivity']={}
for delta in (1.5,2.0):
    pred=bu_from_wet((DPD<=delta)|(RAIN>=0.5),TEMP)
    out['delta_sensitivity'][str(delta)]={s:rule_metrics(m,pred) for s,m in slices_all.items()}
print('delta sensitivity',out['delta_sensitivity'])
# Sensitivity 2: leave neighbour Test station 30117002 out
out['leave_neighbour_out_30117002']={}
rule_pred=np.array([float(r['temporal_rule_calibrated_DPD_rain']) for r in pred_rows])
for sname,smask in slices_all.items():
    if 'temporal_test' in sname and 'spatio' not in sname: continue
    out['leave_neighbour_out_30117002'][sname]={
        'with':rule_metrics(smask,rule_pred),
        'without_30117002':rule_metrics(smask&(stations!='30117002'),rule_pred)}
print('leave neighbour out',out['leave_neighbour_out_30117002'])
with open(OUT+'exp3_recalibration_summary.json','w') as f: json.dump(out,f,indent=1)
with open(OUT+'exp3_calibrated_probs.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['station_id','station_split','start','year','bu_true',
      'temporal_p_low_cal','temporal_p_mod_cal','temporal_p_high_cal',
      'spatial_p_low_cal','spatial_p_mod_cal','spatial_p_high_cal'])
    for i,r in enumerate(rows):
        w.writerow([r['station_id'],st_split[i],r['start'],r['year'],y[i]]+
                   [round(float(calibrated[tr][i,k]),6) for tr in ('temporal','spatial') for k in range(3)])
print('saved exp3_recalibration_summary.json exp3_calibrated_probs.csv')

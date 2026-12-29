import pyarrow.parquet as pq, collections, math, json
import numpy as np
p='/path/to/Workspace/plb_pipeline/output/agroclim_hourly.parquet'
t=pq.read_table(p, columns=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac'])
d={c:t[c].to_pylist() for c in t.column_names}
def clean(v,lo,hi): return None if v is None or v<lo or v>hi else v
by=collections.defaultdict(list)
for i in range(t.num_rows):
    by[d['station_id'][i]].append((d['timestamp'][i],clean(d['temp_c'][i],-25,45),clean(d['rh_pct'][i],0,100),clean(d['rain_mm'][i],0,150),clean(d['lwd_frac'][i],0,1)))
def bu_day(wet_h,mt):
    if wet_h<7 or mt is None or mt<3 or mt>27: return 0
    if mt>=23: return 0 if wet_h<=9 else 1 if wet_h<=18 else 2
    if mt>=13: return 1 if wet_h<=9 else 2 if wet_h<=12 else 3 if wet_h<=15 else 4 if wet_h<=18 else 5 if wet_h<=21 else 6
    if mt>=8: return 0 if wet_h<=9 else 1 if wet_h<=12 else 2 if wet_h<=15 else 3 if wet_h<=18 else 4 if wet_h<=21 else 5
    return 0 if wet_h<=12 else 1 if wet_h<=18 else 2
def bu_window(w,wet_fn):
    total=0
    for day in range(6):
        dd=w[day*24:(day+1)*24]; best=(0,None); cur=[]
        for r in dd+[None]:
            if r is not None and wet_fn(r): cur.append(r)
            else:
                if len(cur)>best[0]:
                    tt=[x[1] for x in cur if x[1] is not None]
                    best=(len(cur),sum(tt)/len(tt) if tt else None)
                cur=[]
        total+=bu_day(best[0],best[1])
    return total
def dewpoint(temp,rh):
    if temp is None or rh is None or rh<=0: return None
    a,b=17.27,237.7; alpha=(a*temp/(b+temp))+math.log(rh/100)
    return b*alpha/(a-alpha)
X=[];y=[];splits=[];rule_rh=[];rule_dpd=[]
for st,rows in by.items():
    rows.sort(key=lambda r:r[0])
    starts=[i for i,r in enumerate(rows) if str(r[0])[11:13]=='12']
    for s in starts[::7]:
        if s+144>len(rows): continue
        w=rows[s:s+144]
        valid=[r for r in w if r[1] is not None and r[2] is not None and r[4] is not None]
        if len(valid)<137: continue
        gap=mx=0
        for r in w:
            if r[1] is None or r[2] is None or r[4] is None:
                gap+=1; mx=max(mx,gap)
            else: gap=0
        if mx>3: continue
        temps=np.array([r[1] for r in valid]); rhs=np.array([r[2] for r in valid])
        rains=np.array([r[3] or 0 for r in valid])
        dpds=np.array([r[1]-dewpoint(r[1],r[2]) for r in valid if dewpoint(r[1],r[2]) is not None])
        # longest RH>=90 run
        best=cur=0
        for r in w:
            cur=cur+1 if r[2] is not None and r[2]>=90 else 0; best=max(best,cur)
        feat=[temps.mean(),temps.min(),temps.max(),temps.std(),((temps>=10)&(temps<=24)).sum(),
              rhs.mean(),rhs.max(),(rhs>=90).sum(),best,rains.sum(),(rains>0.1).sum(),
              dpds.mean(),dpds.min(),(dpds<=2).sum(),1-len(valid)/144]
        X.append(feat); y.append(bu_window(w,lambda r:r[4] is not None and r[4]>=0.5))
        rule_rh.append(bu_window(w,lambda r:r[2] is not None and r[2]>=90))
        rule_dpd.append(bu_window(w,lambda r:dewpoint(r[1],r[2]) is not None and r[1]-dewpoint(r[1],r[2])<=2))
        yr=int(str(w[0][0])[:4]); splits.append('train' if yr<=2019 else 'valid' if yr<=2022 else 'test')
X=np.array(X,float); y=np.array(y,float); splits=np.array(splits)
print('windows',len(y),collections.Counter(splits.tolist()))
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, cohen_kappa_score, f1_score
from scipy.stats import spearmanr
def stratum(bu): return np.where(bu<=4,0,np.where(bu<=14,1,2))
def metrics(name,pred,mask):
    yt,yp=y[mask],np.clip(pred[mask],0,None)
    print(name,'MAE',round(mean_absolute_error(yt,yp),3),'RMSE',round(mean_squared_error(yt,yp)**.5,3),
          'R2',round(r2_score(yt,yp),3),'Spearman',round(spearmanr(yt,yp).statistic,3),
          'QWK',round(cohen_kappa_score(stratum(yt),stratum(yp),weights='quadratic'),3),
          'macroF1',round(f1_score(stratum(yt),stratum(yp),average='macro',zero_division=0),3),
          'high_recall',round(((stratum(yp)==2)&(stratum(yt)==2)).sum()/max((stratum(yt)==2).sum(),1),3))
test=splits=='test'; valid=splits=='valid'; train=splits=='train'
metrics('rule_RH90 test',np.array(rule_rh,float),test)
metrics('rule_DPD2 test',np.array(rule_dpd,float),test)
import lightgbm as lgb
model=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.05,num_leaves=63,subsample=0.9,colsample_bytree=0.9,random_state=42,verbose=-1)
model.fit(X[train],np.log1p(y[train]),eval_set=[(X[valid],np.log1p(y[valid]))],callbacks=[lgb.early_stopping(50,verbose=False)])
pred=np.expm1(model.predict(X))
metrics('LightGBM_LWDfree valid',pred,valid)
metrics('LightGBM_LWDfree test',pred,test)
print('best_iteration',model.best_iteration_)

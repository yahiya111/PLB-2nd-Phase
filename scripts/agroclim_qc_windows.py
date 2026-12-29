import pyarrow.parquet as pq, collections, csv, math
p='/path/to/Workspace/plb_pipeline/output/agroclim_hourly.parquet'
t=pq.read_table(p, columns=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac'])
d={c:t[c].to_pylist() for c in t.column_names}
# QC flag+NaN counts
qc=collections.Counter()
def clean(v,lo,hi,name):
    if v is None: return None
    if v<lo or v>hi:
        qc[name]+=1; return None
    return v
rows_by_station=collections.defaultdict(list)
miss_year=collections.Counter(); tot_year=collections.Counter()
for i in range(t.num_rows):
    ts=d['timestamp'][i]
    temp=clean(d['temp_c'][i],-25,45,'temp'); rh=clean(d['rh_pct'][i],0,100,'rh')
    rain=clean(d['rain_mm'][i],0,150,'rain'); lwd=clean(d['lwd_frac'][i],0,1,'lwd')
    y=str(ts)[:4]; tot_year[y]+=1
    if lwd is None: miss_year[y]+=1
    rows_by_station[d['station_id'][i]].append((ts,temp,rh,rain,lwd))
print('QC flagged to NaN:',dict(qc))
print('lwd missing % by year (recent):',{y:round(miss_year[y]/tot_year[y]*100,1) for y in sorted(tot_year)[-8:]})
# 144h windows step 168h, >=137 valid (lwd+temp+rh), max consecutive invalid gap <=3
out=[]
for st,rows in rows_by_station.items():
    rows.sort(key=lambda r:r[0])
    for s in range(0,len(rows)-143,168):
        w=rows[s:s+144]
        valid=[r for r in w if r[1] is not None and r[2] is not None and r[4] is not None]
        if len(valid)<137: continue
        gap=mx=0
        for r in w:
            if r[1] is None or r[2] is None or r[4] is None:
                gap+=1; mx=max(mx,gap)
            else: gap=0
        if mx>3: continue
        wet=sum(r[4] for r in valid)
        fav=sum(r[4] for r in valid if 10<=r[1]<=24)
        rh90=sum(1 for r in valid if r[2]>=90)
        rain=sum(r[3] or 0 for r in valid)
        tmean=sum(r[1] for r in valid)/len(valid)
        # Hutton-like: 2 consecutive days min temp>=10 and RH>=90 for >=6h each (approx on window days)
        hut=0
        for day in range(5):
            d1=w[day*24:(day+1)*24]; d2=w[(day+1)*24:(day+2)*24]
            def ok(dd):
                tt=[r[1] for r in dd if r[1] is not None]
                return tt and min(tt)>=10 and sum(1 for r in dd if r[2] is not None and r[2]>=90)>=6
            if ok(d1) and ok(d2): hut+=1
        stratum='high' if fav>=18 or hut>=1 else 'low' if fav<6 and hut==0 else 'moderate'
        yr=int(str(w[0][0])[:4])
        split='train' if yr<=2019 else 'valid' if yr<=2022 else 'test'
        out.append([st,str(w[0][0]),split,len(valid),round(wet,2),round(fav,2),rh90,round(rain,2),round(tmean,2),hut,stratum])
print('windows kept:',len(out))
print('by split',collections.Counter(r[2] for r in out))
print('by stratum',collections.Counter(r[10] for r in out))
print('split x stratum',collections.Counter((r[2],r[10]) for r in out))
with open('/path/to/Workspace/plb_pipeline/output/agroclim_windows_alt1.csv','w',newline='') as f:
    wtr=csv.writer(f); wtr.writerow(['station_id','start','split','valid_hours','wet_hours','favourable_wet_hours','rh90_hours','rain_mm','temp_mean','hutton_pairs','stratum']); wtr.writerows(out)
print('saved agroclim_windows_alt1.csv')

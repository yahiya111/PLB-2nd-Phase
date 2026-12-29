import pyarrow.parquet as pq, collections, csv
p='/path/to/Workspace/plb_pipeline/output/agroclim_hourly.parquet'
t=pq.read_table(p, columns=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac'])
d={c:t[c].to_pylist() for c in t.column_names}
def clean(v,lo,hi):
    return None if v is None or v<lo or v>hi else v
by=collections.defaultdict(list)
for i in range(t.num_rows):
    by[d['station_id'][i]].append((d['timestamp'][i],clean(d['temp_c'][i],-25,45),clean(d['rh_pct'][i],0,100),clean(d['lwd_frac'][i],0,1)))
def bu_day(wet_h,mt):
    if wet_h<7 or mt is None or mt<3 or mt>27: return 0
    if mt>=23: return 0 if wet_h<=9 else 1 if wet_h<=18 else 2
    if mt>=13: return 1 if wet_h<=9 else 2 if wet_h<=12 else 3 if wet_h<=15 else 4 if wet_h<=18 else 5 if wet_h<=21 else 6
    if mt>=8: return 0 if wet_h<=9 else 1 if wet_h<=12 else 2 if wet_h<=15 else 3 if wet_h<=18 else 4 if wet_h<=21 else 5
    return 0 if wet_h<=12 else 1 if wet_h<=18 else 2
def sv_day(wet_h,mt):
    if wet_h<10 or mt is None: return 0
    if 7.2<=mt<=11.6: return 0 if wet_h<=15 else 1 if wet_h<=18 else 2 if wet_h<=21 else 3 if wet_h<=24 else 4
    if 11.6<mt<=15: return 0 if wet_h<=12 else 1 if wet_h<=15 else 2 if wet_h<=18 else 3 if wet_h<=21 else 4
    if 15<mt<=26.6: return 1 if wet_h<=12 else 2 if wet_h<=15 else 3 if wet_h<=18 else 4
    return 0
out=[]
for st,rows in by.items():
    rows.sort(key=lambda r:r[0])
    starts=[i for i,r in enumerate(rows) if str(r[0])[11:13]=='12']
    for s in starts[::7]:
        if s+144>len(rows): continue
        w=rows[s:s+144]
        valid=sum(1 for r in w if r[1] is not None and r[2] is not None and r[3] is not None)
        if valid<137: continue
        gap=mx=0
        for r in w:
            if r[1] is None or r[2] is None or r[3] is None:
                gap+=1; mx=max(mx,gap)
            else: gap=0
        if mx>3: continue
        bu=sv=0
        for day in range(6):
            dd=w[day*24:(day+1)*24]
            best=(0,None); cur=[]
            for r in dd+[None]:
                if r is not None and r[3] is not None and r[3]>=0.5:
                    cur.append(r)
                else:
                    if len(cur)>best[0]:
                        tt=[x[1] for x in cur if x[1] is not None]
                        best=(len(cur),sum(tt)/len(tt) if tt else None)
                    cur=[]
            bu+=bu_day(best[0],best[1]); sv+=sv_day(best[0],best[1])
        stratum='low' if bu<=4 else 'moderate' if bu<=14 else 'high'
        yr=int(str(w[0][0])[:4]); mo=int(str(w[0][0])[5:7])
        split='train' if yr<=2019 else 'valid' if yr<=2022 else 'test'
        out.append([st,str(w[0][0]),split,bu,sv,stratum,1 if 4<=mo<=9 else 0])
print('windows',len(out))
print('stratum',collections.Counter(r[5] for r in out))
print('split x stratum',collections.Counter((r[2],r[5]) for r in out))
tr=[r for r in out if r[2]=='train']
print('P_clim train',{k:round(v/len(tr)*100,1) for k,v in collections.Counter(r[5] for r in tr).items()})
season=[r for r in tr if r[6]]
print('P_clim train Apr-Sep',{k:round(v/len(season)*100,1) for k,v in collections.Counter(r[5] for r in season).items()},len(season))
with open('/path/to/Workspace/plb_pipeline/output/agroclim_simcast_windows_noon.csv','w',newline='') as f:
    wtr=csv.writer(f); wtr.writerow(['station_id','start','split','bu_total','sv_total','stratum','potato_season']); wtr.writerows(out)
print('saved')

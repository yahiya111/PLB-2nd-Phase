import csv, gzip, glob, collections, os
from datetime import datetime, timedelta
WS='/path/to/Workspace'
out=WS+'/plb_pipeline/output/agroclim_hourly_unified.csv.gz'
cols=['station_id','timestamp','temp_c','rh_pct','rain_mm','lwd_frac','i5','par_h','rg','u8','u9','vt','vx']
stats=collections.Counter(); stations={}
with gzip.open(out,'wt',newline='') as fh:
    w=csv.writer(fh); w.writerow(cols)
    for path in sorted(glob.glob(WS+'/Agroclim/*_hourly_*.csv')):
        rows={}
        for r in csv.DictReader(open(path,errors='replace')):
            ts=datetime.fromisoformat(r['date_j'])+timedelta(hours=int(r['heure'])-1)
            def clean(v,lo,hi,key):
                if v=='': return ''
                try: x=float(v)
                except: stats[key+'_bad']+=1; return ''
                if x<lo or x>hi: stats[key+'_invalid']+=1; return ''
                return v
            rows[ts]=[r['station_id'],ts.isoformat(),r['t'],clean(r['u'],0,100,'rh'),r['rr'],clean(r['h'],0,1,'lwd'),r['i5'],r['par_h'],r['rg'],r['u8'],r['u9'],r['vt'],r['vx']]
        sid=list(rows.values())[0][0]; start,end=min(rows),max(rows)
        n=0; miss=collections.Counter(); ts=start
        while ts<=end:
            row=rows.get(ts)
            if row is None:
                row=[sid,ts.isoformat()]+['']*11; stats['grid_filled_hours']+=1
            for i,c in enumerate(cols):
                if row[i]=='': miss[c]+=1
            w.writerow(row); n+=1; ts+=timedelta(hours=1)
        stations[sid]=dict(station_id=sid,start=start.isoformat(),end=end.isoformat(),hours=n,
            lwd_missing_pct=round(100*miss['lwd_frac']/n,2),temp_missing_pct=round(100*miss['temp_c']/n,2),rh_missing_pct=round(100*miss['rh_pct']/n,2))
        stats['rows']+=n; print(sid,n,flush=True)
# station metadata from combined file (city/location/lat/lon/altitude)
meta={}
with gzip.open(WS+'/Agroclim/AgroClim_Combined_2010_2025.csv.gz','rt',errors='replace') as fh:
    for r in csv.DictReader(fh):
        if r['station_id'] not in meta:
            meta[r['station_id']]=dict(city=r['city'],location=r['location'],altitude_m=r['altitude_m'],longitude=r['longitude'],latitude=r['latitude'])
        if len(meta)>=54: break
with open(WS+'/plb_pipeline/output/agroclim_stations.csv','w',newline='') as fh:
    fields=['station_id','city','location','latitude','longitude','altitude_m','start','end','hours','lwd_missing_pct','temp_missing_pct','rh_missing_pct']
    w=csv.DictWriter(fh,fieldnames=fields); w.writeheader()
    for sid in sorted(stations): w.writerow({**stations[sid],**meta.get(sid,{})})
print(stats); print('size',os.path.getsize(out))

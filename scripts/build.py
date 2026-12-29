import csv, gzip, json, random, collections, statistics, urllib.request
from datetime import datetime, timedelta
WS='/path/to/Workspace'; OUT=WS+'/plb_pipeline/output'
random.seed(20261229)
def fnum(x):
    try: return float(x)
    except: return None
def features(hours):
    wet=sum(h['lw'] for h in hours if h['lw'] is not None)
    fav=sum(h['lw'] for h in hours if h['lw'] is not None and h['t'] is not None and 10<=h['t']<=24)
    rh90=sum(1 for h in hours if h['rh'] is not None and h['rh']>=90)
    rain=sum(h['rain'] or 0 for h in hours)
    temps=[h['t'] for h in hours if h['t'] is not None]
    dok=[]
    for i in range(6):
        d=hours[i*24:(i+1)*24]; dt=[h['t'] for h in d if h['t'] is not None]
        dok.append(bool(dt) and min(dt)>=10 and sum(1 for h in d if h['rh'] is not None and h['rh']>=90)>=6)
    hutton=sum(1 for i in range(5) if dok[i] and dok[i+1])
    run=0; qual=0; longest=0
    for h in hours:
        ok=(h['t'] is not None and h['t']>10 and ((h['lw'] or 0)>=0.5 or (h['rh'] or 0)>=90))
        run=run+1 if ok else 0; longest=max(longest,run)
        if run==10: qual+=1
    stratum='low' if (fav<6 and hutton==0) else ('high' if (fav>=18 or hutton>=1) else 'moderate')
    return dict(wet_hours=round(wet,2),fav_wet_hours=round(fav,2),rh90_hours=rh90,rain_mm=round(rain,2),
        temp_mean=round(statistics.mean(temps),2) if temps else None,
        hutton_pairs=hutton,qualifying_10h_events=qual,longest_wet_run=longest,stratum=stratum)
def windows(series):
    out=[]; i=0
    while i+144<=len(series):
        w=series[i:i+144]
        if (w[-1]['ts']-w[0]['ts'])==timedelta(hours=143):
            if sum(1 for h in w if h['lw'] is not None and h['t'] is not None and h['rh'] is not None)>=130: out.append(w)
        i+=168
    return out
traj=[]; hourly=[]
def add(source,site,series,measured):
    for w in windows(series):
        tid=f"{source}_{site}_{w[0]['ts'].strftime('%Y%m%d%H')}"
        yr=w[0]['ts'].year
        split='train' if yr<=2022 else ('valid' if yr==2023 else 'test')
        traj.append(dict(trajectory_id=tid,source=source,site_id=str(site),start_utc=w[0]['ts'].isoformat(),
            end_utc=w[-1]['ts'].isoformat(),split=split,lw_measured=int(measured),**features(w)))
        for j,h in enumerate(w): hourly.append((tid,j,h['ts'].isoformat(),h['t'],h['rh'],h['rain'],h['wind'],h['lw']))
print('AgroClim...',flush=True)
by=collections.defaultdict(list)
with gzip.open(WS+'/Agroclim/AgroClim_Combined_2010_2025.csv.gz','rt',errors='replace') as fh:
    for r in csv.DictReader(fh):
        if int(r['year'])<2015: continue
        ts=datetime.fromisoformat(r['date_j'])+timedelta(hours=int(r['heure'])-1)
        by[r['station_id']].append(dict(ts=ts,t=fnum(r['t']),rh=fnum(r['u_clean']) or fnum(r['u']),
            rain=fnum(r['rr']),wind=fnum(r['vt']),lw=fnum(r['h'])))
for site,s in by.items():
    s.sort(key=lambda x:x['ts']); add('agroclim',site,s,True)
print('agroclim traj',len(traj),flush=True)
for i in range(1,8):
    s=[]
    for r in csv.DictReader(open(f'{WS}/sensor_audit/downloads/politecnico/site{i}.csv')):
        s.append(dict(ts=datetime.fromisoformat(r['time']),t=fnum(r['temperature']),rh=fnum(r['rh']),
            rain=fnum(r['rain']),wind=fnum(r['wind_speed']),lw=max(fnum(r['leaf_top']) or 0,fnum(r['leaf_bot']) or 0)/100))
    add('politecnico',f'site{i}',s,True)
print('politecnico traj',len(traj),flush=True)
calib={}
for pilot,path in [(14,'/path/to/Downloads/pilot_14.0.csv'),(15,'/path/to/Downloads/pilot_15.0.csv')]:
    agg=collections.defaultdict(lambda: collections.defaultdict(list))
    want={'Air temperature':'t','Air humidity':'rh','Rain':'rain','Wind speed':'wind','Leaf wetness':'lw'}
    for r in csv.DictReader(open(path,errors='replace')):
        if r['metric_type'] not in want: continue
        ts=datetime.fromisoformat(r['metric_timestamp_utc']).replace(tzinfo=None,minute=0,second=0,microsecond=0)
        agg[ts][want[r['metric_type']]].append(float(r['metric_value']))
    s=[]; dry=[]; wetd=[]
    for ts in sorted(agg):
        d={k:statistics.mean(v) for k,v in agg[ts].items()}
        if 'lw' in d:
            if d.get('rh',100)<60 and d.get('rain',0)==0: dry.append(d['lw'])
            if d.get('rain',0)>0.1 or d.get('rh',0)>=92: wetd.append(d['lw'])
        s.append(dict(ts=ts,t=d.get('t'),rh=d.get('rh'),rain=d.get('rain'),wind=d.get('wind'),lw=(d['lw']/100 if 'lw' in d else None)))
    def pct(v,p): return round(sorted(v)[int(p*len(v))],2) if v else None
    calib[f'pilot{pilot}']=dict(dry_n=len(dry),dry_median=pct(dry,.5),dry_p90=pct(dry,.9),dry_p99=pct(dry,.99),wet_n=len(wetd),wet_median=pct(wetd,.5),wet_p10=pct(wetd,.1))
    add('agridatavalue',f'pilot{pilot}',s,True)
print('agri traj',len(traj),'calib',calib,flush=True)
districts={'munshiganj':(23.56,90.53),'bogura':(24.85,89.37),'rangpur':(25.74,89.25),'dinajpur':(25.63,88.63)}
for name,(lat,lon) in districts.items():
    url=(f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}'
         '&start_date=2018-01-01&end_date=2025-12-31&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,wind_speed_10m&timezone=UTC')
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
    j=json.load(urllib.request.urlopen(req,timeout=120)); h=j['hourly']; s=[]
    for i,ts in enumerate(h['time']):
        t,rh,td,rain=h['temperature_2m'][i],h['relative_humidity_2m'][i],h['dew_point_2m'][i],h['precipitation'][i]
        lw=1.0 if (rh is not None and rh>=90) or (t is not None and td is not None and t-td<=2) or (rain or 0)>0.1 else 0.0
        s.append(dict(ts=datetime.fromisoformat(ts),t=t,rh=rh,rain=rain,wind=h['wind_speed_10m'][i],lw=lw))
    add('openmeteo_era5land',name,s,False)
print('total traj',len(traj),flush=True)
print(collections.Counter((t['source'],t['stratum']) for t in traj),flush=True)
keep=set(); groups=collections.defaultdict(list)
for t in traj: groups[(t['source'],t['stratum'],t['split'])].append(t)
for g,items in groups.items():
    random.shuffle(items)
    for t in items[:1500]: keep.add(t['trajectory_id'])
traj=[t for t in traj if t['trajectory_id'] in keep]
hourly=[r for r in hourly if r[0] in keep]
print('capped',len(traj),collections.Counter((t['source'],t['stratum'],t['split']) for t in traj),flush=True)
with open(OUT+'/trajectories.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(traj[0].keys())); w.writeheader(); w.writerows(traj)
with gzip.open(OUT+'/trajectory_hourly.csv.gz','wt',newline='') as fh:
    w=csv.writer(fh); w.writerow(['trajectory_id','hour_index','timestamp_utc','temp_c','rh_pct','rain_mm','wind','lw_frac']); w.writerows(hourly)
json.dump(calib,open(OUT+'/threshold_calibration.json','w'),indent=1)
print('DONE',flush=True)

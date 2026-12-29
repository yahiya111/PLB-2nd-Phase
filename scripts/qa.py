import csv, zipfile, collections, gzip, os, json
WS='/path/to/Workspace'; OUT=WS+'/plb_pipeline/output'
print('== combined zip ==')
z=zipfile.ZipFile(WS+'/Potato_PLB_Combined_Dataset_v1.zip')
print('files',len(z.namelist()),'bad',z.testzip())
print('xml',[n for n in z.namelist() if n.endswith('.xml')])
print('== trajectories ==')
traj=list(csv.DictReader(open(OUT+'/trajectories.csv')))
print('rows',len(traj),'unique ids',len(set(t['trajectory_id'] for t in traj)))
print(collections.Counter(t['source'] for t in traj))
print(collections.Counter(t['stratum'] for t in traj))
print(collections.Counter(t['split'] for t in traj))
bad=[t for t in traj if t['stratum'] not in ('low','moderate','high')]
print('bad stratum',len(bad))
print('== pairing ==')
pair=list(csv.DictReader(open(OUT+'/pairing_lambda_sweep.csv')))
print('rows',len(pair),'images',len(set(p['image_filename'] for p in pair)))
print(collections.Counter(p['lambda_'] for p in pair))
tmap={t['trajectory_id']:t for t in traj}
missing=sum(1 for p in pair if p['trajectory_id'] not in tmap)
split_mismatch=sum(1 for p in pair if p['trajectory_id'] in tmap and tmap[p['trajectory_id']]['split']!=p['split'])
stratum_mismatch=sum(1 for p in pair if p['trajectory_id'] in tmap and tmap[p['trajectory_id']]['stratum']!=p['risk_stratum'])
print('missing traj',missing,'split mismatch',split_mismatch,'stratum mismatch',stratum_mismatch)
print('== hourly ==')
n=0; ids=set()
with gzip.open(OUT+'/trajectory_hourly.csv.gz','rt') as fh:
    for r in csv.DictReader(fh): n+=1; ids.add(r['trajectory_id'])
print('hourly rows',n,'traj ids',len(ids),'expected',len(traj)*144)
print('== agroclim source ==')
import glob
print('hourly files',len(glob.glob(WS+'/Agroclim/*_hourly_*.csv')),'daily',len(glob.glob(WS+'/Agroclim/*_daily_*.csv')))
print('QA DONE')

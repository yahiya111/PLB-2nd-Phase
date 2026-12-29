import zipfile, csv, io, os, random, collections, json
WS='/path/to/Workspace'; OUT=WS+'/plb_pipeline/output'
random.seed(20261229)
# combined package: final dataset + leaf annotation XMLs + README, originals untouched
src=WS+'/Potato_Severity_Dataset_DEDUPED_FINAL.zip'
dst=WS+'/Potato_PLB_Combined_Dataset_v1.zip'
readme='''Potato PLB Combined Dataset v1 (built 2026-12-29)\nImages + leaf masks + lesion masks + severity/QC CSVs from Potato_Severity_Dataset_DEDUPED_FINAL.zip\nLeaf annotation XMLs (CVAT) included under leaf_annotation_xml/ (train_400_first, train_restAll, val_set, test_set).\nOriginal files unchanged. Splits: train 895, valid 107, test 106. Healthy 545, Late Blight 563.\n'''
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist(): zout.writestr(item.filename, zin.read(item.filename))
    for name in ['train_400_first.zip','train_restAll.zip','val_set.zip','test_set.zip']:
        with zipfile.ZipFile(WS+'/'+name) as z:
            zout.writestr(f'leaf_annotation_xml/{name[:-4]}_annotations.xml', z.read('annotations.xml'))
    zout.writestr('README_combined.txt', readme)
print('package',dst,os.path.getsize(dst))
# pairing
with zipfile.ZipFile(src) as z:
    rows=list(csv.DictReader(io.StringIO(z.read('Potato_Severity_Dataset_FINAL/severity_dataset/potato_severity_FINAL.csv').decode())))
traj=list(csv.DictReader(open(OUT+'/trajectories.csv')))
by=collections.defaultdict(list)
for t in traj: by[(t['split'],t['stratum'])].append(t)
pi={s:collections.Counter(t['stratum'] for t in traj if t['split']==s) for s in ['train','valid','test']}
for s in pi:
    tot=sum(pi[s].values()); pi[s]={k:pi[s][k]/tot for k in ['low','moderate','high']}
M={'healthy':[.60,.30,.10],'mild':[.45,.35,.20],'moderate':[.30,.40,.30],'severe':[.20,.35,.45]}
def tier(r):
    sev=float(r['severity_percent'])
    return 'healthy' if sev==0 else ('mild' if sev<=7.4 else ('moderate' if sev<=20 else 'severe'))
out=[]
for lam in [0.0,0.3,0.6,1.0]:
    for r in rows:
        tr=tier(r); probs=[(1-lam)*pi[r['split']][k]+lam*M[tr][i] for i,k in enumerate(['low','moderate','high'])]
        for rep in range(4):
            stratum=random.choices(['low','moderate','high'],weights=probs)[0]
            t=random.choice(by[(r['split'],stratum)])
            out.append(dict(image_filename=r['filename'],split=r['split'],class_name=r['class_name'],
                severity_percent=r['severity_percent'],severity_tier=tr,lambda_=lam,replicate=rep,
                trajectory_id=t['trajectory_id'],trajectory_source=t['source'],trajectory_site=t['site_id'],
                risk_stratum=stratum,pairing_method='synthetic_probabilistic',seed=20261229))
with open(OUT+'/pairing_lambda_sweep.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print('pairing rows',len(out),collections.Counter((o['lambda_'],o['risk_stratum']) for o in out))
json.dump({'pi_by_split':pi,'matrix_M_ord':M},open(OUT+'/pairing_probabilities.json','w'),indent=1)

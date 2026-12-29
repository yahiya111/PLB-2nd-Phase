import zipfile, io, csv, os, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ZIP='/path/to/Workspace/Potato_Severity_Dataset_DEDUPED_FINAL.zip'
OUT='/path/to/Workspace/plb_pipeline/output/mask_review/'
z=zipfile.ZipFile(ZIP); names=z.namelist()
def find(split,kind):
    return sorted(n for n in names if f'/segmentation/{split}/{kind}/' in n)
def load(n): return Image.open(io.BytesIO(z.read(n)))
def stem(n,suffix=''):
    b=os.path.basename(n)
    for s in ('_leaf.png','_lesion.png','.jpg','.JPG','.png'):
        if b.endswith(s): b=b[:-len(s)]
    return b
rows=[]; overlays={}
for split in ('valid','test'):
    imgs={stem(n):n for n in find(split,'images')}
    leafs={stem(n):n for n in find(split,'leaf_masks')}
    lesions={stem(n):n for n in find(split,'lesion_masks')}
    print(split,len(imgs),len(leafs),len(lesions))
    assert set(imgs)==set(leafs)==set(lesions)
    for key in sorted(imgs):
        img=load(imgs[key]).convert('RGB')
        leaf=np.array(load(leafs[key]).convert('L'))>0
        lesion=np.array(load(lesions[key]).convert('L'))>0
        assert leaf.shape==lesion.shape==(img.height,img.width),key
        inter=lesion&leaf; spill=lesion&~leaf
        sev=100*inter.sum()/max(leaf.sum(),1)
        cls=0 if sev==0 else 1 if sev<10 else 2 if sev<20 else 3 if sev<30 else 4
        dist=min(abs(sev-t) for t in (10,20,30,60)) if sev>0 else 99
        near=bool(sev>0 and dist<=3)
        spill_frac=100*spill.sum()/max(lesion.sum(),1) if lesion.sum() else 0
        label='Late_Blight' if 'Late_Blight' in key else 'Healthy'
        flags=[]
        if near: flags.append('near_boundary')
        if spill.sum()>0: flags.append('spillover')
        if spill_frac>=10: flags.append('spillover>=10%_of_lesion')
        if 0<inter.sum()<50: flags.append('tiny_lesion<50px')
        if leaf.mean()<0.2: flags.append('small_leaf<20%')
        if not flags: continue
        priority=(0 if near and spill.sum()>0 else 1 if near else 2, dist, -spill_frac)
        rows.append(dict(split=split,stem=key,label=label,severity_pct=round(float(sev),3),
            severity_class=f'C{cls}' if cls<4 else 'C4+',dist_to_boundary_pct=round(float(dist),3),
            near_boundary=near,spillover_px=int(spill.sum()),spillover_pct_of_lesion=round(float(spill_frac),2),
            leaf_px=int(leaf.sum()),lesion_in_leaf_px=int(inter.sum()),flags=';'.join(flags),
            review_decision='',review_note='',_priority=priority))
        arr=np.array(img).astype(float)
        arr[inter]=arr[inter]*0.45+np.array([255,0,0])*0.55
        arr[spill]=np.array([255,220,0])
        edge=leaf.copy(); edge[1:-1,1:-1]=leaf[1:-1,1:-1]&~(leaf[:-2,1:-1]&leaf[2:,1:-1]&leaf[1:-1,:-2]&leaf[1:-1,2:])
        arr[edge]=np.array([0,255,0])
        overlays[(split,key)]=Image.fromarray(arr.astype('uint8'))
rows.sort(key=lambda r:(r['split'],r['_priority']))
for i,r in enumerate([r for r in rows if r['split']=='valid'],1): r['review_id']=f'V{i:02d}'
for i,r in enumerate([r for r in rows if r['split']=='test'],1): r['review_id']=f'T{i:02d}'
fields=['review_id','split','stem','label','severity_pct','severity_class','dist_to_boundary_pct','near_boundary','spillover_px','spillover_pct_of_lesion','leaf_px','lesion_in_leaf_px','flags','review_decision','review_note']
with open(OUT+'mask_review_list.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for r in rows: w.writerow({k:r[k] for k in fields})
print(collections.Counter((r['split'],r['flags']) for r in rows))
print('total review',len(rows))
for r in rows: print(r['review_id'],r['severity_class'],r['severity_pct'],r['flags'],r['stem'])

# Contact sheets: overlay, red=lesion in leaf, yellow=spillover, green=leaf edge
try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
except Exception: font=ImageFont.load_default()
for split in ('valid','test'):
    sel=[r for r in rows if r['split']==split]
    per_sheet=18; cols=3; cell_w,cell_h=520,470
    for si in range(0,len(sel),per_sheet):
        chunk=sel[si:si+per_sheet]; nrows=(len(chunk)+cols-1)//cols
        sheet=Image.new('RGB',(cols*cell_w,nrows*cell_h),'white'); d=ImageDraw.Draw(sheet)
        for j,r in enumerate(chunk):
            x,y=(j%cols)*cell_w,(j//cols)*cell_h
            im=overlays[(split,r['stem'])].copy(); im.thumbnail((cell_w-16,cell_h-86))
            sheet.paste(im,(x+8,y+8))
            d.text((x+10,y+cell_h-72),f"{r['review_id']} {r['severity_class']} sev={r['severity_pct']:.2f}%",fill='black',font=font)
            d.text((x+10,y+cell_h-42),r['flags']+f" spill={r['spillover_px']}px",fill=(180,0,0),font=font)
        path=OUT+f"mask_review_{split}_{si//per_sheet+1}.png"; sheet.save(path); print(path,sheet.size)

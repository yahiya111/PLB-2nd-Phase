#!/usr/bin/env python3
import csv, io, json, os, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(BASE, '..', 'leaf-mask-source-2026-12-29'))

def stem(name, suffixes):
    b = os.path.basename(name)
    for s in suffixes:
        if b.endswith(s):
            return b[:-len(s)]
    return os.path.splitext(b)[0]

def load_mask(z, name):
    im = Image.open(io.BytesIO(z.read(name)))
    arr = np.array(im)
    return im.size, arr

def annotations(zip_name):
    """return stem -> list of (source, polygon points, w,h)"""
    with zipfile.ZipFile(os.path.join(SRC, zip_name)) as z:
        # find annotations.xml anywhere
        xml_name = [n for n in z.namelist() if n.endswith('annotations.xml')][0]
        root = ET.fromstring(z.read(xml_name))
    out = {}
    for im in root.findall('.//image'):
        polys = []
        for p in im.findall('polygon'):
            pts = [(float(x), float(y)) for x, y in
                   (pair.split(',') for pair in p.get('points').split(';'))]
            polys.append((p.get('source'), pts))
        out[os.path.splitext(im.get('name'))[0]] = (int(im.get('width')), int(im.get('height')), polys)
    return out

def rasterize(w, h, polys):
    im = Image.new('L', (w, h), 0)
    dr = ImageDraw.Draw(im)
    for _, pts in polys:
        dr.polygon(pts, fill=255)
    return np.array(im) > 0

def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0

def sev_class(s):
    return 0 if s == 0 else 1 if s < 10 else 2 if s < 20 else 3 if s < 30 else 4

def holes_components(mask):
    lab, n = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    bg, nb = ndimage.label(~mask)
    border = set(np.unique(np.concatenate([bg[0,:], bg[-1,:], bg[:,0], bg[:,-1]]))) - {0}
    hole_ids = [i for i in range(1, nb+1) if i not in border]
    hole_px = int(sum((bg == i).sum() for i in hole_ids)) if hole_ids else 0
    return n, (int(sizes.max()) if len(sizes) else 0), len(hole_ids), hole_px

# CVAT references
ann_val = annotations('val_set.zip')
ann_test = annotations('test_set.zip')
ann_t400 = annotations('train_400_first.zip')
ann_trest = annotations('train_restAll.zip')

def cvat_ref(split, stem_):
    if split == 'valid':
        w, h, polys = ann_val[stem_]; return rasterize(w, h, polys), 'cvat_manual'
    if split == 'test':
        w, h, polys = ann_test[stem_]; return rasterize(w, h, polys), 'cvat_manual'
    # train proposed rule: manual wins; if both manual use t400 (flag), if none use t400 all
    w, h, p400 = ann_t400[stem_]
    _, _, prest = ann_trest.get(stem_, (w, h, []))
    m400 = [p for p in p400 if p[0] == 'manual']
    mrest = [p for p in prest if p[0] == 'manual']
    if m400 and mrest:
        return rasterize(w, h, m400), 'both_manual_t400'
    if m400:
        return rasterize(w, h, m400), 'manual_t400'
    if mrest:
        return rasterize(w, h, mrest), 'manual_trest'
    return rasterize(w, h, p400), 'no_manual_t400_fallback'

# refinement report
with zipfile.ZipFile(os.path.join(BASE, 'potato_leaf_refinement.zip')) as z:
    report = list(csv.DictReader(io.TextIOWrapper(z.open('potato_leaf_refinement/qc/refinement_report.csv'), encoding='utf-8')))
    manual = list(csv.DictReader(io.TextIOWrapper(z.open('potato_leaf_refinement/qc/manual_review_list.csv'), encoding='utf-8')))
report_by_stem = {os.path.splitext(r['filename'])[0]: r for r in report}
print('report categories', Counter(r['category'] for r in report))
print('report status', Counter(r['refinement_status'] for r in report))
print('manual rows', len(manual))

rows = []
with zipfile.ZipFile(os.path.join(BASE, 'potato_leaf_refinement.zip')) as rz, \
     zipfile.ZipFile(os.path.join(SRC, 'Potato_Severity_Dataset_DEDUPED_FINAL.zip')) as dz:
    rnames, dnames = rz.namelist(), dz.namelist()
    def rmap(folder):
        return {stem(n, ('_leaf.png',)): n for n in rnames if f'/masks/{folder}/' in n}
    refined = {s: rmap(s) for s in ('train', 'valid', 'test')}
    original400 = rmap('original'); model400 = rmap('model_prediction')
    def dmap(split, kind, suffixes):
        return {stem(n, suffixes): n for n in dnames if f'/segmentation/{split}/{kind}/' in n}
    for split in ('train', 'valid', 'test'):
        imgs = dmap(split, 'images', ('.jpg', '.JPG', '.png'))
        oldleaf = dmap(split, 'leaf_masks', ('_leaf.png',))
        lesionm = dmap(split, 'lesion_masks', ('_lesion.png', '.png'))
        print(split, 'images', len(imgs), 'refined', len(refined[split]),
              'missing_refined', len(set(imgs)-set(refined[split])),
              'extra_refined', len(set(refined[split])-set(imgs)))
        for st in sorted(imgs):
            if st not in refined[split]:
                continue
            img = Image.open(io.BytesIO(dz.read(imgs[st]))).convert('RGB')
            rsize, rarr = load_mask(rz, refined[split][st])
            _, oarr = load_mask(dz, oldleaf[st])
            _, larr = load_mask(dz, lesionm[st])
            ref = rarr > 0; old = oarr > 0; les = larr > 0
            cvat, cvat_src = cvat_ref(split, st)
            ncomp, largest, nholes, holepx = holes_components(ref)
            sev_old = 100*(les & old).sum()/max(old.sum(),1)
            sev_ref = 100*(les & ref).sum()/max(ref.sum(),1)
            sev_cvat = 100*(les & cvat).sum()/max(cvat.sum(),1)
            row = dict(split=split, stem=st, img_w=img.size[0], img_h=img.size[1],
                       mask_w=rsize[0], mask_h=rsize[1],
                       mask_values=';'.join(map(str, np.unique(rarr).tolist())),
                       leaf_area=int(ref.sum()), area_frac=float(ref.mean()),
                       n_components=ncomp, largest_component=largest,
                       n_holes=nholes, hole_px=holepx,
                       iou_ref_old=iou(ref, old), iou_ref_cvat=iou(ref, cvat),
                       cvat_src=cvat_src,
                       identical_old=bool(np.array_equal(ref, old)),
                       identical_cvat=bool(np.array_equal(ref, cvat)),
                       spill_px=int((les & ~ref).sum()),
                       sev_old=float(sev_old), sev_ref=float(sev_ref), sev_cvat=float(sev_cvat),
                       class_old=sev_class(sev_old), class_ref=sev_class(sev_ref),
                       class_cvat=sev_class(sev_cvat))
            if st in report_by_stem:
                r = report_by_stem[st]
                row.update(category=r['category'], status=r['refinement_status'],
                           image_id=int(r['image_id']),
                           iou_orig_model=float(r['iou_original_vs_model']),
                           hd95=float(r['hd95_px']), stability=float(r['stability']))
                _, orig_arr = load_mask(rz, original400[st])
                _, mod_arr = load_mask(rz, model400[st])
                row['identical_original400'] = bool(np.array_equal(ref, orig_arr > 0))
                row['identical_model400'] = bool(np.array_equal(ref, mod_arr > 0))
                row['iou_ref_original400'] = iou(ref, orig_arr > 0)
                row['iou_ref_model400'] = iou(ref, mod_arr > 0)
            rows.append(row)

with open(os.path.join(BASE, 'local_qa.csv'), 'w', newline='') as f:
    fields = sorted({k for r in rows for k in r})
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

for split in ('train', 'valid', 'test'):
    rs = [r for r in rows if r['split'] == split]
    print(f"\n== {split} n={len(rs)} ==")
    print('size mismatch', sum((r['img_w'],r['img_h'])!=(r['mask_w'],r['mask_h']) for r in rs))
    print('mask value sets', Counter(r['mask_values'] for r in rs))
    print('empty', sum(r['leaf_area']==0 for r in rs),
          'area_frac min/med/max', round(min(r['area_frac'] for r in rs),4),
          round(float(np.median([r['area_frac'] for r in rs])),4),
          round(max(r['area_frac'] for r in rs),4))
    print('components>1', sum(r['n_components']>1 for r in rs),
          'max comp', max(r['n_components'] for r in rs),
          'holes>0', sum(r['n_holes']>0 for r in rs),
          'max hole_px', max(r['hole_px'] for r in rs))
    print('identical old', sum(r['identical_old'] for r in rs),
          'identical cvat', sum(r['identical_cvat'] for r in rs))
    print('iou ref-old mean/min', round(float(np.mean([r['iou_ref_old'] for r in rs])),4),
          round(min(r['iou_ref_old'] for r in rs),4),
          'iou ref-cvat mean/min', round(float(np.mean([r['iou_ref_cvat'] for r in rs])),4),
          round(min(r['iou_ref_cvat'] for r in rs),4))
    print('cvat_src', Counter(r['cvat_src'] for r in rs))
    print('spill>0', sum(r['spill_px']>0 for r in rs), 'max spill', max(r['spill_px'] for r in rs))
    print('class counts ref', Counter(r['class_ref'] for r in rs),
          'old', Counter(r['class_old'] for r in rs), 'cvat', Counter(r['class_cvat'] for r in rs))
    print('class changes ref vs old', sum(r['class_ref']!=r['class_old'] for r in rs),
          'ref vs cvat', sum(r['class_ref']!=r['class_cvat'] for r in rs))
    print('sev |ref-old| max', round(max(abs(r['sev_ref']-r['sev_old']) for r in rs),3),
          '|ref-cvat| max', round(max(abs(r['sev_ref']-r['sev_cvat']) for r in rs),3))

tr400 = [r for r in rows if 'category' in r]
for cat in ('high_confidence_candidate', 'uncertain_review'):
    rs = [r for r in tr400 if r['category'] == cat]
    print(f"\n{cat} n={len(rs)} identical_model={sum(r['identical_model400'] for r in rs)} "
          f"identical_original={sum(r['identical_original400'] for r in rs)} "
          f"iou_ref_cvat mean={np.mean([r['iou_ref_cvat'] for r in rs]):.4f} min={min(r['iou_ref_cvat'] for r in rs):.4f} "
          f"holes={sum(r['n_holes']>0 for r in rs)} comp>1={sum(r['n_components']>1 for r in rs)} "
          f"classchg_vs_old={sum(r['class_ref']!=r['class_old'] for r in rs)} "
          f"classchg_vs_cvat={sum(r['class_ref']!=r['class_cvat'] for r in rs)}")
print('\ntrain non-400 identical cvat/old:',
      sum(r['identical_cvat'] for r in rows if r['split']=='train' and 'category' not in r),
      sum(r['identical_old'] for r in rows if r['split']=='train' and 'category' not in r),
      'of', sum(1 for r in rows if r['split']=='train' and 'category' not in r))
print('worst iou_ref_cvat:')
for r in sorted(rows, key=lambda x: x['iou_ref_cvat'])[:15]:
    print(r['split'], r.get('category','-'), round(r['iou_ref_cvat'],4), round(r['iou_ref_old'],4),
          'sev old/ref/cvat', round(r['sev_old'],2), round(r['sev_ref'],2), round(r['sev_cvat'],2), r['stem'][:70])
print('largest holes:')
for r in sorted(rows, key=lambda x: -x['hole_px'])[:10]:
    print(r['split'], r['hole_px'], r['n_holes'], r['stem'][:70])
print('multi-component:')
for r in sorted([x for x in rows if x['n_components']>1], key=lambda x:-x['n_components'])[:10]:
    print(r['split'], r['n_components'], r['leaf_area']-r['largest_component'], r['stem'][:70])

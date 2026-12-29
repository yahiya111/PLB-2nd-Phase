#!/usr/bin/env python3
import json, os
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(BASE, '..', '..', 'files', 'claude_mask_check_colab.ipynb'))

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
def code(s): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(True)}

cells = []

cells.append(md("""# Claude mask check — Colab review

Drive-এর **claude mask / potato_leaf_refinement.zip**-এর leaf mask যাচাই।
Original image + lesion mask নেওয়া হয়েছে `Potato_Severity_Dataset_DEDUPED_FINAL.zip` থেকে,
আর CVAT reference নেওয়া হয়েছে `train_400_first.zip`, `train_restAll.zip`, `val_set.zip`, `test_set.zip` থেকে।

**Overlay legend**
- সবুজ ধার = Claude refined leaf mask
- cyan ধার = CVAT reference leaf mask (manual polygon; train-এ manual-wins rule)
- নীল আভা = refined আর CVAT-এর মধ্যে পার্থক্য (XOR)
- লাল = lesion (refined leaf-এর ভেতরে), হলুদ = lesion spillover (leaf-এর বাইরে)

দেখার বিষয়: সবুজ ধারটা আসল পাতার ধারের সঙ্গে মিলছে কিনা — shadow/background ঢুকেছে কিনা,
পাতার অংশ বাদ পড়েছে কিনা। সমস্যা দেখলে শুধু review ID-টা বলো (যেমন U03, H12)।
"""))

cells.append(code("""from google.colab import drive
drive.mount('/content/drive')
import zipfile, io, os, glob, csv, json, collections
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

def find_file(name):
    hits = glob.glob(f'/content/drive/MyDrive/**/{name}', recursive=True)
    assert hits, f'not found in Drive: {name}'
    return sorted(hits, key=len)[0]

REFINED_ZIP = find_file('potato_leaf_refinement.zip')
DATASET_ZIP = find_file('Potato_Severity_Dataset_DEDUPED_FINAL.zip')
CVAT_ZIPS = {k: find_file(v) for k, v in {
    't400': 'train_400_first.zip', 'trest': 'train_restAll.zip',
    'val': 'val_set.zip', 'test': 'test_set.zip'}.items()}
OUT_DIR = os.path.join(os.path.dirname(DATASET_ZIP), 'claude_mask_check_outputs_2026-12-29')
os.makedirs(OUT_DIR, exist_ok=True)
print('refined :', REFINED_ZIP)
print('dataset :', DATASET_ZIP)
print('cvat    :', CVAT_ZIPS)
print('outputs :', OUT_DIR)
"""))

cells.append(md("## ১. QA হিসাব — pairing, size, holes, IoU, severity/class বদল\n"))

cells.append(code("""def stem_of(name, suffixes):
    b = os.path.basename(name)
    for s in suffixes:
        if b.endswith(s):
            return b[:-len(s)]
    return os.path.splitext(b)[0]

def annotations(path):
    with zipfile.ZipFile(path) as z:
        xml_name = [n for n in z.namelist() if n.endswith('annotations.xml')][0]
        root = ET.fromstring(z.read(xml_name))
    out = {}
    for im in root.findall('.//image'):
        polys = [(p.get('source'),
                  [(float(x), float(y)) for x, y in
                   (q.split(',') for q in p.get('points').split(';'))])
                 for p in im.findall('polygon')]
        out[os.path.splitext(im.get('name'))[0]] = (int(im.get('width')), int(im.get('height')), polys)
    return out

def rasterize(w, h, polys):
    im = Image.new('L', (w, h), 0); dr = ImageDraw.Draw(im)
    for _, pts in polys:
        dr.polygon(pts, fill=255)
    return np.array(im) > 0

def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0

def sev_class(s):
    return 0 if s == 0 else 1 if s < 10 else 2 if s < 20 else 3 if s < 30 else 4

def class_label(c):
    return 'C4+' if c == 4 else f'C{c}'

def holes_components(mask):
    lab, n = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    bg, nb = ndimage.label(~mask)
    border = set(np.unique(np.concatenate([bg[0,:], bg[-1,:], bg[:,0], bg[:,-1]]))) - {0}
    hole_ids = [i for i in range(1, nb+1) if i not in border]
    hole_px = int(sum((bg == i).sum() for i in hole_ids)) if hole_ids else 0
    return n, (int(sizes.max()) if len(sizes) else 0), len(hole_ids), hole_px

ANN = {k: annotations(v) for k, v in CVAT_ZIPS.items()}

def cvat_ref(split, st):
    if split in ('valid', 'test'):
        w, h, polys = ANN['val' if split == 'valid' else 'test'][st]
        return rasterize(w, h, polys), 'cvat_manual'
    w, h, p400 = ANN['t400'][st]
    _, _, prest = ANN['trest'].get(st, (w, h, []))
    m400 = [p for p in p400 if p[0] == 'manual']
    mrest = [p for p in prest if p[0] == 'manual']
    if m400 and mrest: return rasterize(w, h, m400), 'both_manual_t400'
    if m400: return rasterize(w, h, m400), 'manual_t400'
    if mrest: return rasterize(w, h, mrest), 'manual_trest'
    return rasterize(w, h, p400), 'no_manual_fallback'

with zipfile.ZipFile(REFINED_ZIP) as z:
    report = list(csv.DictReader(io.TextIOWrapper(
        z.open('potato_leaf_refinement/qc/refinement_report.csv'), encoding='utf-8')))
    readme = z.read('potato_leaf_refinement/README.md').decode('utf-8', 'replace')
    metrics = json.loads(z.read('potato_leaf_refinement/qc/metrics.json'))
report_by_stem = {os.path.splitext(r['filename'])[0]: r for r in report}
print('README:\\n', readme)
print('report categories:', collections.Counter(r['category'] for r in report))
print('report status    :', collections.Counter(r['refinement_status'] for r in report))
"""))

cells.append(code("""rows = []; overlays = {}
with zipfile.ZipFile(REFINED_ZIP) as rz, zipfile.ZipFile(DATASET_ZIP) as dz:
    rnames, dnames = rz.namelist(), dz.namelist()
    def rmap(folder):
        return {stem_of(n, ('_leaf.png',)): n for n in rnames if f'/masks/{folder}/' in n}
    refined = {s: rmap(s) for s in ('train', 'valid', 'test')}
    original400, model400 = rmap('original'), rmap('model_prediction')
    def dmap(split, kind, suffixes):
        return {stem_of(n, suffixes): n for n in dnames if f'/segmentation/{split}/{kind}/' in n}
    def load_mask(z, name):
        im = Image.open(io.BytesIO(z.read(name)))
        return im.size, np.array(im)
    for split in ('train', 'valid', 'test'):
        imgs = dmap(split, 'images', ('.jpg', '.JPG', '.png'))
        oldleaf = dmap(split, 'leaf_masks', ('_leaf.png',))
        lesionm = dmap(split, 'lesion_masks', ('_lesion.png', '.png'))
        print(split, 'images', len(imgs), 'refined masks', len(refined[split]),
              'missing', len(set(imgs) - set(refined[split])),
              'extra', len(set(refined[split]) - set(imgs)))
        assert set(imgs) == set(refined[split]) == set(oldleaf) == set(lesionm), split
        for st in sorted(imgs):
            img = Image.open(io.BytesIO(dz.read(imgs[st]))).convert('RGB')
            rsize, rarr = load_mask(rz, refined[split][st])
            _, oarr = load_mask(dz, oldleaf[st])
            _, larr = load_mask(dz, lesionm[st])
            ref, old, les = rarr > 0, oarr > 0, larr > 0
            cvat, cvat_src = cvat_ref(split, st)
            ncomp, largest, nholes, holepx = holes_components(ref)
            sev_old = 100 * (les & old).sum() / max(old.sum(), 1)
            sev_ref = 100 * (les & ref).sum() / max(ref.sum(), 1)
            sev_cvat = 100 * (les & cvat).sum() / max(cvat.sum(), 1)
            row = dict(split=split, stem=st, size_ok=(img.size == rsize),
                       mask_values=';'.join(map(str, np.unique(rarr).tolist())),
                       leaf_area=int(ref.sum()), area_frac=round(float(ref.mean()), 4),
                       n_components=ncomp, extra_component_px=int(ref.sum() - largest),
                       n_holes=nholes, hole_px=holepx,
                       iou_ref_old=round(iou(ref, old), 4), iou_ref_cvat=round(iou(ref, cvat), 4),
                       cvat_src=cvat_src, spill_px=int((les & ~ref).sum()),
                       sev_old=round(float(sev_old), 3), sev_ref=round(float(sev_ref), 3),
                       sev_cvat=round(float(sev_cvat), 3),
                       class_old=class_label(sev_class(sev_old)),
                       class_ref=class_label(sev_class(sev_ref)),
                       class_cvat=class_label(sev_class(sev_cvat)))
            if st in report_by_stem:
                r = report_by_stem[st]
                _, orig_arr = load_mask(rz, original400[st])
                _, mod_arr = load_mask(rz, model400[st])
                row.update(category=r['category'], status=r['refinement_status'],
                           image_id=int(r['image_id']),
                           iou_original_vs_model=float(r['iou_original_vs_model']),
                           hd95_px=float(r['hd95_px']), stability=float(r['stability']),
                           review_reasons=r['review_reasons'],
                           identical_original=bool(np.array_equal(ref, orig_arr > 0)),
                           identical_model=bool(np.array_equal(ref, mod_arr > 0)))
            rows.append(row)
            # overlay for visual review
            arr = np.array(img).astype(float)
            xor = ref ^ cvat
            arr[xor] = arr[xor] * 0.45 + np.array([40, 90, 255]) * 0.55
            inside, spill = les & ref, les & ~ref
            arr[inside] = arr[inside] * 0.45 + np.array([255, 0, 0]) * 0.55
            arr[spill] = np.array([255, 220, 0])
            def edge(m):
                e = m.copy()
                e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2,1:-1] & m[2:,1:-1] & m[1:-1,:-2] & m[1:-1,2:])
                return e
            arr[edge(cvat)] = np.array([0, 220, 255])   # cyan: CVAT reference
            arr[edge(ref)] = np.array([0, 255, 0])      # green: Claude refined
            overlays[(split, st)] = Image.fromarray(arr.astype('uint8'))

csv_path = os.path.join(OUT_DIR, 'claude_mask_qa.csv')
fields = sorted({k for r in rows for k in r})
with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print('saved', csv_path, 'rows', len(rows))
"""))

cells.append(code("""# Summary per split / category
for split in ('train', 'valid', 'test'):
    rs = [r for r in rows if r['split'] == split]
    print(f"\\n== {split} n={len(rs)} == size mismatch {sum(not r['size_ok'] for r in rs)}, "
          f"mask values {collections.Counter(r['mask_values'] for r in rs)}, empty {sum(r['leaf_area']==0 for r in rs)}")
    print(f"area_frac min/med/max {min(r['area_frac'] for r in rs):.3f}/"
          f"{float(np.median([r['area_frac'] for r in rs])):.3f}/{max(r['area_frac'] for r in rs):.3f}; "
          f"components>1: {sum(r['n_components']>1 for r in rs)}; holes>0: {sum(r['n_holes']>0 for r in rs)} "
          f"(max {max(r['hole_px'] for r in rs)} px)")
    print(f"IoU refined-vs-old mean {np.mean([r['iou_ref_old'] for r in rs]):.4f} min {min(r['iou_ref_old'] for r in rs):.4f}; "
          f"refined-vs-CVAT mean {np.mean([r['iou_ref_cvat'] for r in rs]):.4f} min {min(r['iou_ref_cvat'] for r in rs):.4f}")
    print('class counts refined', dict(sorted(collections.Counter(r['class_ref'] for r in rs).items())),
          '| CVAT', dict(sorted(collections.Counter(r['class_cvat'] for r in rs).items())),
          '| old', dict(sorted(collections.Counter(r['class_old'] for r in rs).items())))
    print(f"class changes refined-vs-CVAT {sum(r['class_ref']!=r['class_cvat'] for r in rs)}, "
          f"refined-vs-old {sum(r['class_ref']!=r['class_old'] for r in rs)}; "
          f"spillover>0: {sum(r['spill_px']>0 for r in rs)} (max {max(r['spill_px'] for r in rs)} px)")
    dis = [r for r in rs if r['sev_cvat'] > 0]
    if dis:
        d = np.array([r['sev_ref'] - r['sev_cvat'] for r in dis])
        print(f"severity refined-CVAT (diseased n={len(dis)}): mean {d.mean():+.3f} pp, median {np.median(d):+.3f} pp")

for cat in ('high_confidence_candidate', 'uncertain_review'):
    rs = [r for r in rows if r.get('category') == cat]
    print(f"\\n{cat} n={len(rs)}: identical to model {sum(r['identical_model'] for r in rs)}, "
          f"identical to original {sum(r['identical_original'] for r in rs)}, "
          f"holes>0 {sum(r['n_holes']>0 for r in rs)}, components>1 {sum(r['n_components']>1 for r in rs)}")

print('\\nClass changes refined vs CVAT:')
for r in rows:
    if r['class_ref'] != r['class_cvat']:
        print(r['split'], r.get('category', '-'), f"sev {r['sev_cvat']:.2f} -> {r['sev_ref']:.2f}",
              r['class_cvat'], '->', r['class_ref'], r['stem'])
print('\\nClaude metrics.json benchmark (IDs 353-399, later export as reference):')
print(json.dumps({k: metrics[k] for k in metrics if k.startswith('benchmark')}, indent=1))
"""))

cells.append(md("""## ২. Visual contact sheet

- **U** = uncertain_review, সবচেয়ে বেশি বদলানো 36টা (original বনাম model IoU সবচেয়ে কম) — এগুলোতেই manual review দরকার
- **H** = high_confidence_candidate, সবচেয়ে বেশি বদলানো 36টা — model mask সরাসরি বসানো হয়েছে, যাচাই হয়নি
- **R** = high_confidence থেকে random 18টা (seed 42) — সাধারণ মান বোঝার জন্য
- **X** = holes / extra component / class-change outlier 18টা
"""))

cells.append(code("""try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 21)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
except Exception:
    font = small = ImageFont.load_default()

uncertain = sorted([r for r in rows if r.get('category') == 'uncertain_review'],
                   key=lambda r: r['iou_original_vs_model'])[:36]
high = sorted([r for r in rows if r.get('category') == 'high_confidence_candidate'],
              key=lambda r: r['iou_original_vs_model'])[:36]
rng = np.random.default_rng(42)
high_all = [r for r in rows if r.get('category') == 'high_confidence_candidate']
random_high = [high_all[i] for i in sorted(rng.choice(len(high_all), 18, replace=False))]
outliers = sorted(rows, key=lambda r: (-(r['class_ref'] != r['class_cvat']),
                                       -(r['hole_px'] + r['extra_component_px'])))[:18]
groups = [('U', uncertain), ('H', high), ('R', random_high), ('X', outliers)]
for prefix, grp in groups:
    for i, r in enumerate(grp, 1):
        r['review_id'] = f'{prefix}{i:02d}'

def sheet(chunk):
    cols, cell_w, cell_h = 3, 520, 480
    nrows = (len(chunk) + cols - 1) // cols
    im_sheet = Image.new('RGB', (cols * cell_w, nrows * cell_h), 'white')
    d = ImageDraw.Draw(im_sheet)
    for j, r in enumerate(chunk):
        x, y = (j % cols) * cell_w, (j // cols) * cell_h
        im = overlays[(r['split'], r['stem'])].copy()
        im.thumbnail((cell_w - 16, cell_h - 96))
        im_sheet.paste(im, (x + 8, y + 8))
        cat = {'high_confidence_candidate': 'high', 'uncertain_review': 'uncertain'}.get(r.get('category'), r['split'])
        d.text((x + 10, y + cell_h - 82),
               f"{r['review_id']} id={r.get('image_id','-')} {cat} IoUref-cvat={r['iou_ref_cvat']:.3f}",
               fill='black', font=font)
        d.text((x + 10, y + cell_h - 52),
               f"sev CVAT {r['sev_cvat']:.2f}% -> refined {r['sev_ref']:.2f}%  {r['class_cvat']}->{r['class_ref']}",
               fill=(180, 0, 0), font=small)
        d.text((x + 10, y + cell_h - 28),
               f"holes={r['hole_px']}px comp={r['n_components']} spill={r['spill_px']}px",
               fill='black', font=small)
    return im_sheet

sheets = {}
for prefix, grp in groups:
    for si in range(0, len(grp), 18):
        name = f'claude_mask_{prefix}_{si//18 + 1}'
        sheets[name] = sheet(grp[si:si+18])
        sheets[name].save(os.path.join(OUT_DIR, name + '.jpg'), quality=87)
review_path = os.path.join(OUT_DIR, 'claude_mask_review_list.csv')
sel = [r for _, grp in groups for r in grp]
with open(review_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['review_id','split','image_id','category','stem',
                                      'iou_original_vs_model','iou_ref_cvat','sev_cvat','sev_ref',
                                      'class_cvat','class_ref','hole_px','n_components','spill_px'])
    w.writeheader()
    for r in sel:
        w.writerow({k: r.get(k, '') for k in w.fieldnames})
print('sheets saved to Drive:', list(sheets))
print('review list:', review_path)
"""))

for name in ['claude_mask_U_1', 'claude_mask_U_2', 'claude_mask_H_1', 'claude_mask_H_2',
             'claude_mask_R_1', 'claude_mask_X_1']:
    cells.append(md(f"### {name}\nসবুজ = refined, cyan = CVAT, নীল = পার্থক্য, লাল = lesion, হলুদ = spillover\n"))
    cells.append(code(f"display(sheets['{name}'])\n"))

cells.append(md("""## সিদ্ধান্ত

- কোনো ID-তে সবুজ ধার ভুল মনে হলে শুধু ID-গুলো Enid-কে বলো।
- মনে রেখো: README অনুযায়ী **কোনো mask-ই মানুষের দ্বারা verified নয়**;
  high_confidence 318টায় model mask সরাসরি বসানো, uncertain 82টায় original/later annotation রাখা হয়েছে।
- Valid/test annotation বদলানো হয়নি (শুধু rasterize করা হয়েছে)।
- Severity নতুন করে হিসাব করতে হবে — পুরোনো severity পুরোনো leaf mask দিয়ে করা।
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(OUT, os.path.getsize(OUT))

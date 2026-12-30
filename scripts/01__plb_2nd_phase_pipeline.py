# -*- coding: utf-8 -*-
"""01__plb_2nd_phase_pipeline.ipynb

Automatically generated from the Google Colab notebook.

Original file is located at
    https://colab.research.google.com/drive/1NUQ_Gbkhf_VVk2MoVySWrPY7YKupY_nx

Google account: yahiya.agent@gmail.com
"""

from google.colab import drive
drive.mount("/content/drive")

import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# ===== ১. কনফিগারেশন =====
BASE = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
MAIN_ZIP = BASE / "Potato_Severity_Dataset_DEDUPED_FINAL.zip"

FIRST_N = 400                      # train_400_first.zip থেকে ঠিক প্রথম কয়টি নেওয়া হবে
LEAF_LABELS = {"leaf"}
BOUNDARY_THRESHOLDS = (10, 20, 30) # লক করা C0–C4+ স্কেলের বাউন্ডারি (±3%)

WORK = Path("/content/work_plb")
EXTRACT_DIR = WORK / "dataset"
LEAF_PNG_DIR = WORK / "xml_leaf_masks"
OUT_CSV = BASE / "clean_outputs" / "image_manifest.csv"
OUT_ZIP = BASE / "clean_outputs" / "xml_leaf_masks"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

if LEAF_PNG_DIR.exists():
    shutil.rmtree(LEAF_PNG_DIR)
LEAF_PNG_DIR.mkdir(parents=True, exist_ok=True)

# ===== ২. DEDUPED_FINAL থেকে images/, lesion_masks/ ও CSV (না থাকলে extract) =====
if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.rglob("*")):
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(MAIN_ZIP) as zf:
        for member in zf.namelist():
            low = member.lower()
            if "leaf_segmentation_v5" in low:
                continue
            if ("/images/" in low or low.startswith("images/") or
                "/lesion_masks/" in low or low.startswith("lesion_masks/") or
                low.endswith("potato_severity_final.csv")):
                zf.extract(member, EXTRACT_DIR)
print("Dataset প্রস্তুত।")

# ===== ৩. Helper ফাংশন =====
def norm_stem(path_or_name, strip_mask_suffix=False):
    s = Path(str(path_or_name)).stem.lower()
    if strip_mask_suffix:
        for suf in ("_lesion_mask", "_lesion", "_mask"):
            if s.endswith(suf):
                s = s[:-len(suf)]
                break
    return s

def find_files(root, folder_name, exts):
    mapping = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts and folder_name in [x.lower() for x in p.parts]:
            mapping[norm_stem(p, strip_mask_suffix=(folder_name == "lesion_masks"))] = p
    return mapping

def decode_cvat_rle(rle_str, w, h):
    counts = [int(x) for x in rle_str.split(",") if x.strip()]
    arr = np.zeros(w * h, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val == 1:
            arr[pos:pos + c] = 1
        pos += c
        val ^= 1
    return arr.reshape((h, w))

def rasterize_leaf(img_el, leaf_labels=None):
    h, w = int(img_el.attrib["height"]), int(img_el.attrib["width"])
    mask = np.zeros((h, w), dtype=np.uint8)
    for child in img_el:
        if leaf_labels is not None and child.attrib.get("label") not in leaf_labels:
            continue
        if child.tag == "polygon" and child.attrib.get("points", "").strip():
            pts = np.array(
                [list(map(float, p.split(","))) for p in child.attrib["points"].split(";") if p.strip()],
                dtype=np.float32,
            )
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        elif child.tag == "mask" and child.attrib.get("rle", "").strip():
            mw, mh = int(child.attrib["width"]), int(child.attrib["height"])
            left, top = int(child.attrib["left"]), int(child.attrib["top"])
            sub = decode_cvat_rle(child.attrib["rle"], mw, mh)
            y1, x1 = max(0, top), max(0, left)
            y2, x2 = min(h, top + mh), min(w, left + mw)
            mask[y1:y2, x1:x2] |= sub[(y1 - top):(y2 - top), (x1 - left):(x2 - left)]
    return mask

def binarize_mask(m, threshold=127):
    uniq = np.unique(m)
    if m.max() <= 1:
        return (m > 0.5), (not np.isin(uniq, [0, 1]).all())
    return (m > threshold), (not np.isin(uniq, [0, 255]).all())

def to_class_5(s_pct):
    if s_pct == 0:  return "C0"
    if s_pct < 10:  return "C1"
    if s_pct < 20:  return "C2"
    if s_pct < 30:  return "C3"
    return "C4+"

def load_xml_dict(zpath, leaf_labels=None):
    out = {}
    with zipfile.ZipFile(zpath) as zf:
        xnames = [n for n in zf.namelist() if n.lower().endswith(".xml") and "__macosx" not in n.lower()]
        for xn in xnames:
            root = ET.fromstring(zf.read(xn))
            for img_el in root.findall(".//image"):
                key = norm_stem(img_el.attrib["name"])
                id_str = img_el.attrib.get("id", "")
                xml_id = int(id_str) if id_str.isdigit() else None
                has_shape = any(
                    (leaf_labels is None or ch.attrib.get("label") in leaf_labels) and
                    ((ch.tag == "polygon" and ch.attrib.get("points", "").strip()) or
                     (ch.tag == "mask" and ch.attrib.get("rle", "").strip()))
                    for ch in img_el
                )
                out[key] = {"el": img_el, "id": xml_id, "has_shape": has_shape}
    return out

def sort_xml_keys(xml_dict):
    return sorted(
        xml_dict.keys(),
        key=lambda k: (0 if xml_dict[k]["id"] is not None else 1,
                       xml_dict[k]["id"] if xml_dict[k]["id"] is not None else 0,
                       k)
    )

# ===== ৪. নিয়ম লক: প্রথম ৪০০টি train_400_first, বাকিগুলো train_restAll =====
first_dict = load_xml_dict(BASE / "train_400_first.zip", LEAF_LABELS)
rest_dict  = load_xml_dict(BASE / "train_restAll.zip", LEAF_LABELS)
val_dict   = load_xml_dict(BASE / "val_set.zip", LEAF_LABELS)
test_dict  = load_xml_dict(BASE / "test_set.zip", LEAF_LABELS)

first_order = sort_xml_keys(first_dict)
rest_order  = sort_xml_keys(rest_dict)
print(f"XML লোড -> train_400_first: {len(first_dict)} | train_restAll: {len(rest_dict)} | "
      f"val_set: {len(val_dict)} | test_set: {len(test_dict)}")
print("দুই train XML-এ image ক্রম হুবহু এক?:", first_order == rest_order)

first_filled_order = [k for k in first_order if first_dict[k]["has_shape"]]
take_from_first = set(first_filled_order[:FIRST_N])

if first_filled_order:
    last_first_k = first_filled_order[min(FIRST_N, len(first_filled_order)) - 1]
    print(f"train_400_first থেকে লক: {len(take_from_first)}টি "
          f"(id={first_dict[first_filled_order[0]]['id']}..{first_dict[last_first_k]['id']})")
    print(f"  {len(take_from_first)}তম image: {last_first_k}")
    if len(first_filled_order) > FIRST_N:
        print(f"  {FIRST_N+1}তম image (train_restAll থেকে নেওয়া হবে): {first_filled_order[FIRST_N]}")

xml_leaves = {}
fallback_keys = []
for k in list(dict.fromkeys(first_order + rest_order)):
    f_item = first_dict.get(k)
    r_item = rest_dict.get(k)
    if k in take_from_first:
        status = "first400_both_filled" if (r_item and r_item["has_shape"]) else "first400_only_first"
        xml_leaves[k] = ("train_400_first", f_item["el"], status, f_item["id"])
    elif r_item and r_item["has_shape"]:
        xml_leaves[k] = ("train_restAll", r_item["el"], "rest_from_restAll", r_item["id"])
    elif f_item and f_item["has_shape"]:
        # train_restAll-এ খালি থাকলে খালি না রেখে fallback নেবে এবং নিচে প্রিন্ট করবে
        xml_leaves[k] = ("train_400_first", f_item["el"], "fallback_first_rest_empty", f_item["id"])
        fallback_keys.append(k)
    else:
        item = r_item or f_item
        xml_leaves[k] = ("none", item["el"], "both_empty", item["id"])

for k, item in val_dict.items():
    xml_leaves[k] = ("val_set", item["el"], "val_single", item["id"])
for k, item in test_dict.items():
    xml_leaves[k] = ("test_set", item["el"], "test_single", item["id"])

if fallback_keys:
    print(f"[নোট] ৪০০-এর পর {len(fallback_keys)}টি image train_restAll-এ খালি থাকায় "
          f"train_400_first থেকে fallback নেওয়া হয়েছে। প্রথমটি: {fallback_keys[0]}")

# ===== ৫. ম্যাচিং, S_GT হিসাব ও manifest + zip ওভাররাইট =====
img_map = find_files(EXTRACT_DIR, "images", {".jpg", ".jpeg", ".png", ".bmp"})
lesion_map = find_files(EXTRACT_DIR, "lesion_masks", {".png", ".jpg", ".jpeg", ".bmp"})

csv_files = [p for p in EXTRACT_DIR.rglob("*.csv") if "potato_severity" in p.name.lower()]
meta_map = {}
if csv_files:
    meta_df = pd.read_csv(csv_files[0])
    for _, r in meta_df.iterrows():
        meta_map[norm_stem(r["filename"])] = {
            "split": str(r["split"]).strip().lower() if pd.notna(r["split"]) else None,
            "label": str(r["class_name"]).strip() if pd.notna(r["class_name"]) else None,
        }

rows = []
for key, img_path in sorted(img_map.items()):
    img = cv2.imread(str(img_path))
    if img is None:
        rows.append({"image_id": key, "image_path": str(img_path), "issue": "corrupt_image"})
        continue
    h, w = img.shape[:2]

    m = meta_map.get(key, {})
    split = m.get("split") or "unknown"
    if split == "val":
        split = "valid"
    label = m.get("label") or "unknown"

    xml_item = xml_leaves.get(key)
    lesion_path = lesion_map.get(key)
    rec = {
        "image_id": key,
        "split": split,
        "disease_label": label,
        "H": h, "W": w,
        "image_path": str(img_path),
        "lesion_path": str(lesion_path) if lesion_path else "",
        "leaf_mask_path": "",
        "leaf_source_zip": xml_item[0] if xml_item else "",
        "leaf_merge_status": xml_item[2] if xml_item else "",
        "cvat_xml_id": xml_item[3] if xml_item else None,
        "missing_leaf_xml": xml_item is None,
        "missing_lesion_mask": lesion_path is None,
        "size_mismatch": False,
        "empty_leaf": False,
        "non_binary_lesion": False,
        "leaf_area_px": None,
        "lesion_in_leaf_px": None,
        "spillover_px": None,
        "S_GT": None,
        "severity_class": None,
        "near_boundary": False,
        "label_mismatch": False,
        "issue": "",
    }

    if xml_item is None or lesion_path is None:
        rows.append(rec)
        continue

    leaf_mask = rasterize_leaf(xml_item[1], leaf_labels=LEAF_LABELS)
    lesion_raw = cv2.imread(str(lesion_path), cv2.IMREAD_GRAYSCALE)
    if lesion_raw is None:
        rec["missing_lesion_mask"] = True
        rows.append(rec)
        continue

    if leaf_mask.shape != (h, w) or lesion_raw.shape != (h, w):
        rec["size_mismatch"] = True
        rec["issue"] = f"leaf={leaf_mask.shape}, lesion={lesion_raw.shape}"
        rows.append(rec)
        continue

    leaf_save = LEAF_PNG_DIR / split / f"{key}.png"
    leaf_save.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(leaf_save), (leaf_mask * 255).astype(np.uint8))
    rec["leaf_mask_path"] = str(leaf_save)

    leaf_bin = leaf_mask > 0
    lesion_bin, non_bin = binarize_mask(lesion_raw, threshold=127)
    rec["non_binary_lesion"] = bool(non_bin)

    leaf_area = int(leaf_bin.sum())
    lesion_in = int((lesion_bin & leaf_bin).sum())
    spillover = int((lesion_bin & (~leaf_bin)).sum())
    rec["leaf_area_px"] = leaf_area
    rec["lesion_in_leaf_px"] = lesion_in
    rec["spillover_px"] = spillover

    if leaf_area == 0:
        rec["empty_leaf"] = True
        rows.append(rec)
        continue

    s_gt = (lesion_in / leaf_area) * 100.0
    lbl_low = label.lower()
    rec.update({
        "S_GT": round(s_gt, 4),
        "severity_class": to_class_5(s_gt),
        "near_boundary": any(abs(s_gt - t) <= 3.0 for t in BOUNDARY_THRESHOLDS),
        "label_mismatch": bool(("healthy" in lbl_low and lesion_in > 0) or ("blight" in lbl_low and lesion_in == 0)),
    })
    rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
zip_out = shutil.make_archive(str(OUT_ZIP), "zip", LEAF_PNG_DIR)

# ===== ৬. অডিট সামারি =====
print(f"\nসম্পন্ন: {OUT_CSV} (মোট রো: {len(df)})")
print(f"আপডেটেড leaf mask zip: {zip_out}")
print("leaf_source_zip সংখ্যা:", df["leaf_source_zip"].value_counts().to_dict())
print("leaf_merge_status সংখ্যা:", df["leaf_merge_status"].value_counts().to_dict())

for col in ("missing_leaf_xml", "missing_lesion_mask", "size_mismatch", "empty_leaf", "non_binary_lesion", "near_boundary", "label_mismatch"):
    print(f"{col}: {int(df[col].fillna(False).sum())}")

sp_df = df[df["spillover_px"].fillna(0) > 0]
print(f"spillover > 0 ছবি: {len(sp_df)}")
if len(sp_df):
    print("  split অনুযায়ী:", sp_df["split"].value_counts().to_dict())
    print("  spillover_px median / max:", int(sp_df["spillover_px"].median()), "/", int(sp_df["spillover_px"].max()))

print("\n--- Split × Severity Class (C0–C4+) ---")
print(pd.crosstab(df["split"].fillna("unknown"), df["severity_class"].fillna("MISSING"), margins=True))

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

BASE = Path("/content/drive/MyDrive/2nd Phase PLB Workspace")
REV_DIR = BASE / "clean_outputs" / "review"
REV_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(BASE / "clean_outputs" / "image_manifest.csv")

def draw_cnt(img, mask, color, thickness=1):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, color, thickness)

def get_poly_masks(zpath, target_keys):
    out = {}
    with zipfile.ZipFile(zpath) as zf:
        for xn in [n for n in zf.namelist() if n.lower().endswith(".xml") and "__macosx" not in n.lower()]:
            for img_el in ET.fromstring(zf.read(xn)).findall(".//image"):
                k = Path(img_el.attrib["name"]).stem.lower()
                if k in target_keys:
                    h, w = int(img_el.attrib["height"]), int(img_el.attrib["width"])
                    m = np.zeros((h, w), dtype=np.uint8)
                    for ch in img_el:
                        if ch.tag == "polygon" and ch.attrib.get("label") == "leaf" and ch.attrib.get("points", "").strip():
                            pts = np.array(
                                [list(map(float, p.split(","))) for p in ch.attrib["points"].split(";") if p.strip()],
                                dtype=np.float32
                            )
                            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
                    out[k] = m
    return out

# ১. ৪৭টি first400_both_filled ছবির diff হিসাব ও visual তুলনা (সবুজ=train_400_first, লাল=train_restAll)
ov = df[df["leaf_merge_status"] == "first400_both_filled"].copy()
keys = set(ov["image_id"])
m_first = get_poly_masks(BASE / "train_400_first.zip", keys)
m_rest  = get_poly_masks(BASE / "train_restAll.zip", keys)

diffs = []
for k in ov["image_id"]:
    m1, m2 = m_first.get(k), m_rest.get(k)
    diffs.append(int((m1 != m2).sum()) if (m1 is not None and m2 is not None and m1.shape == m2.shape) else -1)
ov["diff_px"] = diffs
ov = ov.sort_values("diff_px", ascending=False)

if len(ov):
    print(f"৪৭টি ওভারল্যাপ diff px -> min: {int(ov['diff_px'].min())}, "
          f"median: {int(ov['diff_px'].median())}, "
          f"max: {int(ov['diff_px'].max())}")
    mid = len(ov) // 2
    sample_ov = pd.concat([ov.head(3), ov.iloc[max(0, mid - 1):mid + 2]]).drop_duplicates("image_id").head(6)
    tiles = []
    for _, r in sample_ov.iterrows():
        im = cv2.imread(r["image_path"])
        draw_cnt(im, m_first[r["image_id"]], (0, 255, 0), 1)
        draw_cnt(im, m_rest[r["image_id"]],  (0, 0, 255), 1)
        im = cv2.resize(im, (320, 320))
        cv2.putText(im, f"id={int(r['cvat_xml_id'])} diff={int(r['diff_px'])}px", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
        cv2.putText(im, f"id={int(r['cvat_xml_id'])} diff={int(r['diff_px'])}px", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        cv2.putText(im, r["image_id"][:24], (6, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 3 != 0:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(REV_DIR / "overlap_47_check.jpg"), grid)
    print("সেভ হয়েছে:", REV_DIR / "overlap_47_check.jpg")

# ২. Valid/Test রিভিউ লিস্ট CSV + সব ২১টি spillover ছবির ওভারলে
vt_mask = df["split"].isin(["valid", "test"])
vt_review = df[vt_mask & ((df["spillover_px"] > 0) | (df["near_boundary"]))].sort_values(
    ["split", "spillover_px"], ascending=[True, False]
)
review_cols = ["split", "image_id", "cvat_xml_id", "disease_label", "S_GT", "severity_class", "spillover_px", "near_boundary"]
vt_review[review_cols].to_csv(REV_DIR / "val_test_review_list.csv", index=False)
print(f"\nValid/Test রিভিউ লিস্ট সেভ হয়েছে ({len(vt_review)}টি ছবি):", REV_DIR / "val_test_review_list.csv")

vt_sp = df[vt_mask & (df["spillover_px"] > 0)].sort_values("spillover_px", ascending=False)
print(f"Valid/Test spillover ছবি ({len(vt_sp)}টি) — শীর্ষ ৮টি:")
print(vt_sp[["split", "image_id", "spillover_px", "S_GT", "severity_class"]].head(8).to_string(index=False))

def make_overlay(row):
    im = cv2.imread(row["image_path"])
    leaf = cv2.imread(row["leaf_mask_path"], cv2.IMREAD_GRAYSCALE) > 127
    les  = cv2.imread(row["lesion_path"], cv2.IMREAD_GRAYSCALE) > 127
    ov_im = im.copy()
    draw_cnt(ov_im, leaf.astype(np.uint8), (0, 255, 0), 1)
    ov_im[les & leaf]  = (0.5 * ov_im[les & leaf]  + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    ov_im[les & ~leaf] = np.array([0, 0, 255], dtype=np.uint8)
    ov_im = cv2.resize(ov_im, (256, 256))
    txt = f"{row['split'][:3]} {row['severity_class']} S={row['S_GT']:.1f}% sp={int(row['spillover_px'])}"
    cv2.putText(ov_im, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 3)
    cv2.putText(ov_im, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
    return ov_im

if len(vt_sp):
    t2 = [make_overlay(r) for _, r in vt_sp.iterrows()]
    while len(t2) % 4 != 0:
        t2.append(np.zeros_like(t2[0]))
    cv2.imwrite(str(REV_DIR / "val_test_spillover_review.jpg"), np.vstack([np.hstack(t2[i:i + 4]) for i in range(0, len(t2), 4)]))
    print("সেভ হয়েছে:", REV_DIR / "val_test_spillover_review.jpg")

"""
# **`Colab AgroClim Audit Script`**
"""

from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import drive

drive.mount('/content/drive')

def find_file(name):
    hits = list(Path('/content/drive/MyDrive').rglob(name))
    assert hits, f'Drive-এ পাওয়া যায়নি: {name}'
    hits.sort(key=lambda p: (0 if ('2nd Phase' in str(p) or 'PLB' in str(p)) else 1, len(str(p))))
    return hits[0]

PQ_PATH = find_file('agroclim_hourly.parquet')
ST_PATH = find_file('agroclim_stations.csv')
OUT_DIR = PQ_PATH.parent / 'clean_outputs' / 'agroclim_audit'
OUT_DIR.mkdir(parents=True, exist_ok=True)
print('Parquet :', PQ_PATH)
print('Stations:', ST_PATH)
print('Out dir :', OUT_DIR)

# 1. Load & basic schema audit
df = pd.read_parquet(PQ_PATH)
st = pd.read_csv(ST_PATH)
df['station_id'] = df['station_id'].astype(str).str.strip()
st['station_id'] = st['station_id'].astype(str).str.strip()
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(['station_id', 'timestamp']).reset_index(drop=True)

print('\n=== 1. SCHEMA & DUPLICATES ===')
print(f'Shape: {df.shape} | Unique stations: {df["station_id"].nunique()}')
print('Dtypes:\n', df.dtypes)
n_dup = int(df.duplicated(['station_id', 'timestamp']).sum())
print(f'Duplicate (station_id, timestamp): {n_dup}')
print(f'Date range: {df["timestamp"].min()} -> {df["timestamp"].max()}')

core_cols = ['temp_c', 'rh_pct', 'rain_mm', 'lwd_frac']
raw_cols = [c for c in ['i5', 'par_h', 'rg', 'u8', 'u9', 'vt', 'vx'] if c in df.columns]
print('\nUnconfirmed raw columns (model-এ যাবে না):')
for c in raw_cols:
    s = df[c]
    non_null_pct = 100.0 * s.notna().mean()
    if pd.api.types.is_numeric_dtype(s) and s.notna().any():
        print(f'  {c:6s} | dtype={str(s.dtype):8s} | non-null={non_null_pct:5.1f}% | min={s.min():.3g} max={s.max():.3g}')
    else:
        samp = s.dropna().astype(str).unique()[:4].tolist()
        print(f'  {c:6s} | dtype={str(s.dtype):8s} | non-null={non_null_pct:5.1f}% | sample={samp}')

# Station eligibility flags
drop_reasons = {}
for _, r in st.iterrows():
    sid = r['station_id']
    reasons = []
    if float(r['lwd_missing_pct']) >= 99.9:
        reasons.append('100%_lwd_miss')
    if sid.startswith('97'):
        reasons.append('overseas_97xxx')
    if str(r['start'])[:10] >= '2019-12-01':
        reasons.append(f'late_start_{str(r["start"])[:10]}')
    if reasons:
        drop_reasons[sid] = ';'.join(reasons)

EXCLUDED = set(drop_reasons.keys())
ELIGIBLE = sorted(set(st['station_id']) - EXCLUDED)
print(f'\nExcluded ({len(EXCLUDED)}): {sorted(drop_reasons.items())}')
print(f'Eligible ({len(ELIGIBLE)})')
no_meta_elig = st[st['station_id'].isin(ELIGIBLE) & (st['latitude'].isna() | st['longitude'].isna())]['station_id'].tolist()
print(f'Eligible with blank lat/lon ({len(no_meta_elig)}): {no_meta_elig}')

# 2. Extreme / Spike QC (Flag + NaN, NO capping)
print('\n=== 2. SPIKE & OUT-OF-RANGE QC ===')
f_temp_lo = df['temp_c'].notna() & (df['temp_c'] < -25.0)
f_temp_hi = df['temp_c'].notna() & (df['temp_c'] > 45.0)
f_temp = f_temp_lo | f_temp_hi

f_rain_neg = df['rain_mm'].notna() & (df['rain_mm'] < 0.0)
f_rain_50  = df['rain_mm'].notna() & (df['rain_mm'] > 50.0)
f_rain_100 = df['rain_mm'].notna() & (df['rain_mm'] > 100.0)
f_rain_150 = df['rain_mm'].notna() & (df['rain_mm'] > 150.0)
f_rain = f_rain_neg | f_rain_150

f_rh  = df['rh_pct'].notna() & ((df['rh_pct'] < 0.0) | (df['rh_pct'] > 100.0))
f_lwd = df['lwd_frac'].notna() & ((df['lwd_frac'] < 0.0) | (df['lwd_frac'] > 1.0))

is_elig = df['station_id'].isin(ELIGIBLE)
for name, mask in [
    ('temp_c < -25', f_temp_lo), ('temp_c > 45', f_temp_hi),
    ('rain_mm < 0', f_rain_neg), ('rain_mm > 50', f_rain_50),
    ('rain_mm > 100', f_rain_100), ('rain_mm > 150', f_rain_150),
    ('rh_pct out [0,100]', f_rh), ('lwd_frac out [0,1]', f_lwd),
]:
    print(f'  {name:20s} | total={int(mask.sum()):6d} | eligible47={int((mask & is_elig).sum()):6d} | excluded7={int((mask & ~is_elig).sum()):6d}')

# Core summary quantiles (raw)
print('\nRaw quantiles:')
for c in core_cols:
    s = df[c]
    q = s.quantile([0.001, 0.01, 0.5, 0.99, 0.999])
    print(f'  {c:8s} | null={int(s.isna().sum()):8d} ({100*s.isna().mean():4.1f}%) | min={s.min():.3f} | p0.1={q[0.001]:.2f} med={q[0.5]:.2f} p99.9={q[0.999]:.2f} | max={s.max():.3f}')

# Flagged QC table export
out_mask = f_temp | f_rain | f_rh | f_lwd
out_df = df.loc[out_mask, ['station_id', 'timestamp'] + core_cols].copy()
out_df['eligible47'] = out_df['station_id'].isin(ELIGIBLE)
out_df['flag_temp'] = f_temp.loc[out_mask].values
out_df['flag_rain'] = f_rain.loc[out_mask].values
out_df['flag_rh'] = f_rh.loc[out_mask].values
out_df['flag_lwd'] = f_lwd.loc[out_mask].values
out_df.to_csv(OUT_DIR / 'qc_outliers_temp_rain.csv', index=False)

print('\nTop 15 rain_mm spikes:')
print(df.nlargest(15, 'rain_mm')[['station_id', 'timestamp', 'temp_c', 'rh_pct', 'rain_mm', 'lwd_frac']].to_string(index=False))
print('\nTop 10 coldest temp_c:')
print(df.nsmallest(10, 'temp_c')[['station_id', 'timestamp', 'temp_c', 'rh_pct', 'rain_mm', 'lwd_frac']].to_string(index=False))
print('\nTop 10 hottest temp_c:')
print(df.nlargest(10, 'temp_c')[['station_id', 'timestamp', 'temp_c', 'rh_pct', 'rain_mm', 'lwd_frac']].to_string(index=False))

# Create clean in-memory Series (Flag + NaN, never overwritten on Drive)
temp_q = df['temp_c'].mask(f_temp)
rh_q   = df['rh_pct'].mask(f_rh)
rain_q = df['rain_mm'].mask(f_rain)
lwd_q  = df['lwd_frac'].mask(f_lwd)

# 1-hour step jump check on clean temp
same_sid = df['station_id'].eq(df['station_id'].shift(1))
dt_1h = (df['timestamp'] - df['timestamp'].shift(1)) == pd.Timedelta(hours=1)
t_jump = (temp_q - temp_q.shift(1)).abs()
jump_mask = same_sid & dt_1h & (t_jump > 15.0)
print(f'\n1-hour |Δtemp_c| > 15°C jumps: total={int(jump_mask.sum())} | eligible47={int((jump_mask & is_elig).sum())}')

# 3. LWD sensor sanity & dead/stuck check
print('\n=== 3. LWD SENSOR SANITY & RAIN CONSISTENCY ===')
def max_stuck_runs(arr):
    if len(arr) == 0:
        return 0, 0, 0
    valid = ~np.isnan(arr)
    change = np.empty(len(arr), dtype=bool)
    change[0] = True
    change[1:] = (~valid[1:]) | (~valid[:-1]) | (arr[1:] != arr[:-1])
    idx = np.flatnonzero(change)
    lens = np.diff(np.append(idx, len(arr)))
    vals = arr[idx]
    m0 = int(lens[vals == 0.0].max()) if (vals == 0.0).any() else 0
    m1 = int(lens[vals == 1.0].max()) if (vals == 1.0).any() else 0
    mo_mask = (~np.isnan(vals)) & (vals > 0.0) & (vals < 1.0)
    mo = int(lens[mo_mask].max()) if mo_mask.any() else 0
    return m0, m1, mo

lwd_rows = []
for sid, gidx in df.groupby('station_id', sort=True).indices.items():
    lw = lwd_q.to_numpy()[gidx]
    rn = rain_q.to_numpy()[gidx]
    rh = rh_q.to_numpy()[gidx]
    non_null = lw[~np.isnan(lw)]
    n_nn = len(non_null)
    miss_pct = 100.0 * (1.0 - n_nn / len(lw))
    frac_0 = 100.0 * (non_null == 0.0).mean() if n_nn else np.nan
    frac_1 = 100.0 * (non_null == 1.0).mean() if n_nn else np.nan
    frac_mid = 100.0 * ((non_null > 0.0) & (non_null < 1.0)).mean() if n_nn else np.nan

    m_r1 = (~np.isnan(rn)) & (rn >= 1.0) & (~np.isnan(lw))
    n_r1 = int(m_r1.sum())
    p_l0_r1 = 100.0 * (lw[m_r1] == 0.0).mean() if n_r1 else np.nan

    m_r2 = (~np.isnan(rn)) & (rn >= 2.0) & (~np.isnan(lw))
    n_r2 = int(m_r2.sum())
    p_l0_r2 = 100.0 * (lw[m_r2] == 0.0).mean() if n_r2 else np.nan

    m_rh98 = (~np.isnan(rh)) & (rh >= 98.0) & (~np.isnan(lw))
    n_rh98 = int(m_rh98.sum())
    p_l0_rh98 = 100.0 * (lw[m_rh98] == 0.0).mean() if n_rh98 else np.nan

    m0, m1, mo = max_stuck_runs(lw)
    lwd_rows.append(dict(
        station_id=sid, eligible47=(sid in ELIGIBLE), drop_reason=drop_reasons.get(sid, ''),
        rows=len(lw), lwd_miss_pct=round(miss_pct, 2),
        frac_eq_0=round(frac_0, 2) if n_nn else np.nan,
        frac_mid=round(frac_mid, 2) if n_nn else np.nan,
        frac_eq_1=round(frac_1, 2) if n_nn else np.nan,
        n_rain_ge1=n_r1, p_lwd0_rain_ge1=round(p_l0_r1, 2) if n_r1 else np.nan,
        n_rain_ge2=n_r2, p_lwd0_rain_ge2=round(p_l0_r2, 2) if n_r2 else np.nan,
        p_lwd0_rh_ge98=round(p_l0_rh98, 2) if n_rh98 else np.nan,
        max_stuck_0h=m0, max_stuck_1h=m1, max_stuck_mid_h=mo,
    ))

lwd_audit = pd.DataFrame(lwd_rows)
lwd_audit.to_csv(OUT_DIR / 'station_lwd_audit.csv', index=False)

elig_lwd = lwd_audit[lwd_audit['eligible47']].copy()
print('Eligible stations sorted by P(lwd==0 | rain>=1.0) — top 12:')
print(elig_lwd.sort_values('p_lwd0_rain_ge1', ascending=False)[
    ['station_id', 'lwd_miss_pct', 'frac_mid', 'n_rain_ge1', 'p_lwd0_rain_ge1', 'p_lwd0_rain_ge2', 'p_lwd0_rh_ge98', 'max_stuck_0h', 'max_stuck_1h', 'max_stuck_mid_h']
].head(12).to_string(index=False))

binary_like = elig_lwd[elig_lwd['frac_mid'] < 1.0]['station_id'].tolist()
print(f'\nBinary-like LWD stations (0<lwd<1 < 1%): {binary_like}')
stuck_flags = elig_lwd[(elig_lwd['max_stuck_1h'] >= 72) | (elig_lwd['max_stuck_mid_h'] >= 72)][
    ['station_id', 'max_stuck_1h', 'max_stuck_mid_h']
]
print(f'Stuck-LWD (>=72h at 1 or mid-value):\n{stuck_flags.to_string(index=False) if len(stuck_flags) else "  None"}')

# 4. Diurnal peak check (timezone convention audit)
print('\n=== 4. DIURNAL PEAK CHECK (heure 1-24 -> 00-23) ===')
hours = df['timestamp'].dt.hour
months = df['timestamp'].dt.month
is_97 = df['station_id'].str.startswith('97')
meta_ids = set(st[st['station_id'].isin(ELIGIBLE) & st['latitude'].notna()]['station_id'])
is_metro = df['station_id'].isin(meta_ids)

def diurnal_stats(mask, label):
    d_all = {}
    for m_label, m_mask in [('Jan', months == 1), ('Jul', months == 7), ('All', np.ones(len(df), bool))]:
        sub_t = temp_q[mask & m_mask]
        sub_h = hours[mask & m_mask]
        if sub_t.notna().any():
            prof = sub_t.groupby(sub_h).mean()
            d_all[m_label] = prof
            print(f'  {label:10s} {m_label:3s} | temp peak={int(prof.idxmax()):02d}h ({prof.max():.1f}°C) | trough={int(prof.idxmin()):02d}h ({prof.min():.1f}°C)')
    sub_l = lwd_q[mask]
    prof_l = sub_l.groupby(hours[mask]).mean() if sub_l.notna().any() else None
    if prof_l is not None:
        print(f'  {label:10s} All | lwd  peak={int(prof_l.idxmax()):02d}h ({prof_l.max():.3f}) | trough={int(prof_l.idxmin()):02d}h ({prof_l.min():.3f})')
    return d_all, prof_l

dm_t, dm_l = diurnal_stats(is_metro, 'Metro')
d97_t, d97_l = diurnal_stats(is_97, '97xxx')

prof_rg = None
if 'rg' in df.columns and pd.api.types.is_numeric_dtype(df['rg']) and df.loc[is_metro, 'rg'].notna().any():
    prof_rg = df.loc[is_metro, 'rg'].groupby(hours[is_metro]).mean()
    print(f'  Metro      All | rg   peak={int(prof_rg.idxmax()):02d}h ({prof_rg.max():.1f})')

# 5. Spatial distance check (Haversine)
print('\n=== 5. SPATIAL PROXIMITY (<40 km) ===')
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

st_geo = st.dropna(subset=['latitude', 'longitude']).reset_index(drop=True)
pairs = []
for i in range(len(st_geo)):
    for j in range(i + 1, len(st_geo)):
        r1, r2 = st_geo.iloc[i], st_geo.iloc[j]
        dkm = haversine_km(r1['latitude'], r1['longitude'], r2['latitude'], r2['longitude'])
        if dkm <= 50.0:
            pairs.append(dict(
                id1=r1['station_id'], city1=r1['city'],
                id2=r2['station_id'], city2=r2['city'],
                dist_km=round(dkm, 2),
                same_dept=(r1['station_id'][:2] == r2['station_id'][:2]),
                both_eligible=((r1['station_id'] in ELIGIBLE) and (r2['station_id'] in ELIGIBLE)),
            ))
pair_df = pd.DataFrame(pairs).sort_values('dist_km') if pairs else pd.DataFrame()
pair_df.to_csv(OUT_DIR / 'station_pairs_under_50km.csv', index=False)
if len(pair_df):
    print(pair_df[pair_df['dist_km'] <= 40.0].to_string(index=False))
else:
    print('  No pairs <= 40 km')

# Same 2-digit department prefix check among eligible 47 (including metadata-blank!)
elig_df_tmp = pd.DataFrame({'station_id': ELIGIBLE, 'dept': [s[:2] for s in ELIGIBLE]})
multi_dept = elig_df_tmp.groupby('dept')['station_id'].apply(list)
multi_dept = multi_dept[multi_dept.apply(len) > 1]
print('\nEligible 47 — shared 2-digit dept prefixes:')
for dept, ids in multi_dept.items():
    print(f'  dept {dept}: {ids}')

# 6. Exact Noon-to-Noon 144h window survival (global weekly anchors, step=168h)
print('\n=== 6. NOON-TO-NOON 144h WINDOW SURVIVAL (step=168h, >=137/144, max_gap<=3h) ===')
anchor = pd.Timestamp('1993-01-01 12:00:00')
last_ts = pd.Timestamp('2025-12-31 23:00:00')
all_starts = pd.date_range(anchor, last_ts - pd.Timedelta(hours=143), freq='168h')
all_ends = all_starts + pd.Timedelta(hours=143)
n_weeks = len(all_starts)

win_split = np.where(
    all_ends.year <= 2019, 'train',
    np.where((all_starts.year >= 2020) & (all_ends.year <= 2022), 'valid',
             np.where(all_starts.year >= 2023, 'test', 'cross_boundary'))
)
win_apr_sep = np.isin(all_starts.month, [4, 5, 6, 7, 8, 9])
print(f'Global weekly slots: {n_weeks} | boundary-crossing slots: {int((win_split=="cross_boundary").sum())}')

def max_consec_true(mat):
    cur = np.zeros(mat.shape[0], dtype=np.int16)
    mx = np.zeros(mat.shape[0], dtype=np.int16)
    for j in range(mat.shape[1]):
        cur = np.where(mat[:, j], cur + 1, 0)
        mx = np.maximum(mx, cur)
    return mx

raw_all_ok = (df['temp_c'].notna() & df['rh_pct'].notna() & df['rain_mm'].notna() & df['lwd_frac'].notna()).to_numpy()
q_trr_ok   = (temp_q.notna() & rh_q.notna() & rain_q.notna()).to_numpy()
q_all_ok   = (temp_q.notna() & rh_q.notna() & rain_q.notna() & lwd_q.notna()).to_numpy()
hr_offset  = ((df['timestamp'] - anchor).dt.total_seconds() // 3600).astype(np.int64).to_numpy()
ts_np      = df['timestamp'].to_numpy()

surv_rows = []
for sid, gidx in df.groupby('station_id', sort=True).indices.items():
    offs = hr_offset[gidx]
    w_idx = offs // 168
    h_idx = offs % 168
    keep = (w_idx >= 0) & (w_idx < n_weeks) & (h_idx < 144)
    wi, hi = w_idx[keep], h_idx[keep]
    gi = gidx[keep]

    m_raw = np.zeros((n_weeks, 144), dtype=bool)
    m_trr = np.zeros((n_weeks, 144), dtype=bool)
    m_all = np.zeros((n_weeks, 144), dtype=bool)
    m_raw[wi, hi] = raw_all_ok[gi]
    m_trr[wi, hi] = q_trr_ok[gi]
    m_all[wi, hi] = q_all_ok[gi]

    def pass_mask(m):
        return (m.sum(axis=1) >= 137) & (max_consec_true(~m) <= 3)

    ok_raw = pass_mask(m_raw)
    ok_trr = pass_mask(m_trr)
    ok_all = pass_mask(m_all)

    row = dict(
        station_id=sid, eligible47=(sid in ELIGIBLE),
        total_raw=int(ok_raw.sum()),
        total_clean=int(ok_all.sum()),
        lost_to_qc=int(ok_raw.sum() - ok_all.sum()),
        total_trr_only=int(ok_trr.sum()),
    )
    for sp in ['train', 'valid', 'test', 'cross_boundary']:
        sp_m = (win_split == sp)
        row[f'{sp}_all'] = int((ok_all & sp_m).sum())
        row[f'{sp}_apr_sep'] = int((ok_all & sp_m & win_apr_sep).sum())
    surv_rows.append(row)

surv_df = pd.DataFrame(surv_rows)
surv_df.to_csv(OUT_DIR / 'window_survival_by_station.csv', index=False)

es = surv_df[surv_df['eligible47']]
print('\nEligible 47 summary:')
for sp in ['train', 'valid', 'test', 'cross_boundary']:
    print(f'  {sp:15s} | all-year={es[f"{sp}_all"].sum():6d} | Apr-Sep={es[f"{sp}_apr_sep"].sum():6d}')
print(f'  Total clean={es["total_clean"].sum()} | raw={es["total_raw"].sum()} | lost to temp/rain QC={es["lost_to_qc"].sum()} | T+RH+Rain only={es["total_trr_only"].sum()}')
print(f'  Low-survival eligible stations (<500 train windows):')
low_s = es[es['train_all'] < 500][['station_id', 'train_all', 'valid_all', 'test_all', 'total_clean', 'lost_to_qc']]
print(low_s.to_string(index=False) if len(low_s) else '  None')

es_no78 = es[es['station_id'] != '78615002']
print(f'\nSensitivity (without 78615002 — 54.13% LWD miss): train={es_no78["train_all"].sum()}, valid={es_no78["valid_all"].sum()}, test={es_no78["test_all"].sum()}')

# Check if optional existing window CSV exists in Drive for reference
sim_hits = list(Path('/content/drive/MyDrive').rglob('agroclim_simcast_windows_noon.csv'))
print(f'\nOptional agroclim_simcast_windows_noon.csv found in Drive: {len(sim_hits)}')

# 7. Plots
df_yr = df['timestamp'].dt.year
miss_piv = df['lwd_frac'].isna().groupby([df['station_id'], df_yr]).mean().unstack(fill_value=1.0) * 100.0
miss_piv = miss_piv.loc[sorted(miss_piv.index)]
ylabels = [f'{s} [DROP]' if s in EXCLUDED else (f'{s} [NM]' if s in no_meta_elig else s) for s in miss_piv.index]

fig, ax = plt.subplots(figsize=(14, 13))
im = ax.imshow(miss_piv.values, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
ax.set_yticks(range(len(ylabels)))
ax.set_yticklabels(ylabels, fontsize=7.5)
ax.set_xticks(range(len(miss_piv.columns)))
ax.set_xticklabels(miss_piv.columns, rotation=90, fontsize=8)
ax.set_title('AgroClim Hourly LWD Missing % (1993–2025) | [DROP]=7 excluded, [NM]=blank metadata', fontsize=11)
plt.colorbar(im, ax=ax, label='LWD missing %', shrink=0.7)
plt.tight_layout()
plt.savefig(OUT_DIR / 'lwd_missing_heatmap.jpg', dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
# (0,0) Diurnal temp Jan vs Jul
for lbl, prof, ls in [('Metro Jan', dm_t.get('Jan'), '-'), ('Metro Jul', dm_t.get('Jul'), '-'),
                      ('97xxx Jan', d97_t.get('Jan'), '--'), ('97xxx Jul', d97_t.get('Jul'), '--')]:
    if prof is not None:
        axes[0, 0].plot(prof.index, prof.values, ls=ls, marker='o', markersize=3, label=lbl)
axes[0, 0].set_title('Diurnal Mean temp_c (Jan vs Jul)')
axes[0, 0].set_xlabel('Hour (source local time)'); axes[0, 0].set_ylabel('°C')
axes[0, 0].set_xticks(range(0, 24, 2)); axes[0, 0].grid(alpha=0.3); axes[0, 0].legend(fontsize=8)

# (0,1) Diurnal LWD (+ rg if numeric)
if dm_l is not None:
    axes[0, 1].plot(dm_l.index, dm_l.values, color='tab:blue', marker='o', markersize=3, label='Metro LWD')
if d97_l is not None:
    axes[0, 1].plot(d97_l.index, d97_l.values, color='tab:cyan', ls='--', marker='o', markersize=3, label='97xxx LWD')
axes[0, 1].set_title('Diurnal LWD (and rg if numeric)')
axes[0, 1].set_xlabel('Hour'); axes[0, 1].set_ylabel('Mean lwd_frac')
axes[0, 1].set_xticks(range(0, 24, 2)); axes[0, 1].grid(alpha=0.3)
if prof_rg is not None:
    ax2 = axes[0, 1].twinx()
    ax2.plot(prof_rg.index, prof_rg.values, color='tab:orange', alpha=0.8, label='Metro rg')
    ax2.set_ylabel('Mean rg', color='tab:orange')
axes[0, 1].legend(fontsize=8, loc='upper left')

# (1,0) Top 15 eligible stations P(lwd==0 | rain>=1.0)
top_r = elig_lwd.sort_values('p_lwd0_rain_ge1', ascending=False).head(15).iloc[::-1]
axes[1, 0].barh(top_r['station_id'], top_r['p_lwd0_rain_ge1'].fillna(0), color='tab:red', alpha=0.8)
axes[1, 0].axvline(20.0, color='black', ls='--', lw=1, label='20% flag line')
axes[1, 0].set_title('Top 15 Eligible: P(lwd==0 | rain>=1.0 mm/h) %')
axes[1, 0].set_xlabel('%'); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(axis='x', alpha=0.3)

# (1,1) Spike counts eligible47 vs excluded7
cats = ['temp<-25', 'temp>45', 'rain>50', 'rain>100', 'rain>150']
masks = [f_temp_lo, f_temp_hi, f_rain_50, f_rain_100, f_rain_150]
c_el = [int((m & is_elig).sum()) for m in masks]
c_ex = [int((m & ~is_elig).sum()) for m in masks]
x = np.arange(len(cats))
axes[1, 1].bar(x - 0.18, c_el, width=0.35, label='Eligible 47')
axes[1, 1].bar(x + 0.18, c_ex, width=0.35, label='Excluded 7')
for xi, a, b in zip(x, c_el, c_ex):
    if a: axes[1, 1].text(xi - 0.18, a, str(a), ha='center', va='bottom', fontsize=7)
    if b: axes[1, 1].text(xi + 0.18, b, str(b), ha='center', va='bottom', fontsize=7)
axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(cats, fontsize=8)
axes[1, 1].set_title('Out-of-range Spike Counts (Eligible vs Excluded)')
axes[1, 1].set_ylabel('Row count'); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / 'diurnal_and_rain_qc.jpg', dpi=150)
plt.close(fig)

# Save JSON summary
summary = dict(
    rows=int(len(df)), stations=int(df['station_id'].nunique()),
    duplicates=n_dup, excluded=drop_reasons, eligible_count=len(ELIGIBLE),
    no_meta_eligible=no_meta_elig,
    qc_counts=dict(
        temp_lo=int(f_temp_lo.sum()), temp_hi=int(f_temp_hi.sum()),
        rain_neg=int(f_rain_neg.sum()), rain_gt_150=int(f_rain_150.sum()),
        rh_out=int(f_rh.sum()), lwd_out=int(f_lwd.sum()),
        temp_jump_gt15_elig=int((jump_mask & is_elig).sum()),
    ),
    window_survival_eligible47={
        sp: dict(all=int(es[f'{sp}_all'].sum()), apr_sep=int(es[f'{sp}_apr_sep'].sum()))
        for sp in ['train', 'valid', 'test', 'cross_boundary']
    },
    lost_to_qc_eligible47=int(es['lost_to_qc'].sum()),
)
with open(OUT_DIR / 'audit_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print('\nSAVED TO:', OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(' -', p.name)

"""
# **`AGROCLIM CLEAN PIPELINE (Colab-ready, raw parquet untouched)`**
"""

# === AGROCLIM CLEAN PIPELINE (Colab-ready, raw parquet untouched) ===
from pathlib import Path
import json
import numpy as np
import pandas as pd

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except Exception:
    pass

# ---------- 1. LOCATE FILES ----------
ROOT = Path("/content/drive/MyDrive")
def find_file(name):
    hits = sorted(ROOT.rglob(name), key=lambda p: ("2nd Phase PLB Workspace" not in str(p), len(str(p))))
    if not hits:
        raise FileNotFoundError(f"{name} পাওয়া যায়নি {ROOT}-এর নিচে।")
    return hits[0]

PARQUET_PATH = find_file("agroclim_hourly.parquet")
STATIONS_PATH = find_file("agroclim_stations.csv")
OUT_DIR = PARQUET_PATH.parent / "clean_outputs" / "agroclim_clean"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Parquet :", PARQUET_PATH)
print("Stations:", STATIONS_PATH)
print("Out dir :", OUT_DIR)

# ---------- 2. LOAD CORE COLUMNS ONLY & FILTER ELIGIBLE 47 ----------
UNCONFIRMED_COLS = ["i5", "par_h", "rg", "u8", "u9", "vt", "vx"]
EXCLUDED = {
    "24340001": "late_start_2021-06-01",
    "74281004": "100%_lwd_miss",
    "91272001": "late_start_2019-12-01",
    "97015001": "overseas_97xxx",
    "97117001": "overseas_97xxx",
    "97118002": "overseas_97xxx",
    "97119001": "overseas_97xxx",
}

st_meta = pd.read_csv(STATIONS_PATH, dtype={"station_id": str})
st_meta["station_id"] = st_meta["station_id"].str.strip()
st_meta["latitude"] = pd.to_numeric(st_meta["latitude"], errors="coerce")
st_meta["longitude"] = pd.to_numeric(st_meta["longitude"], errors="coerce")
st_meta["altitude_m"] = pd.to_numeric(st_meta["altitude_m"], errors="coerce")
st_meta["eligible47"] = ~st_meta["station_id"].isin(EXCLUDED)
st_meta["has_coords"] = st_meta["latitude"].notna() & st_meta["longitude"].notna()
st_meta["dept"] = st_meta["station_id"].str[:2]

core_cols = ["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm", "lwd_frac"]
df = pd.read_parquet(PARQUET_PATH, columns=core_cols)
df["station_id"] = df["station_id"].astype(str).str.strip()
df["timestamp"] = pd.to_datetime(df["timestamp"])

n_raw_total = len(df)
df = df[~df["station_id"].isin(EXCLUDED)].copy()
df.sort_values(["station_id", "timestamp"], inplace=True)
df.reset_index(drop=True, inplace=True)

assert df.duplicated(["station_id", "timestamp"]).sum() == 0, "Duplicate (station_id, timestamp) পাওয়া গেছে!"
print(f"\nLoaded eligible47: {len(df):,} rows / {df['station_id'].nunique()} stations (from {n_raw_total:,} raw rows)")
print(f"Excluded raw columns (definitions Not verified): {UNCONFIRMED_COLS}")

# Keep raw copies ONLY for lightweight audit exports
temp_raw = df["temp_c"].to_numpy(copy=True)
rain_raw = df["rain_mm"].to_numpy(copy=True)
rh_raw = df["rh_pct"].to_numpy(copy=True)
lwd_raw = df["lwd_frac"].to_numpy(copy=True)

# ---------- 3. RANGE QC + MULTI-CHANNEL FAULT ROW (FLAG + NaN, NO CAP) ----------
df["flag_temp_range"] = (df["temp_c"].lt(-25.0) | df["temp_c"].gt(45.0)).fillna(False)
df["flag_rain_range"] = (df["rain_mm"].lt(0.0) | df["rain_mm"].gt(150.0)).fillna(False)
df["flag_rh_range"] = (df["rh_pct"].lt(0.0) | df["rh_pct"].gt(100.0)).fillna(False)
df["flag_lwd_range"] = (df["lwd_frac"].lt(0.0) | df["lwd_frac"].gt(1.0)).fillna(False)
df["flag_multichan_rain"] = df["rain_mm"].gt(150.0).fillna(False)  # e.g. 21106002 1993-05-28 07:00 (822.8 mm/h)

df.loc[df["flag_temp_range"], "temp_c"] = np.nan
df.loc[df["flag_rain_range"], "rain_mm"] = np.nan
df.loc[df["flag_rh_range"], "rh_pct"] = np.nan
df.loc[df["flag_lwd_range"], "lwd_frac"] = np.nan
# Corrupt multi-channel rows (extreme rain >150 mm/h) -> NaN all 4 vars
for c in ["temp_c", "rh_pct", "rain_mm", "lwd_frac"]:
    df.loc[df["flag_multichan_rain"], c] = np.nan

# ---------- 4. TEMP EPISODE AUDIT (±24h) + KNOWN FAULT SPANS + JUMP & RAIN CHECK ----------
# Export raw ±24h around every flag_temp_range hit for inspection
hit_rows = df.loc[df["flag_temp_range"], ["station_id", "timestamp"]].sort_values(["station_id", "timestamp"])
intervals = []
for sid, grp in hit_rows.groupby("station_id", sort=False):
    cur_s, cur_e = None, None
    for ts in grp["timestamp"]:
        s, e = ts - pd.Timedelta(hours=24), ts + pd.Timedelta(hours=24)
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            intervals.append((sid, cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_s is not None:
        intervals.append((sid, cur_s, cur_e))

in_pm24 = np.zeros(len(df), dtype=bool)
for sid, s, e in intervals:
    in_pm24 |= (df["station_id"].eq(sid) & df["timestamp"].between(s, e)).to_numpy()

ep_export = df.loc[in_pm24, ["station_id", "timestamp", "flag_temp_range"]].copy()
ep_export["temp_raw"] = temp_raw[in_pm24]
ep_export["rh_raw"] = rh_raw[in_pm24]
ep_export["rain_raw"] = rain_raw[in_pm24]
ep_export["lwd_raw"] = lwd_raw[in_pm24]
ep_export.to_csv(OUT_DIR / "qc_temp_episodes_pm24h.csv", index=False)

# Explicit multi-hour fault spans identified from qc_outliers_temp_rain.csv
KNOWN_TEMP_FAULT_SPANS = [
    ("51242002", "1994-04-01 00:00:00", "1994-04-05 12:00:00"),
    ("46084002", "2024-07-06 20:00:00", "2024-07-08 12:00:00"),
    ("68066002", "2022-04-17 20:00:00", "2022-04-18 22:00:00"),
    ("34237001", "2006-10-29 00:00:00", "2006-10-31 23:00:00"),
]
in_known_span = np.zeros(len(df), dtype=bool)
for sid, s, e in KNOWN_TEMP_FAULT_SPANS:
    in_known_span |= (
        df["station_id"].eq(sid)
        & df["timestamp"].between(pd.Timestamp(s), pd.Timestamp(e))
    ).to_numpy()

# Seasonal/diurnal plausibility guard ONLY inside ±24h of a range-flagged temp hit
month = df["timestamp"].dt.month
hour = df["timestamp"].dt.hour
is_warm_season = month.isin([4, 5, 6, 7, 8, 9])
is_night = hour.isin([21, 22, 23, 0, 1, 2, 3, 4, 5])
seasonal_implausible = (
    (is_warm_season & (df["temp_c"].lt(-5.0) | df["temp_c"].gt(42.0)))
    | ((~is_warm_season) & df["temp_c"].gt(35.0))
    | (is_night & df["temp_c"].gt(35.0))
).fillna(False).to_numpy()

df["flag_temp_episode"] = (in_known_span | (in_pm24 & seasonal_implausible)) & df["temp_c"].notna().to_numpy()
df.loc[df["flag_temp_episode"], "temp_c"] = np.nan

# 1-hour |Δtemp_c| > 15°C jump check (raw & post-QC; flag only, do not auto-delete)
same_st = df["station_id"].eq(df["station_id"].shift(1))
ts_diff_h = df["timestamp"].diff().dt.total_seconds().div(3600.0)
is_consec = (same_st & ts_diff_h.eq(1.0)).to_numpy()

prev_t_raw = np.roll(temp_raw, 1)
dt_raw = np.where(is_consec, np.abs(temp_raw - prev_t_raw), np.nan)
jump_raw_mask = np.nan_to_num(dt_raw, nan=0.0) > 15.0

t_post = df["temp_c"].to_numpy()
prev_t_post = np.roll(t_post, 1)
dt_post = np.where(is_consec, np.abs(t_post - prev_t_post), np.nan)
df["flag_temp_jump_gt15"] = np.nan_to_num(dt_post, nan=0.0) > 15.0

jumps_df = df.loc[df["flag_temp_jump_gt15"], ["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm", "lwd_frac"]].copy()
jumps_df["prev_temp_c"] = prev_t_post[df["flag_temp_jump_gt15"].to_numpy()]
jumps_df["abs_delta_t"] = dt_post[df["flag_temp_jump_gt15"].to_numpy()]
jumps_df.to_csv(OUT_DIR / "qc_temp_jumps_gt15_post.csv", index=False)

# rain_mm in (50, 150] repeat check (export ±2h context for audit)
rain_mid_mask = (df["rain_mm"].gt(50.0) & df["rain_mm"].le(150.0)).fillna(False).to_numpy()
rain_idx = np.where(rain_mid_mask)[0]
ctx_idx = np.unique(np.concatenate([np.clip(rain_idx + k, 0, len(df) - 1) for k in range(-2, 3)])) if len(rain_idx) else np.array([], dtype=int)
rain_chk = df.iloc[ctx_idx][["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm", "lwd_frac"]].copy()
rain_chk["is_gt50"] = rain_chk["rain_mm"].gt(50.0).fillna(False)
rain_chk["repeat_prev_eq"] = (
    rain_chk["station_id"].eq(rain_chk["station_id"].shift(1))
    & rain_chk["timestamp"].diff().dt.total_seconds().eq(3600)
    & rain_chk["rain_mm"].gt(50.0)
    & rain_chk["rain_mm"].eq(rain_chk["rain_mm"].shift(1))
).fillna(False)
rain_chk.to_csv(OUT_DIR / "qc_rain_50_to_150.csv", index=False)

print("\n=== TEMP / RAIN RANGE & EPISODE QC (eligible47) ===")
print(f"flag_temp_range      : {int(df['flag_temp_range'].sum()):,}")
print(f"flag_rain_range      : {int(df['flag_rain_range'].sum()):,}")
print(f"flag_multichan_rain  : {int(df['flag_multichan_rain'].sum()):,}")
print(f"flag_temp_episode    : {int(df['flag_temp_episode'].sum()):,} (added beyond static range)")
print(f"temp |ΔT|>15°C raw   : {int(jump_raw_mask.sum()):,} -> post-QC: {int(df['flag_temp_jump_gt15'].sum()):,}")
print(f"rain in (50, 150]    : {int(rain_mid_mask.sum()):,} (repeated identical prev-hour: {int(rain_chk['repeat_prev_eq'].sum())})")

# ---------- 5. STUCK-LWD RUN MASKING (WEATHER-CONDITIONED + UNCONDITIONAL) ----------
time_break = (~same_st) | ts_diff_h.ne(1.0)

def segment_runs(df_in, val_mask, extra_cols):
    run_break = time_break | val_mask.ne(val_mask.shift(1, fill_value=False))
    run_id = run_break.cumsum()
    sub = pd.DataFrame({
        "run_id": run_id[val_mask].to_numpy(),
        "station_id": df_in.loc[val_mask, "station_id"].to_numpy(),
        "ts": df_in.loc[val_mask, "timestamp"].to_numpy(),
    })
    agg_dict = {
        "station_id": ("station_id", "first"),
        "start_ts": ("ts", "min"),
        "end_ts": ("ts", "max"),
        "run_len_h": ("ts", "size"),
    }
    for name, ser in extra_cols.items():
        sub[name] = ser[val_mask].to_numpy()
        agg_dict[name] = (name, "sum")
    stats = sub.groupby("run_id", sort=False).agg(**agg_dict)
    return run_id, stats

s_rain_ge1 = df["rain_mm"].ge(1.0).fillna(False)
s_rh_ge95 = df["rh_pct"].ge(95.0).fillna(False)
s_dry = (df["rh_pct"].lt(70.0) & df["rain_mm"].eq(0.0)).fillna(False)

is_zero = df["lwd_frac"].eq(0.0).fillna(False)
rid0, z_stats = segment_runs(df, is_zero, {"n_rain_ge1": s_rain_ge1, "n_rh_ge95": s_rh_ge95})
z_uncond = z_stats["run_len_h"] >= 720
z_wx = (z_stats["run_len_h"] >= 168) & ((z_stats["n_rain_ge1"] >= 1) | (z_stats["n_rh_ge95"] >= 12))
z_bad = z_stats[z_uncond | z_wx].copy()
z_bad["lwd_val"] = 0.0
z_bad["reason"] = np.where(z_uncond[z_bad.index] & z_wx[z_bad.index], "uncond720+wx168",
                  np.where(z_uncond[z_bad.index], "uncond_ge720h", "wx_ge168h"))

is_one = df["lwd_frac"].eq(1.0).fillna(False)
rid1, o_stats = segment_runs(df, is_one, {"n_dry": s_dry})
o_uncond = o_stats["run_len_h"] >= 240
o_wx = (o_stats["run_len_h"] >= 72) & (o_stats["n_dry"] >= 6)
o_bad = o_stats[o_uncond | o_wx].copy()
o_bad["lwd_val"] = 1.0
o_bad["reason"] = np.where(o_uncond[o_bad.index] & o_wx[o_bad.index], "uncond240+dry72",
                  np.where(o_uncond[o_bad.index], "uncond_ge240h", "dry_ge72h"))
n_one_168_239 = int(((o_stats["run_len_h"] >= 168) & (o_stats["run_len_h"] < 240) & (~o_wx)).sum())

df["flag_lwd_stuck0"] = is_zero & rid0.isin(z_bad.index)
df["flag_lwd_stuck1"] = is_one & rid1.isin(o_bad.index)
df.loc[df["flag_lwd_stuck0"] | df["flag_lwd_stuck1"], "lwd_frac"] = np.nan

# Save masked run log
stuck_log = pd.concat([
    z_bad.reset_index(drop=True)[["station_id", "lwd_val", "start_ts", "end_ts", "run_len_h", "reason", "n_rain_ge1", "n_rh_ge95"]],
    o_bad.reset_index(drop=True)[["station_id", "lwd_val", "start_ts", "end_ts", "run_len_h", "reason", "n_dry"]],
], ignore_index=True).sort_values(["station_id", "start_ts"])
stuck_log.to_csv(OUT_DIR / "qc_lwd_stuck_runs.csv", index=False)

# Mid-value stuck audit (0 < lwd < 1, >=12h, log only)
is_mid = (df["lwd_frac"].gt(0.0) & df["lwd_frac"].lt(1.0)).fillna(False)
mid_break = time_break | (~is_mid) | df["lwd_frac"].ne(df["lwd_frac"].shift(1))
mid_id = mid_break.cumsum()
mid_lens = mid_id[is_mid].value_counts()
n_mid_ge12 = int((mid_lens >= 12).sum())

print("\n=== STUCK-LWD MASKING ===")
print(f"Stuck-0 runs masked : {len(z_bad):,} | hours masked: {int(df['flag_lwd_stuck0'].sum()):,}")
print(f"Stuck-1 runs masked : {len(o_bad):,} | hours masked: {int(df['flag_lwd_stuck1'].sum()):,}")
print(f"Sensitivity note    : {n_one_168_239} unmasked stuck-1 runs with 168–239h & <6 dry hours")
print(f"Mid-val stuck >=12h : {n_mid_ge12} runs (logged only, not masked)")

# ---------- 6. HARD QC ASSERTIONS & SAVE CLEAN PARQUET ----------
assert df.loc[df["flag_temp_range"] | df["flag_temp_episode"] | df["flag_multichan_rain"], "temp_c"].isna().all()
assert df.loc[df["flag_rain_range"] | df["flag_multichan_rain"], "rain_mm"].isna().all()
assert df.loc[df["flag_rh_range"] | df["flag_multichan_rain"], "rh_pct"].isna().all()
assert df.loc[df["flag_lwd_range"] | df["flag_multichan_rain"] | df["flag_lwd_stuck0"] | df["flag_lwd_stuck1"], "lwd_frac"].isna().all()

CLEAN_PATH = OUT_DIR / "agroclim_clean_elig47.parquet"
df.to_parquet(CLEAN_PATH, engine="pyarrow", compression="zstd", index=False)
print(f"\nSaved clean parquet : {CLEAN_PATH} ({CLEAN_PATH.stat().st_size / 1e6:.1f} MB)")

# ---------- 7. POST-QC RE-AUDIT PER STATION ----------
def max_run_len_clean(val_bool, tb):
    rb = tb | val_bool.ne(val_bool.shift(1, fill_value=False))
    rid = rb.cumsum()
    vc = rid[val_bool].value_counts()
    return int(vc.max()) if len(vc) else 0

audit_rows = []
for sid, g in df.groupby("station_id", sort=True):
    g_raw_miss = np.isnan(lwd_raw[g.index.to_numpy()]).mean() * 100.0
    lwd_miss_clean = g["lwd_frac"].isna().mean() * 100.0
    tb_g = g["timestamp"].diff().dt.total_seconds().div(3600.0).ne(1.0)
    max0 = max_run_len_clean(g["lwd_frac"].eq(0.0).fillna(False), tb_g)
    max1 = max_run_len_clean(g["lwd_frac"].eq(1.0).fillna(False), tb_g)

    r1 = g["rain_mm"].ge(1.0).fillna(False) & g["lwd_frac"].notna()
    n_r1 = int(r1.sum())
    p_dry_r1 = float((g.loc[r1, "lwd_frac"].eq(0.0).mean() * 100.0)) if n_r1 > 0 else np.nan

    rh98 = g["rh_pct"].ge(98.0).fillna(False) & g["lwd_frac"].notna()
    p_dry_rh98 = float((g.loc[rh98, "lwd_frac"].eq(0.0).mean() * 100.0)) if rh98.sum() > 0 else np.nan

    audit_rows.append({
        "station_id": sid,
        "start_year": int(g["timestamp"].iloc[0].year),
        "rows": len(g),
        "lwd_miss_raw_pct": round(g_raw_miss, 2),
        "lwd_miss_clean_pct": round(lwd_miss_clean, 2),
        "pct_masked_stuck0": round(g["flag_lwd_stuck0"].mean() * 100.0, 2),
        "pct_masked_stuck1": round(g["flag_lwd_stuck1"].mean() * 100.0, 2),
        "max_stuck_0h_clean": max0,
        "max_stuck_1h_clean": max1,
        "n_rain_ge1_valid": n_r1,
        "p_lwd0_rain_ge1_clean": round(p_dry_r1, 2) if np.isfinite(p_dry_r1) else np.nan,
        "p_lwd0_rh_ge98_clean": round(p_dry_rh98, 2) if np.isfinite(p_dry_rh98) else np.nan,
        "chronic_dry_bias_gt20": bool(np.isfinite(p_dry_r1) and p_dry_r1 >= 20.0),
    })

st_audit_clean = pd.DataFrame(audit_rows)
st_audit_clean.to_csv(OUT_DIR / "station_lwd_audit_clean.csv", index=False)

print("\n=== POST-QC DRY-BIAS STATIONS (P(lwd==0 | rain>=1.0) >= 20%) ===")
dry_st = st_audit_clean[st_audit_clean["chronic_dry_bias_gt20"]].sort_values("p_lwd0_rain_ge1_clean", ascending=False)
print(dry_st[["station_id", "lwd_miss_clean_pct", "pct_masked_stuck0", "pct_masked_stuck1",
              "max_stuck_0h_clean", "max_stuck_1h_clean", "p_lwd0_rain_ge1_clean"]].to_string(index=False))

# ---------- 8. NOON-TO-NOON 144h WINDOW SURVIVAL (POST-QC) ----------
ANCHOR = pd.Timestamp("1993-01-01 12:00:00")
MAX_TS = pd.Timestamp("2025-12-31 23:00:00")
N_HOURS = int(((MAX_TS - ANCHOR).total_seconds() // 3600) + 1)
WIN_STARTS = np.arange(0, N_HOURS - 143, 168)
WIN_START_TS = ANCHOR + pd.to_timedelta(WIN_STARTS, unit="h")
WIN_END_TS = WIN_START_TS + pd.Timedelta(hours=143)

IS_TRAIN = (WIN_END_TS.year <= 2019)
IS_VALID = (WIN_START_TS.year >= 2020) & (WIN_END_TS.year <= 2022)
IS_TEST = (WIN_START_TS.year >= 2023)
IS_CROSS = ~(IS_TRAIN | IS_VALID | IS_TEST)
IS_APR_SEP = WIN_START_TS.month.isin([4, 5, 6, 7, 8, 9]) & WIN_END_TS.month.isin([4, 5, 6, 7, 8, 9])

def max_false_run(row_bool):
    if row_bool.all():
        return 0
    padded = np.concatenate(([True], row_bool, [True]))
    d = np.diff(padded.astype(np.int8))
    starts = np.where(d == -1)[0]
    ends = np.where(d == 1)[0]
    return int((ends - starts).max()) if len(starts) else 0

def eval_windows(valid_1d):
    ok = np.zeros(len(WIN_STARTS), dtype=bool)
    for i, s in enumerate(WIN_STARTS):
        w = valid_1d[s:s + 144]
        cnt = int(w.sum())
        if cnt >= 137 and max_false_run(w) <= 3:
            ok[i] = True
    return ok

win_rows = []
fault_surviving_hits = 0
for sid, g in df.groupby("station_id", sort=True):
    h_idx = ((g["timestamp"] - ANCHOR).dt.total_seconds() // 3600).astype(np.int64).to_numpy()
    keep = (h_idx >= 0) & (h_idx < N_HOURS)
    h_idx = h_idx[keep]
    sub = g.iloc[keep]

    v_trr = np.zeros(N_HOURS, dtype=bool)
    v_all = np.zeros(N_HOURS, dtype=bool)
    trr_ok = (sub["temp_c"].notna() & sub["rh_pct"].notna() & sub["rain_mm"].notna()).to_numpy()
    all_ok = trr_ok & sub["lwd_frac"].notna().to_numpy()
    v_trr[h_idx] = trr_ok
    v_all[h_idx] = all_ok

    ok_trr = eval_windows(v_trr)
    ok_all = eval_windows(v_all)

    # Check if ANY known fault span still has non-NaN temp inside surviving clean windows
    for f_sid, fs, fe in KNOWN_TEMP_FAULT_SPANS:
        if f_sid == sid:
            f_mask = sub["timestamp"].between(pd.Timestamp(fs), pd.Timestamp(fe)) & sub["temp_c"].notna()
            if f_mask.any():
                fault_surviving_hits += int(f_mask.sum())

    win_rows.append({
        "station_id": sid,
        "total_trr_only": int(ok_trr.sum()),
        "total_clean": int(ok_all.sum()),
        "train_all": int((ok_all & IS_TRAIN).sum()),
        "train_apr_sep": int((ok_all & IS_TRAIN & IS_APR_SEP).sum()),
        "valid_all": int((ok_all & IS_VALID).sum()),
        "valid_apr_sep": int((ok_all & IS_VALID & IS_APR_SEP).sum()),
        "test_all": int((ok_all & IS_TEST).sum()),
        "test_apr_sep": int((ok_all & IS_TEST & IS_APR_SEP).sum()),
        "cross_boundary_all": int((ok_all & IS_CROSS).sum()),
        "cross_boundary_apr_sep": int((ok_all & IS_CROSS & IS_APR_SEP).sum()),
    })

win_df = pd.DataFrame(win_rows)
win_df.to_csv(OUT_DIR / "window_survival_clean.csv", index=False)

assert fault_surviving_hits == 0, f"Known fault span-এ {fault_surviving_hits}টি non-NaN temp বেঁচে আছে!"

no_dry_ids = set(st_audit_clean.loc[~st_audit_clean["chronic_dry_bias_gt20"], "station_id"])
win_nodry = win_df[win_df["station_id"].isin(no_dry_ids)]

print("\n=== WINDOW SURVIVAL (POST STUCK-LWD MASKING, eligible47) ===")
for label, d_sub in [("eligible47", win_df), (f"excl_chronic_drybias({len(no_dry_ids)})", win_nodry)]:
    print(f"\n[{label}] TRR-only={d_sub['total_trr_only'].sum():,} | Clean={d_sub['total_clean'].sum():,}")
    print(f"  Train (<=2019) : all={d_sub['train_all'].sum():,} | apr_sep={d_sub['train_apr_sep'].sum():,}")
    print(f"  Valid (2020-22): all={d_sub['valid_all'].sum():,} | apr_sep={d_sub['valid_apr_sep'].sum():,}")
    print(f"  Test  (2023-25): all={d_sub['test_all'].sum():,} | apr_sep={d_sub['test_apr_sep'].sum():,}")
    print(f"  Cross-boundary : all={d_sub['cross_boundary_all'].sum():,} | apr_sep={d_sub['cross_boundary_apr_sep'].sum():,}")

# ---------- 9. CONNECTED-COMPONENT GROUPING (<40 km + BLANK-COORD DEPT) & SPLIT PROPOSAL ----------
elig_meta = st_meta[st_meta["eligible47"]].merge(st_audit_clean, on="station_id", how="left").merge(win_df, on="station_id", how="left").reset_index(drop=True)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

ids = elig_meta["station_id"].tolist()
n_st = len(ids)
dist_mat = np.full((n_st, n_st), np.nan)
for i in range(n_st):
    if not elig_meta.loc[i, "has_coords"]:
        continue
    for j in range(i + 1, n_st):
        if not elig_meta.loc[j, "has_coords"]:
            continue
        d = haversine_km(elig_meta.loc[i, "latitude"], elig_meta.loc[i, "longitude"],
                         elig_meta.loc[j, "latitude"], elig_meta.loc[j, "longitude"])
        dist_mat[i, j] = dist_mat[j, i] = d

def build_components(km_thresh):
    parent = list(range(n_st))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for i in range(n_st):
        for j in range(i + 1, n_st):
            d = dist_mat[i, j]
            if np.isfinite(d) and d < km_thresh:
                union(i, j)
            elif (not elig_meta.loc[i, "has_coords"] or not elig_meta.loc[j, "has_coords"]) and (elig_meta.loc[i, "dept"] == elig_meta.loc[j, "dept"]):
                union(i, j)
    groups = {}
    for i in range(n_st):
        groups.setdefault(find(i), []).append(i)
    rows = []
    for k, idxs in enumerate(sorted(groups.values(), key=lambda x: (-len(x), ids[x[0]]))):
        g_df = elig_meta.iloc[idxs]
        rows.append({
            "comp_id": f"C{k+1:02d}",
            "n_stations": len(idxs),
            "stations": ",".join(sorted(g_df["station_id"].tolist())),
            "has_blank_coord": bool((~g_df["has_coords"]).any()),
            "min_start_year": int(g_df["start_year"].min()),
            "max_start_year": int(g_df["start_year"].max()),
            "mean_lat": round(float(g_df["latitude"].mean()), 3) if g_df["has_coords"].any() else np.nan,
            "max_p_lwd0_rain_ge1": round(float(g_df["p_lwd0_rain_ge1_clean"].max()), 2),
            "sum_train_apr_sep": int(g_df["train_apr_sep"].sum()),
            "min_train_apr_sep": int(g_df["train_apr_sep"].min()),
            "sum_valid_apr_sep": int(g_df["valid_apr_sep"].sum()),
            "sum_test_apr_sep": int(g_df["test_apr_sep"].sum()),
            "contains_med_or_11170004": bool(any(s in {"30034004", "13103002", "11170004"} for s in g_df["station_id"])),
        })
    return pd.DataFrame(rows)

comp40 = build_components(40.0)
comp50 = build_components(50.0)
comp40.to_csv(OUT_DIR / "spatial_components_40km.csv", index=False)
comp50.to_csv(OUT_DIR / "spatial_components_50km.csv", index=False)

print("\n=== CONNECTED COMPONENTS (<40 km + blank-coord same-dept) ===")
print(comp40[comp40["n_stations"] > 1].to_string(index=False))
print(f"Total components (<40 km): {len(comp40)} | (<50 km): {len(comp50)}")

# Deterministic proposed split: keep G_Med, 11170004, and blank-coord comps in TRAIN
elig_mask_eval = (
    (~comp40["has_blank_coord"])
    & (~comp40["contains_med_or_11170004"])
    & (comp40["max_p_lwd0_rain_ge1"] < 20.0)
    & (comp40["min_start_year"] <= 2005)
    & ((comp40["sum_train_apr_sep"] / comp40["n_stations"]) >= 250)
)
cands = comp40[elig_mask_eval].sort_values("mean_lat").reset_index(drop=True)

split_map = {c: "train" for c in comp40["comp_id"]}
v_cnt, t_cnt = 0, 0
# Interleave South->North across candidate components, target ~7 valid / ~7 test stations
for idx, r in cands.iterrows():
    if v_cnt >= 7 and t_cnt >= 7:
        break
    cid, ns = r["comp_id"], int(r["n_stations"])
    # Alternate assigning to the smaller bucket (within target cap 8)
    if v_cnt <= t_cnt and v_cnt + ns <= 8:
        split_map[cid] = "valid"
        v_cnt += ns
    elif t_cnt + ns <= 8:
        split_map[cid] = "test"
        t_cnt += ns
    elif v_cnt + ns <= 8:
        split_map[cid] = "valid"
        v_cnt += ns

st_to_split = {}
st_to_comp = {}
for _, r in comp40.iterrows():
    for s in r["stations"].split(","):
        st_to_split[s] = split_map[r["comp_id"]]
        st_to_comp[s] = r["comp_id"]

elig_meta["comp40_id"] = elig_meta["station_id"].map(st_to_comp)
elig_meta["spatial_split_proposed"] = elig_meta["station_id"].map(st_to_split)
elig_meta[["station_id", "city", "latitude", "longitude", "dept", "comp40_id",
           "spatial_split_proposed", "start_year", "lwd_miss_clean_pct",
           "p_lwd0_rain_ge1_clean", "train_apr_sep", "valid_apr_sep", "test_apr_sep"]].to_csv(
    OUT_DIR / "spatial_split_proposed.csv", index=False
)

# Minimum pairwise distance check across splits (for stations with known coordinates)
def min_cross_dist(sp_a, sp_b):
    idx_a = np.where((elig_meta["spatial_split_proposed"] == sp_a) & elig_meta["has_coords"])[0]
    idx_b = np.where((elig_meta["spatial_split_proposed"] == sp_b) & elig_meta["has_coords"])[0]
    if len(idx_a) == 0 or len(idx_b) == 0:
        return np.nan
    sub_d = dist_mat[np.ix_(idx_a, idx_b)]
    return float(np.nanmin(sub_d))

print("\n=== PROPOSED SPATIAL SPLIT SUMMARY (REVIEW BEFORE LOCKING) ===")
print(f"Candidate clean comps meeting strict criteria: {len(cands)} ({int(cands['n_stations'].sum())} stations)")
print(elig_meta.groupby("spatial_split_proposed").agg(
    n_stations=("station_id", "count"),
    train_apr_sep=("train_apr_sep", "sum"),
    valid_apr_sep=("valid_apr_sep", "sum"),
    test_apr_sep=("test_apr_sep", "sum"),
    max_drybias=("p_lwd0_rain_ge1_clean", "max"),
).to_string())
print(f"\nMin known-coord distance (km): train-valid={min_cross_dist('train','valid'):.2f} | "
      f"train-test={min_cross_dist('train','test'):.2f} | valid-test={min_cross_dist('valid','test'):.2f}")
if v_cnt < 6 or t_cnt < 6:
    print("WARNING: strict threshold-এ <6 স্টেশন পড়েছে — candidate threshold রিভিউ করা দরকার।")

# Save JSON metadata summary (documents Not verified items transparently)
summary = {
    "raw_rows": int(n_raw_total),
    "eligible47_rows": int(len(df)),
    "excluded_stations": EXCLUDED,
    "excluded_unconfirmed_columns": UNCONFIRMED_COLS,
    "timezone_convention_status": "Not verified (dictionary variables_brutes_et_elaborees.csv unavailable)",
    "qc_counts": {
        "flag_temp_range": int(df["flag_temp_range"].sum()),
        "flag_rain_range": int(df["flag_rain_range"].sum()),
        "flag_multichan_rain": int(df["flag_multichan_rain"].sum()),
        "flag_temp_episode": int(df["flag_temp_episode"].sum()),
        "temp_jump_gt15_raw": int(jump_raw_mask.sum()),
        "temp_jump_gt15_post": int(df["flag_temp_jump_gt15"].sum()),
        "rain_50_to_150": int(rain_mid_mask.sum()),
        "lwd_stuck0_runs": int(len(z_bad)),
        "lwd_stuck0_hours": int(df["flag_lwd_stuck0"].sum()),
        "lwd_stuck1_runs": int(len(o_bad)),
        "lwd_stuck1_hours": int(df["flag_lwd_stuck1"].sum()),
        "lwd_stuck1_168_239_unmasked_runs": n_one_168_239,
    },
    "window_survival_eligible47": {
        "total_trr_only": int(win_df["total_trr_only"].sum()),
        "total_clean": int(win_df["total_clean"].sum()),
        "train_all": int(win_df["train_all"].sum()),
        "train_apr_sep": int(win_df["train_apr_sep"].sum()),
        "valid_all": int(win_df["valid_all"].sum()),
        "valid_apr_sep": int(win_df["valid_apr_sep"].sum()),
        "test_all": int(win_df["test_all"].sum()),
        "test_apr_sep": int(win_df["test_apr_sep"].sum()),
        "cross_boundary_all": int(win_df["cross_boundary_all"].sum()),
        "cross_boundary_apr_sep": int(win_df["cross_boundary_apr_sep"].sum()),
    },
    "spatial_min_km": {
        "train_valid": round(min_cross_dist("train", "valid"), 2),
        "train_test": round(min_cross_dist("train", "test"), 2),
        "valid_test": round(min_cross_dist("valid", "test"), 2),
    },
}
with open(OUT_DIR / "cleaning_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nDONE. Outputs saved to:", OUT_DIR)

"""
# `Colab Script (Step 2): Patch Temp Spikes → 144h Noon-to-Noon SimCast BU → Balanced Spatial Split`
"""

import os
import itertools
import numpy as np
import pandas as pd

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

BASE_DIR = "/content/drive/MyDrive/2nd Phase PLB Workspace"
CLEAN_DIR = os.path.join(BASE_DIR, "clean_outputs", "agroclim_clean")
IN_PARQUET = os.path.join(CLEAN_DIR, "agroclim_clean_elig47.parquet")
IN_SPLIT_PREV = os.path.join(CLEAN_DIR, "spatial_split_proposed.csv")
IN_AUDIT = os.path.join(CLEAN_DIR, "station_lwd_audit_clean.csv")

OUT_PARQUET_V2 = os.path.join(CLEAN_DIR, "agroclim_clean_elig47_v2.parquet")
OUT_WINDOWS = os.path.join(CLEAN_DIR, "agroclim_windows_144h_simcast_v2.parquet")

df = pd.read_parquet(IN_PARQUET)
df["station_id"] = df["station_id"].astype(str)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

# =============================================================================
# 1. SURGICAL INSIDE-RANGE TEMP SPIKE PATCH (PRESERVES THUNDERSTORM OUTFLOWS)
# =============================================================================
# Rule A: 1-hour V-spike reversal (|T - T_prev| > 15 AND |T - T_next| > 15, same sign)
# Rule B: Dry local outlier (|T - median(t-6..t-1, t+1..t+6)| > 15 AND rain < 1.0 mm/h)
#         Requires >= 6 valid contiguous neighbors; does NOT mask normal recovery hours.

spike_mask = np.zeros(len(df), dtype=bool)
spike_reason = np.full(len(df), "", dtype=object)

for sid, idx in df.groupby("station_id", sort=False).indices.items():
    sub_ts = df["timestamp"].values[idx]
    t = df["temp_c"].values[idx].astype(np.float64)
    r = df["rain_mm"].values[idx].astype(np.float64)
    n = len(t)

    # Contiguous 1-hour check
    dt_prev = np.zeros(n, dtype=bool)
    dt_next = np.zeros(n, dtype=bool)
    if n > 1:
        diffs = (sub_ts[1:] - sub_ts[:-1]) == np.timedelta64(1, "h")
        dt_prev[1:] = diffs
        dt_next[:-1] = diffs

    t_prev = np.empty(n); t_prev[0] = np.nan; t_prev[1:] = t[:-1]
    t_next = np.empty(n); t_next[-1] = np.nan; t_next[:-1] = t[1:]

    d_prev = t - t_prev
    d_next = t - t_next

    rule_a = (
        dt_prev & dt_next &
        np.isfinite(d_prev) & np.isfinite(d_next) &
        (np.abs(d_prev) > 15.0) & (np.abs(d_next) > 15.0) &
        ((d_prev * d_next) > 0.0)
    )

    # Only evaluate Rule B around candidate jumps (fast)
    cand_pos = np.where(
        (dt_prev & np.isfinite(d_prev) & (np.abs(d_prev) > 15.0)) |
        (dt_next & np.isfinite(d_next) & (np.abs(d_next) > 15.0))
    )[0]

    # Expand +/- 2 hours around any |dT|>15 jump to catch 2-hour bursts
    eval_set = set()
    for p in cand_pos:
        for k in range(max(0, p - 2), min(n, p + 3)):
            eval_set.add(k)

    rule_b = np.zeros(n, dtype=bool)
    for p in sorted(eval_set):
        if not np.isfinite(t[p]):
            continue
        rain_p = 0.0 if np.isnan(r[p]) else r[p]
        if rain_p >= 1.0:
            continue
        lo = max(0, p - 6)
        hi = min(n, p + 7)
        # Keep neighbors within +/- 6 actual hours excluding p itself
        ts_p = sub_ts[p]
        nb_vals = []
        for q in range(lo, hi):
            if q == p or not np.isfinite(t[q]):
                continue
            dh = abs((sub_ts[q] - ts_p) / np.timedelta64(1, "h"))
            if 1.0 <= dh <= 6.0:
                nb_vals.append(t[q])
        if len(nb_vals) >= 6:
            med = np.median(nb_vals)
            if abs(t[p] - med) > 15.0:
                rule_b[p] = True

    loc_mask = rule_a | rule_b
    if loc_mask.any():
        spike_mask[idx[loc_mask]] = True
        for p in np.where(loc_mask)[0]:
            if rule_a[p] and rule_b[p]:
                spike_reason[idx[p]] = "V_spike+dry_local_med"
            elif rule_a[p]:
                spike_reason[idx[p]] = "V_spike"
            else:
                spike_reason[idx[p]] = "dry_local_med_gt15"

patched_log = df.loc[spike_mask, ["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm", "lwd_frac"]].copy()
patched_log["patch_reason"] = spike_reason[spike_mask]
patched_log.to_csv(os.path.join(CLEAN_DIR, "qc_temp_spikes_patched.csv"), index=False)

df.loc[spike_mask, "temp_c"] = np.nan

# Audit remaining |ΔT| > 15°C post-patch
rem_jumps = []
for sid, grp in df.groupby("station_id", sort=False):
    dt1 = grp["timestamp"].diff() == pd.Timedelta(hours=1)
    dT = grp["temp_c"].diff().abs()
    m = dt1 & (dT > 15.0)
    if m.any():
        tmp = grp.loc[m, ["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm", "lwd_frac"]].copy()
        tmp["prev_temp_c"] = grp["temp_c"].shift(1).loc[m]
        tmp["abs_delta_t"] = dT.loc[m]
        rem_jumps.append(tmp)

rem_df = pd.concat(rem_jumps, ignore_index=True) if rem_jumps else pd.DataFrame()
rem_df.to_csv(os.path.join(CLEAN_DIR, "qc_temp_jumps_gt15_post_v2.csv"), index=False)

print("=== STEP 2.1: SURGICAL TEMP SPIKE PATCH ===")
print(f"Spikes masked -> NaN        : {int(spike_mask.sum())}")
print(f"Remaining |ΔT|>15°C rows    : {len(rem_df)}")
if len(rem_df):
    print(rem_df.to_string(index=False))

df.to_parquet(OUT_PARQUET_V2, index=False)
print(f"Saved v2 clean parquet      : {OUT_PARQUET_V2}")

# =============================================================================
# 2. CANONICAL SIMCAST BU (MS & S), WALLIN SV, HUTTON + 13:00-12:00 WINDOWS
# =============================================================================
def simcast_bu_daily_ms(wet_hours: int, mean_temp: float) -> int:
    """
    Canonical SimCast Blight Units for Moderately Susceptible (MS) cultivar.
    Fry et al. (1983) / Grunwald et al. (2002), Plant Disease 86:1163-1168, Table 2.
    """
    if wet_hours <= 6 or np.isnan(mean_temp):
        return 0
    t = int(np.floor(mean_temp + 0.5))
    if t < 3 or t > 27:
        return 0
    if 23 <= t <= 27:
        if wet_hours <= 9:  return 0
        if wet_hours <= 18: return 1
        return 2
    if 13 <= t <= 22:
        if wet_hours == 7:  return 1
        if wet_hours == 8:  return 2
        if wet_hours == 9:  return 3
        if wet_hours == 10: return 4
        if wet_hours <= 12: return 5
        return 6
    if 8 <= t <= 12:
        if wet_hours <= 9:  return 1
        if wet_hours <= 12: return 2
        if wet_hours <= 15: return 3
        if wet_hours <= 18: return 4
        return 5
    # 3 <= t <= 7
    return 0 if wet_hours <= 12 else 1

def simcast_bu_daily_s(wet_hours: int, mean_temp: float) -> int:
    """Canonical SimCast BU for Susceptible (S) cultivar (sensitivity check)."""
    if wet_hours <= 6 or np.isnan(mean_temp):
        return 0
    t = int(np.floor(mean_temp + 0.5))
    if t < 3 or t > 27:
        return 0
    if 23 <= t <= 27:
        if wet_hours <= 9:  return 1
        if wet_hours <= 12: return 2
        if wet_hours <= 15: return 3
        if wet_hours <= 18: return 4
        return 5
    if 13 <= t <= 22:
        if wet_hours <= 9:  return 5
        if wet_hours <= 12: return 6
        return 7
    if 8 <= t <= 12:
        if wet_hours == 7:  return 1
        if wet_hours <= 9:  return 2
        if wet_hours == 10: return 3
        if wet_hours <= 12: return 4
        if wet_hours <= 15: return 5
        return 6
    # 3 <= t <= 7
    if wet_hours <= 9:  return 0
    if wet_hours <= 12: return 1
    if wet_hours <= 15: return 2
    if wet_hours <= 18: return 3
    return 4

def wallin_sv_daily(wet_hours: int, mean_temp: float) -> int:
    """Blitecast / Wallin (1962) Severity Value (SV) per 24-h wet spell."""
    if wet_hours < 10 or np.isnan(mean_temp):
        return 0
    if 7.2 <= mean_temp <= 11.6:
        if wet_hours <= 15: return 0
        if wet_hours <= 18: return 1
        if wet_hours <= 21: return 2
        if wet_hours <= 24: return 3
        return 4
    elif 11.6 < mean_temp <= 15.0:
        if wet_hours <= 12: return 0
        if wet_hours <= 15: return 1
        if wet_hours <= 18: return 2
        if wet_hours <= 21: return 3
        return 4
    elif 15.0 < mean_temp <= 26.6:
        if wet_hours <= 12: return 1
        if wet_hours <= 15: return 2
        if wet_hours <= 18: return 3
        return 4
    return 0

def daily_spells_metrics(wet_24: np.ndarray, temp_24: np.ndarray):
    """
    Evaluate all contiguous wet runs in a 24-h block (13:00-12:00).
    Returns max BU (MS), max BU (S), max Wallin SV, longest wet run, total wet hours.
    """
    best_ms = 0
    best_s = 0
    best_sv = 0
    longest = 0
    total_wet = int(wet_24.sum())
    if total_wet == 0:
        return 0, 0, 0, 0, 0

    cur = 0
    start = 0
    for i in range(25):
        is_w = bool(wet_24[i]) if i < 24 else False
        if is_w:
            if cur == 0:
                start = i
            cur += 1
        elif cur > 0:
            if cur > longest:
                longest = cur
            if cur >= 7:
                mt = float(np.nanmean(temp_24[start:i]))
                bu_ms = simcast_bu_daily_ms(cur, mt)
                bu_s  = simcast_bu_daily_s(cur, mt)
                sv    = wallin_sv_daily(cur, mt)
                if bu_ms > best_ms: best_ms = bu_ms
                if bu_s  > best_s:  best_s  = bu_s
                if sv    > best_sv: best_sv = sv
            cur = 0
    return best_ms, best_s, best_sv, longest, total_wet

def max_nan_run(arr: np.ndarray) -> int:
    isn = np.isnan(arr)
    if not isn.any():
        return 0
    best = cur = 0
    for v in isn:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best

def interp_short_gaps(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate internal/edge gaps <= 3h inside an already-valid 144h window."""
    if not np.isnan(arr).any():
        return arr
    return pd.Series(arr).interpolate(method="linear", limit=3, limit_direction="both").to_numpy()

def calc_dpd(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh_c = np.clip(rh_pct, 1.0, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh_c / 100.0) + (a * temp_c) / (b + temp_c)
    td = (b * gamma) / (a - gamma)
    return temp_c - td

def assign_stratum(bu: int) -> str:
    if bu <= 4:
        return "Low"
    elif bu <= 14:
        return "Moderate"
    return "High"

# Global noon-to-noon weekly grid anchored at 1993-01-01 13:00:00 (step = 168h)
ANCHOR = np.datetime64("1993-01-01T13:00:00")
STEP_H = 168
WIN_H = 144

records = []
for sid, grp in df.groupby("station_id", sort=False):
    ts = grp["timestamp"].values
    t_arr = grp["temp_c"].values.astype(np.float64)
    rh_arr = grp["rh_pct"].values.astype(np.float64)
    rn_arr = grp["rain_mm"].values.astype(np.float64)
    lw_arr = grp["lwd_frac"].values.astype(np.float64)

    # Map timestamps to integer hours from anchor for O(1) slice lookup
    hrs = ((ts - ANCHOR) / np.timedelta64(1, "h")).astype(np.int64)
    if len(hrs) == 0:
        continue
    h_min, h_max = int(hrs[0]), int(hrs[-1])
    # First weekly anchor >= h_min
    first_w = ((h_min + STEP_H - 1) // STEP_H) * STEP_H if h_min > 0 else 0

    # Fast dense indexing onto station's hourly span
    span = h_max - h_min + 1
    dense_t  = np.full(span, np.nan, dtype=np.float64)
    dense_rh = np.full(span, np.nan, dtype=np.float64)
    dense_rn = np.full(span, np.nan, dtype=np.float64)
    dense_lw = np.full(span, np.nan, dtype=np.float64)
    offs = hrs - h_min
    dense_t[offs]  = t_arr
    dense_rh[offs] = rh_arr
    dense_rn[offs] = rn_arr
    dense_lw[offs] = lw_arr

    for w_start_h in range(first_w, h_max - WIN_H + 2, STEP_H):
        i0 = w_start_h - h_min
        i1 = i0 + WIN_H
        if i0 < 0 or i1 > span:
            continue

        wt  = dense_t[i0:i1]
        wrh = dense_rh[i0:i1]
        wrn = dense_rn[i0:i1]
        wlw = dense_lw[i0:i1]

        # Strict QC validity: >=137/144 valid AND max gap <= 3h for all 4 core vars
        if (
            np.isnan(wt).sum()  > 7 or max_nan_run(wt)  > 3 or
            np.isnan(wrh).sum() > 7 or max_nan_run(wrh) > 3 or
            np.isnan(wrn).sum() > 7 or max_nan_run(wrn) > 3 or
            np.isnan(wlw).sum() > 7 or max_nan_run(wlw) > 3
        ):
            continue

        # Short-gap interpolation (<=3h) for wet-spell continuity + raw no-interp sensitivity
        wt_i  = interp_short_gaps(wt)
        wrh_i = interp_short_gaps(wrh)
        wlw_i = interp_short_gaps(wlw)
        wrn_0 = np.where(np.isnan(wrn), 0.0, wrn)
        wdpd  = calc_dpd(wt_i, wrh_i)

        wet_lwd_interp = (wlw_i >= 0.5)
        wet_lwd_raw    = (~np.isnan(wlw)) & (wlw >= 0.5)
        wet_rh90       = (wrh_i >= 90.0)
        wet_dpd20_rn05 = (wdpd <= 2.0) | (wrn_0 >= 0.5)

        bu_ms = bu_s = sv_tot = wet_hrs_tot = 0
        bu_ms_raw = 0
        bu_ms_rh90 = 0
        bu_ms_dpd = 0
        hutton_days = []

        for d in range(6):
            s, e = d * 24, (d + 1) * 24
            ms_d, s_d, sv_d, _, wh_d = daily_spells_metrics(wet_lwd_interp[s:e], wt_i[s:e])
            bu_ms += ms_d
            bu_s  += s_d
            sv_tot += sv_d
            wet_hrs_tot += wh_d

            bu_ms_raw  += daily_spells_metrics(wet_lwd_raw[s:e], wt_i[s:e])[0]
            bu_ms_rh90 += daily_spells_metrics(wet_rh90[s:e], wt_i[s:e])[0]
            bu_ms_dpd  += daily_spells_metrics(wet_dpd20_rn05[s:e], wt_i[s:e])[0]

            # Hutton daily criteria: Tmin >= 10°C AND >= 6h at RH >= 90%
            hutton_days.append((np.nanmin(wt_i[s:e]) >= 10.0) and (int(wet_rh90[s:e].sum()) >= 6))

        hutton_pos = any(hutton_days[k] and hutton_days[k + 1] for k in range(5))

        t_start = pd.Timestamp(ANCHOR) + pd.Timedelta(hours=w_start_h)
        t_end   = t_start + pd.Timedelta(hours=WIN_H - 1)

        y0, y1 = t_start.year, t_end.year
        def yr_split(y):
            if y <= 2019: return "train"
            if y <= 2022: return "valid"
            return "test"

        sp0, sp1 = yr_split(y0), yr_split(y1)
        temp_split = sp0 if sp0 == sp1 else "cross_boundary"
        is_apr_sep = (4 <= t_start.month <= 9) and (4 <= t_end.month <= 9)

        records.append({
            "station_id": sid,
            "start_ts": t_start,
            "end_ts": t_end,
            "year": y0,
            "month": t_start.month,
            "is_apr_sep": is_apr_sep,
            "temporal_split": temp_split,
            "bu_144_ms": bu_ms,
            "bu_144_ms_nointerp": bu_ms_raw,
            "bu_144_s": bu_s,
            "wallin_sv_144": sv_tot,
            "hutton_pos": hutton_pos,
            "wet_hrs_144": wet_hrs_tot,
            "bu_144_rh90": bu_ms_rh90,
            "bu_144_dpd20_rn05": bu_ms_dpd,
            "stratum_ms": assign_stratum(bu_ms),
            "stratum_ms_nointerp": assign_stratum(bu_ms_raw),
            "stratum_rh90": assign_stratum(bu_ms_rh90),
            "stratum_dpd20_rn05": assign_stratum(bu_ms_dpd),
        })

wdf = pd.DataFrame(records)
audit = pd.read_csv(IN_AUDIT)
audit["station_id"] = audit["station_id"].astype(str)
chronic_sids = set(audit.loc[audit["chronic_dry_bias_gt20"] == True, "station_id"])
wdf["is_chronic_drybias"] = wdf["station_id"].isin(chronic_sids)

print("\n=== STEP 2.2: VERIFIED SIMCAST BU (MS, 13:00-12:00) DISTRIBUTION ===")
print(f"Total valid clean 144h windows (eligible47) : {len(wdf):,}")
print(f"Cross-boundary windows (dropped from splits): {(wdf['temporal_split']=='cross_boundary').sum()}")
agree_interp = (wdf["stratum_ms"] == wdf["stratum_ms_nointerp"]).mean() * 100
print(f"Short-gap (<=3h) interp vs no-interp stratum agreement: {agree_interp:.2f}%")

w_clean = wdf[wdf["temporal_split"] != "cross_boundary"].copy()
for label, sub in [
    ("ALL-YEAR (elig47)", w_clean),
    ("APR-SEP  (elig47)", w_clean[w_clean["is_apr_sep"]]),
    ("APR-SEP  (excl 2 chronic dry-bias)", w_clean[w_clean["is_apr_sep"] & (~w_clean["is_chronic_drybias"])]),
]:
    print(f"\n--- {label} ---")
    ct = pd.crosstab(sub["temporal_split"], sub["stratum_ms"])[["Low", "Moderate", "High"]]
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    for sp in ["train", "valid", "test"]:
        if sp in ct.index:
            tot = ct.loc[sp].sum()
            print(
                f"  {sp:5s} (n={tot:5,d}): "
                f"Low={ct.loc[sp,'Low']:5,d} ({ct_pct.loc[sp,'Low']:5.1f}%) | "
                f"Mod={ct.loc[sp,'Moderate']:5,d} ({ct_pct.loc[sp,'Moderate']:5.1f}%) | "
                f"High={ct.loc[sp,'High']:5,d} ({ct_pct.loc[sp,'High']:5.1f}%)"
            )

# Quick LWD-free baseline sanity check on Apr-Sep Test (2023-25)
ts_apr = w_clean[(w_clean["temporal_split"] == "test") & (w_clean["is_apr_sep"])]
print("\n--- Quick LWD-Free Rule Sanity Check (Apr-Sep Temporal Test 2023-25) ---")
for col, name in [("stratum_rh90", "RH>=90%"), ("stratum_dpd20_rn05", "DPD<=2.0 | rain>=0.5")]:
    high_true = (ts_apr["stratum_ms"] == "High")
    high_pred = (ts_apr[col] == "High")
    rec = (high_true & high_pred).sum() / max(1, high_true.sum()) * 100
    prec = (high_true & high_pred).sum() / max(1, high_pred.sum()) * 100
    acc = (ts_apr["stratum_ms"] == ts_apr[col]).mean() * 100
    print(f"  {name:22s}: Acc={acc:5.1f}% | High Recall={rec:5.1f}% | High Prec={prec:5.1f}% | Pred High={(high_pred.mean()*100):5.1f}% vs True {(high_true.mean()*100):5.1f}%")

# =============================================================================
# 3. REGION x HIGH-BU BALANCED SPATIAL SPLIT (33 TRAIN / 7 VALID / 7 TEST)
# =============================================================================
meta = pd.read_csv(IN_SPLIT_PREV)
meta["station_id"] = meta["station_id"].astype(str)

# Attach station-level Apr-Sep Train (<=2019) High-BU & Mod+High rates
tr_apr = w_clean[(w_clean["temporal_split"] == "train") & (w_clean["is_apr_sep"])]
st_rates = tr_apr.groupby("station_id").agg(
    n_train_apr_sep_v2=("bu_144_ms", "size"),
    train_mean_bu_apr_sep=("bu_144_ms", "mean"),
    train_high_rate_apr_sep=("stratum_ms", lambda s: (s == "High").mean() * 100.0),
    train_modhigh_rate_apr_sep=("stratum_ms", lambda s: (s != "Low").mean() * 100.0),
).reset_index()

meta = meta.merge(st_rates, on="station_id", how="left")

# Macro-regions for France
def macro_region(row):
    if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
        return "UNKNOWN"
    lat, lon = row["latitude"], row["longitude"]
    if lat < 45.5:
        return "South"
    if lon < 3.0:
        return "West"
    return "North_NE"

meta["macro_region"] = meta.apply(macro_region, axis=1)

# Build component summary
comp_df = meta.groupby("comp40_id").agg(
    n_stations=("station_id", "size"),
    stations=("station_id", lambda s: ",".join(sorted(s))),
    depts=("dept", lambda s: set(s.astype(str))),
    has_blank=("latitude", lambda s: s.isna().any()),
    max_start_year=("start_year", "max"),
    max_drybias=("p_lwd0_rain_ge1_clean", "max"),
    mean_lwd_miss=("lwd_miss_clean_pct", "mean"),
    mean_high_rate=("train_high_rate_apr_sep", "mean"),
    mean_bu=("train_mean_bu_apr_sep", "mean"),
    macro_region=("macro_region", lambda s: s.mode().iloc[0]),
).reset_index()

# Pairwise component minimum distance (km) using known coords
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

known = meta.dropna(subset=["latitude", "longitude"]).copy()
comp_ids = sorted(comp_df["comp40_id"].unique())
comp_dist = {c1: {c2: np.inf for c2 in comp_ids} for c1 in comp_ids}
for c1 in comp_ids:
    k1 = known[known["comp40_id"] == c1]
    for c2 in comp_ids:
        if c1 == c2:
            comp_dist[c1][c2] = 0.0
            continue
        k2 = known[known["comp40_id"] == c2]
        if len(k1) and len(k2):
            dmin = min(
                haversine_km(r1.latitude, r1.longitude, r2.latitude, r2.longitude)
                for r1 in k1.itertuples() for r2 in k2.itertuples()
            )
            comp_dist[c1][c2] = dmin

# Strict eval-eligible components:
# - size <= 2 (locks C01 Med-10, C02 Bordeaux-4, C03 Puy-de-Dome-3 in Train)
# - known coords, start_year <= 2000, drybias < 20%, excludes 11170004 (Med outlier)
elig_eval = comp_df[
    (comp_df["n_stations"] <= 2) &
    (~comp_df["has_blank"]) &
    (comp_df["max_start_year"] <= 2000) &
    (comp_df["max_drybias"] < 20.0) &
    (~comp_df["stations"].str.contains("11170004"))
].copy().reset_index(drop=True)

print(f"\n=== STEP 2.3: BALANCED SPATIAL SPLIT OPTIMIZATION ===")
print("Eligible compact eval components by macro-region:")
print(elig_eval[["comp40_id", "n_stations", "macro_region", "stations", "mean_lwd_miss", "max_drybias", "mean_high_rate"]].sort_values(["macro_region", "mean_high_rate"]).to_string(index=False))

# Search valid 7-station sets (2 South + 2 West + 3 North_NE, or 2 South + 3 West + 2 North_NE)
south_c = elig_eval[elig_eval["macro_region"] == "South"].to_dict("records")
west_c  = elig_eval[elig_eval["macro_region"] == "West"].to_dict("records")
north_c = elig_eval[elig_eval["macro_region"] == "North_NE"].to_dict("records")

def gen_region_subsets(comps, target_n):
    res = []
    for k in range(1, len(comps) + 1):
        for comb in itertools.combinations(comps, k):
            if sum(c["n_stations"] for c in comb) == target_n:
                res.append(comb)
    return res

# Target regional mix per 7-station holdout: 2 South, 2 West, 3 North_NE OR 2 South, 3 West, 2 North_NE
s2 = gen_region_subsets(south_c, 2)
w2 = gen_region_subsets(west_c, 2)
w3 = gen_region_subsets(west_c, 3)
n2 = gen_region_subsets(north_c, 2)
n3 = gen_region_subsets(north_c, 3)

valid_7_sets = []
for sc in s2:
    for wc, nc in list(itertools.product(w2, n3)) + list(itertools.product(w3, n2)):
        grp = sc + wc + nc
        cids = tuple(sorted(c["comp40_id"] for c in grp))
        # Compute mean high rate & mean lwd_miss (weighted by n_stations)
        hr = sum(c["mean_high_rate"] * c["n_stations"] for c in grp) / 7.0
        lm = sum(c["mean_lwd_miss"] * c["n_stations"] for c in grp) / 7.0
        valid_7_sets.append((cids, set(cids), hr, lm))

all_cids = set(comp_ids)
target_global_hr = meta["train_high_rate_apr_sep"].mean()

def min_cross_dist(set_a, set_b):
    return min(comp_dist[a][b] for a in set_a for b in set_b)

# Filter to high-separation candidates first, then pick best Valid/Test pair
best_sol = None
best_score = 1e9

# Try strict >= 65 km separation first (fallback to >= 55 km if needed)
for min_req_km in [70.0, 65.0, 60.0, 55.0]:
    # Pre-filter sets that are >= min_req_km from fixed-train components
    fixed_train = all_cids - set(elig_eval["comp40_id"])
    cand_sets = [
        item for item in valid_7_sets
        if min_cross_dist(item[1], fixed_train) >= min_req_km
    ]
    for i in range(len(cand_sets)):
        cids_v, set_v, hr_v, lm_v = cand_sets[i]
        for j in range(i + 1, len(cand_sets)):
            cids_t, set_t, hr_t, lm_t = cand_sets[j]
            if set_v & set_t:
                continue
            d_vt = min_cross_dist(set_v, set_t)
            if d_vt < min_req_km:
                continue
            set_tr = all_cids - set_v - set_t
            d_tr_v = min_cross_dist(set_tr, set_v)
            d_tr_t = min_cross_dist(set_tr, set_t)
            d_min = min(d_vt, d_tr_v, d_tr_t)
            if d_min < min_req_km:
                continue

            # Objective: match High-BU rate across Valid/Test/Train, keep LWD missingness low & balanced, reward separation
            tr_hr = meta.loc[meta["comp40_id"].isin(set_tr), "train_high_rate_apr_sep"].mean()
            score = (
                2.0 * abs(hr_v - hr_t) +
                1.5 * abs(hr_v - tr_hr) +
                1.5 * abs(hr_t - tr_hr) +
                0.15 * (lm_v + lm_t) +
                0.20 * abs(lm_v - lm_t) -
                0.05 * min(d_min, 120.0)
            )
            if score < best_score:
                best_score = score
                best_sol = (set_tr, set_v, set_t, d_tr_v, d_tr_t, d_vt, tr_hr, hr_v, hr_t, lm_v, lm_t)
    if best_sol is not None:
        print(f"\nFound optimal balanced split at min separation threshold >= {min_req_km:.0f} km!")
        break

set_tr, set_v, set_t, d_tr_v, d_tr_t, d_vt, tr_hr, hr_v, hr_t, lm_v, lm_t = best_sol

def map_sp(cid):
    if cid in set_v: return "valid"
    if cid in set_t: return "test"
    return "train"

meta["spatial_split_v2"] = meta["comp40_id"].map(map_sp)
meta.to_csv(os.path.join(CLEAN_DIR, "spatial_split_proposed_v2.csv"), index=False)

# Attach spatial_split_v2 to windows and save
wdf = wdf.merge(meta[["station_id", "comp40_id", "macro_region", "spatial_split_v2"]], on="station_id", how="left")
wdf.to_parquet(OUT_WINDOWS, index=False)

print(f"\nMin known-coord distance (km): train-valid={d_tr_v:.2f} | train-test={d_tr_t:.2f} | valid-test={d_vt:.2f}")
print("\n--- Split Summary (v2 Balanced) ---")
print(meta.groupby("spatial_split_v2").agg(
    n_stations=("station_id", "size"),
    regions=("macro_region", lambda s: dict(s.value_counts())),
    mean_train_high_pct=("train_high_rate_apr_sep", "mean"),
    mean_lwd_miss_pct=("lwd_miss_clean_pct", "mean"),
    max_drybias=("p_lwd0_rain_ge1_clean", "max"),
).to_string())

print("\n--- Proposed VALID (7 stations) ---")
print(meta[meta["spatial_split_v2"] == "valid"][["station_id", "city", "macro_region", "latitude", "longitude", "lwd_miss_clean_pct", "p_lwd0_rain_ge1_clean", "train_high_rate_apr_sep"]].to_string(index=False))

print("\n--- Proposed TEST (7 stations) ---")
print(meta[meta["spatial_split_v2"] == "test"][["station_id", "city", "macro_region", "latitude", "longitude", "lwd_miss_clean_pct", "p_lwd0_rain_ge1_clean", "train_high_rate_apr_sep"]].to_string(index=False))

print(f"\nDONE. Saved:\n  {OUT_PARQUET_V2}\n  {OUT_WINDOWS}\n  {os.path.join(CLEAN_DIR, 'spatial_split_proposed_v2.csv')}")

"""
# **`Step 3 (Colab script): Spatial split correction + Physics features and train calibration for Experiment 3`**
"""

import os
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, mean_absolute_error

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

BASE_DIR = "/content/drive/MyDrive/2nd Phase PLB Workspace"
CLEAN_DIR = os.path.join(BASE_DIR, "clean_outputs", "agroclim_clean")

IN_HOURLY_V2 = os.path.join(CLEAN_DIR, "agroclim_clean_elig47_v2.parquet")
IN_WIN_V2    = os.path.join(CLEAN_DIR, "agroclim_windows_144h_simcast_v2.parquet")
IN_SPLIT_V2  = os.path.join(CLEAN_DIR, "spatial_split_proposed_v2.csv")

OUT_SPLIT_V3 = os.path.join(CLEAN_DIR, "spatial_split_proposed_v3.csv")
OUT_EXP3_FEAT = os.path.join(CLEAN_DIR, "agroclim_exp3_features_v2.parquet")

# =============================================================================
# PART A: SINGLETON-ONLY BALANCED SPATIAL SPLIT (v3) — TRAIN METADATA ONLY
# =============================================================================
meta = pd.read_csv(IN_SPLIT_V2)
meta["station_id"] = meta["station_id"].astype(str)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

# Eligible eval pool: independent singletons (n_stations==1), known coords,
# start_year <= 2000, drybias < 20%, excluding Med outlier 11170004 & extreme 63.7% outlier 40272002
comp_sizes = meta.groupby("comp40_id")["station_id"].transform("size")
elig_mask = (
    (comp_sizes == 1) &
    meta["latitude"].notna() &
    (meta["start_year"] <= 2000) &
    (meta["p_lwd0_rain_ge1_clean"] < 20.0) &
    (~meta["station_id"].isin(["11170004", "40272002"]))
)

elig_df = meta[elig_mask].reset_index(drop=True)
fixed_tr_df = meta[~elig_mask].reset_index(drop=True)

n_e = len(elig_df)
elig_sids = elig_df["station_id"].tolist()
elig_regs = elig_df["macro_region"].tolist()
elig_hr   = elig_df["train_high_rate_apr_sep"].to_numpy()
elig_miss = elig_df["lwd_miss_clean_pct"].to_numpy()

# Precompute distance matrices (known coords only)
known_fixed = fixed_tr_df.dropna(subset=["latitude", "longitude"])
dist_ee = np.zeros((n_e, n_e), dtype=np.float64)
dist_ef = np.full(n_e, np.inf, dtype=np.float64)

for i in range(n_e):
    lat_i, lon_i = elig_df.loc[i, "latitude"], elig_df.loc[i, "longitude"]
    for j in range(i + 1, n_e):
        d = haversine_km(lat_i, lon_i, elig_df.loc[j, "latitude"], elig_df.loc[j, "longitude"])
        dist_ee[i, j] = dist_ee[j, i] = d
    if len(known_fixed):
        dist_ef[i] = min(
            haversine_km(lat_i, lon_i, r.latitude, r.longitude)
            for r in known_fixed.itertuples()
        )

fixed_hr_vals = fixed_tr_df["train_high_rate_apr_sep"].to_numpy()

best_sol = None
best_score = 1e9
idx_all = list(range(n_e))

# Search exact global optimum: leave (n_e - 14) singletons in Train, partition 14 into 7 Valid / 7 Test
n_leave = n_e - 14
for min_req_km in [70.0, 65.0, 60.0, 55.0, 50.0]:
    must_leave = [i for i in range(n_e) if dist_ef[i] < min_req_km]
    if len(must_leave) > n_leave:
        continue
    free_idx = [i for i in range(n_e) if i not in must_leave]
    rem_leave = n_leave - len(must_leave)

    for extra_leave in itertools.combinations(free_idx, rem_leave):
        tr_e = list(must_leave) + list(extra_leave)
        tr_e_set = set(tr_e)
        pool14 = [i for i in range(n_e) if i not in tr_e_set]

        # Enforce at least 1 pre-2000 West singleton retained in Train
        if not any(elig_regs[i] == "West" for i in tr_e):
            continue

        # Check distance of every pool14 item to tr_e
        if tr_e and min(dist_ee[p, q] for p in pool14 for q in tr_e) < min_req_km:
            continue

        tr_hr_all = np.concatenate([fixed_hr_vals, elig_hr[tr_e]])
        tr_mean = float(np.mean(tr_hr_all))
        tr_med  = float(np.median(tr_hr_all))

        # Partition pool14 into 7 Valid / 7 Test (fix pool14[0] in Valid to halve symmetry)
        anchor = pool14[0]
        rest13 = pool14[1:]
        for comb6 in itertools.combinations(rest13, 6):
            v_idx = [anchor] + list(comb6)
            v_set = set(v_idx)
            t_idx = [i for i in pool14 if i not in v_set]

            # Region balance: >=2 of each macro-region in BOTH Valid and Test
            v_regs = [elig_regs[i] for i in v_idx]
            t_regs = [elig_regs[i] for i in t_idx]
            if (
                v_regs.count("North_NE") < 2 or v_regs.count("South") < 2 or v_regs.count("West") < 2 or
                t_regs.count("North_NE") < 2 or t_regs.count("South") < 2 or t_regs.count("West") < 2
            ):
                continue

            # Valid-Test separation
            d_vt = min(dist_ee[i, j] for i in v_idx for j in t_idx)
            if d_vt < min_req_km:
                continue

            d_tr_v = min(min(dist_ef[i] for i in v_idx), min(dist_ee[i, q] for i in v_idx for q in tr_e) if tr_e else np.inf)
            d_tr_t = min(min(dist_ef[i] for i in t_idx), min(dist_ee[i, q] for i in t_idx for q in tr_e) if tr_e else np.inf)
            d_min = min(d_vt, d_tr_v, d_tr_t)

            v_hr, t_hr = elig_hr[v_idx], elig_hr[t_idx]
            v_mean, t_mean = float(np.mean(v_hr)), float(np.mean(t_hr))
            v_med,  t_med  = float(np.median(v_hr)), float(np.median(t_hr))
            v_std,  t_std  = float(np.std(v_hr)), float(np.std(t_hr))
            v_miss, t_miss = float(np.mean(elig_miss[v_idx])), float(np.mean(elig_miss[t_idx]))

            score = (
                2.5 * abs(v_mean - t_mean) +
                2.0 * abs(v_med - t_med) +
                1.0 * abs(v_std - t_std) +
                1.0 * abs(v_mean - tr_mean) +
                1.0 * abs(t_mean - tr_mean) +
                0.8 * abs(v_med - tr_med) +
                0.8 * abs(t_med - tr_med) +
                0.10 * (v_miss + t_miss) +
                0.15 * abs(v_miss - t_miss) -
                0.04 * min(d_min, 110.0)
            )
            if score < best_score:
                best_score = score
                best_sol = (v_idx, t_idx, d_tr_v, d_tr_t, d_vt, min_req_km)

    if best_sol is not None:
        break

v_idx, t_idx, d_tr_v, d_tr_t, d_vt, hit_km = best_sol
valid_sids = {elig_sids[i] for i in v_idx}
test_sids  = {elig_sids[i] for i in t_idx}

def assign_v3(sid):
    if sid in valid_sids: return "valid"
    if sid in test_sids:  return "test"
    return "train"

meta["spatial_split_v3"] = meta["station_id"].map(assign_v3)
meta.to_csv(OUT_SPLIT_V3, index=False)

print("=== PART A: SINGLETON-ONLY BALANCED SPATIAL SPLIT (v3) ===")
print(f"Eligible singletons pool: {n_e} | Achieved min separation >= {hit_km:.0f} km")
print(f"Min known-coord distance (km): train-valid={d_tr_v:.2f} | train-test={d_tr_t:.2f} | valid-test={d_vt:.2f}")
print("\n--- Split Summary (v3) ---")
print(meta.groupby("spatial_split_v3").agg(
    n_stations=("station_id", "size"),
    regions=("macro_region", lambda s: dict(s.value_counts())),
    mean_high_pct=("train_high_rate_apr_sep", "mean"),
    median_high_pct=("train_high_rate_apr_sep", "median"),
    max_high_pct=("train_high_rate_apr_sep", "max"),
    mean_lwd_miss=("lwd_miss_clean_pct", "mean"),
    max_drybias=("p_lwd0_rain_ge1_clean", "max"),
).to_string())

for sp_name in ["valid", "test"]:
    print(f"\n--- Proposed v3 {sp_name.upper()} (7 independent singletons) ---")
    cols = ["station_id", "city", "macro_region", "latitude", "longitude", "lwd_miss_clean_pct", "p_lwd0_rain_ge1_clean", "train_high_rate_apr_sep"]
    print(meta[meta["spatial_split_v3"] == sp_name][cols].sort_values(["macro_region", "train_high_rate_apr_sep"]).to_string(index=False))

# =============================================================================
# PART B: LWD-FREE PER-DAY NOON-TO-NOON PHYSICS FEATURES (EXP 3)
# =============================================================================
print("\n=== PART B: EXTRACTING LWD-FREE PHYSICS FEATURES (53,950 WINDOWS) ===")
hdf = pd.read_parquet(IN_HOURLY_V2, columns=["station_id", "timestamp", "temp_c", "rh_pct", "rain_mm"])
hdf["station_id"] = hdf["station_id"].astype(str)
hdf["timestamp"]  = pd.to_datetime(hdf["timestamp"])

wdf = pd.read_parquet(IN_WIN_V2)
wdf["station_id"] = wdf["station_id"].astype(str)
wdf["start_ts"]   = pd.to_datetime(wdf["start_ts"])
wdf = wdf.merge(meta[["station_id", "spatial_split_v3"]], on="station_id", how="left")

# Canonical SimCast MS lookup table (precomputed 2D array for ultra-fast O(1) lookup)
# Rows: rounded temp 0..35, Cols: wet_hours 0..24
BU_MS_LUT = np.zeros((36, 25), dtype=np.int16)
for t_int in range(3, 28):
    for wh in range(7, 25):
        if 23 <= t_int <= 27:
            BU_MS_LUT[t_int, wh] = 0 if wh <= 9 else (1 if wh <= 18 else 2)
        elif 13 <= t_int <= 22:
            if wh == 7:   BU_MS_LUT[t_int, wh] = 1
            elif wh == 8: BU_MS_LUT[t_int, wh] = 2
            elif wh == 9: BU_MS_LUT[t_int, wh] = 3
            elif wh == 10: BU_MS_LUT[t_int, wh] = 4
            elif wh <= 12: BU_MS_LUT[t_int, wh] = 5
            else:          BU_MS_LUT[t_int, wh] = 6
        elif 8 <= t_int <= 12:
            if wh <= 9:    BU_MS_LUT[t_int, wh] = 1
            elif wh <= 12: BU_MS_LUT[t_int, wh] = 2
            elif wh <= 15: BU_MS_LUT[t_int, wh] = 3
            elif wh <= 18: BU_MS_LUT[t_int, wh] = 4
            else:          BU_MS_LUT[t_int, wh] = 5
        else:  # 3..7
            BU_MS_LUT[t_int, wh] = 0 if wh <= 12 else 1

def interp3(arr: np.ndarray) -> np.ndarray:
    if not np.isnan(arr).any():
        return arr
    return pd.Series(arr).interpolate(method="linear", limit=3, limit_direction="both").to_numpy()

def calc_dpd(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh_c = np.clip(rh_pct, 1.0, 100.0)
    gamma = np.log(rh_c / 100.0) + (17.625 * temp_c) / (243.04 + temp_c)
    td = (243.04 * gamma) / (17.625 - gamma)
    return temp_c - td

def proxy_window_stats(wet_144: np.ndarray, temp_144: np.ndarray):
    """Returns (bu_sum, bu_max_day, days_bu_ge3, days_bu_ge5, total_wet_h, max_run_h, sum_longest_runs)."""
    bu_sum = 0
    bu_max = 0
    d_ge3 = 0
    d_ge5 = 0
    tot_w = int(wet_144.sum())
    max_run = 0
    sum_runs = 0
    if tot_w == 0:
        return 0, 0, 0, 0, 0, 0, 0

    for d in range(6):
        s = d * 24
        w24 = wet_144[s:s+24]
        cnt = int(w24.sum())
        if cnt == 0:
            continue
        t24 = temp_144[s:s+24]
        best_bu = 0
        best_run = 0
        cur = 0
        st = 0
        for i in range(25):
            if i < 24 and w24[i]:
                if cur == 0:
                    st = i
                cur += 1
            elif cur > 0:
                if cur > best_run:
                    best_run = cur
                if cur >= 7:
                    mt = float(np.mean(t24[st:i]))
                    ti = int(np.floor(mt + 0.5))
                    if 3 <= ti <= 27:
                        bu = int(BU_MS_LUT[ti, cur])
                        if bu > best_bu:
                            best_bu = bu
                cur = 0
        bu_sum += best_bu
        if best_bu > bu_max: bu_max = best_bu
        if best_bu >= 3: d_ge3 += 1
        if best_bu >= 5: d_ge5 += 1
        if best_run > max_run: max_run = best_run
        sum_runs += best_run

    return bu_sum, bu_max, d_ge3, d_ge5, tot_w, max_run, sum_runs

# Proxy rules to evaluate (Train-only calibration + ML physics features)
PROXY_SPECS = [
    ("rh85",        "rh",   85.0, None),
    ("rh90",        "rh",   90.0, None),
    ("rh95",        "rh",   95.0, None),
    ("dpd10_rn05",  "dpd",  1.00, 0.5),
    ("dpd125_rn05", "dpd",  1.25, 0.5),
    ("dpd15_rn05",  "dpd",  1.50, 0.5),
    ("dpd175_rn05", "dpd",  1.75, 0.5),
    ("dpd20_rn05",  "dpd",  2.00, 0.5),
    ("dpd225_rn05", "dpd",  2.25, 0.5),
    ("dpd25_rn05",  "dpd",  2.50, 0.5),
    ("dpd30_rn05",  "dpd",  3.00, 0.5),
    ("dpd15_rn02",  "dpd",  1.50, 0.2),
    ("dpd20_rn02",  "dpd",  2.00, 0.2),
    ("dpd20_only",  "dpd",  2.00, None),
    ("dpd15_only",  "dpd",  1.50, None),
]

ANCHOR = np.datetime64("1993-01-01T13:00:00")
# Nighttime mask inside a 13:00-12:00 24h block: hours 8..19 correspond to 21:00..08:00 local time
NIGHT_MASK = np.zeros(144, dtype=bool)
for d in range(6):
    NIGHT_MASK[d*24 + 8 : d*24 + 20] = True

# Build dense hourly lookup per station
hourly_by_st = {}
for sid, grp in hdf.groupby("station_id", sort=False):
    ts = grp["timestamp"].values
    hrs = ((ts - ANCHOR) / np.timedelta64(1, "h")).astype(np.int64)
    h_min, h_max = int(hrs.min()), int(hrs.max())
    span = h_max - h_min + 1
    dt = np.full(span, np.nan, dtype=np.float64)
    drh = np.full(span, np.nan, dtype=np.float64)
    drn = np.full(span, np.nan, dtype=np.float64)
    offs = hrs - h_min
    dt[offs]  = grp["temp_c"].values
    drh[offs] = grp["rh_pct"].values
    drn[offs] = grp["rain_mm"].values
    hourly_by_st[sid] = (h_min, dt, drh, drn)

feat_rows = []
for row in wdf.itertuples(index=False):
    sid = row.station_id
    h_min, dt, drh, drn = hourly_by_st[sid]
    w_h = int((np.datetime64(row.start_ts) - ANCHOR) / np.timedelta64(1, "h"))
    i0 = w_h - h_min
    i1 = i0 + 144

    wt  = interp3(dt[i0:i1])
    wrh = interp3(drh[i0:i1])
    wrn = np.where(np.isnan(drn[i0:i1]), 0.0, drn[i0:i1])
    wdpd = calc_dpd(wt, wrh)

    t_mat = wt.reshape(6, 24)
    dtr_mean = float(np.mean(t_mat.max(axis=1) - t_mat.min(axis=1)))
    rain_days = int((wrn.reshape(6, 24).sum(axis=1) >= 0.5).sum())

    doy = row.start_ts.dayofyear
    rec = {
        "station_id": sid,
        "start_ts": row.start_ts,
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "t_mean": float(np.mean(wt)),
        "t_min": float(np.min(wt)),
        "t_max": float(np.max(wt)),
        "t_std": float(np.std(wt)),
        "dtr_mean": dtr_mean,
        "rh_mean": float(np.mean(wrh)),
        "rh_min": float(np.min(wrh)),
        "rh_std": float(np.std(wrh)),
        "dpd_mean": float(np.mean(wdpd)),
        "dpd_min": float(np.min(wdpd)),
        "dpd_p10": float(np.percentile(wdpd, 10)),
        "dpd_p25": float(np.percentile(wdpd, 25)),
        "dpd_std": float(np.std(wdpd)),
        "night_t_mean": float(np.mean(wt[NIGHT_MASK])),
        "night_rh_mean": float(np.mean(wrh[NIGHT_MASK])),
        "night_dpd_mean": float(np.mean(wdpd[NIGHT_MASK])),
        "night_dpd_p10": float(np.percentile(wdpd[NIGHT_MASK], 10)),
        "night_hrs_dpd20": int((wdpd[NIGHT_MASK] <= 2.0).sum()),
        "night_hrs_dpd15": int((wdpd[NIGHT_MASK] <= 1.5).sum()),
        "rain_sum": float(np.sum(wrn)),
        "rain_max": float(np.max(wrn)),
        "rain_hrs_ge02": int((wrn >= 0.2).sum()),
        "rain_hrs_ge05": int((wrn >= 0.5).sum()),
        "rain_hrs_ge10": int((wrn >= 1.0).sum()),
        "rain_days_ge05": rain_days,
        "opt_t_hrs_13_22": int(((wt >= 13.0) & (wt <= 22.0)).sum()),
        "opt_t_wet_rh90": int(((wt >= 13.0) & (wt <= 22.0) & (wrh >= 90.0)).sum()),
        "opt_t_wet_dpd15": int(((wt >= 13.0) & (wt <= 22.0) & ((wdpd <= 1.5) | (wrn >= 0.5))).sum()),
        "opt_t_wet_dpd20": int(((wt >= 13.0) & (wt <= 22.0) & ((wdpd <= 2.0) | (wrn >= 0.5))).sum()),
        "opt_t_wet_dpd25": int(((wt >= 13.0) & (wt <= 22.0) & ((wdpd <= 2.5) | (wrn >= 0.5))).sum()),
        "hutton_pos_int": int(row.hutton_pos),
    }

    for pname, kind, thr, r_thr in PROXY_SPECS:
        if kind == "rh":
            wmask = (wrh >= thr)
        else:
            wmask = (wdpd <= thr) if r_thr is None else ((wdpd <= thr) | (wrn >= r_thr))
        bu_s, bu_m, dg3, dg5, tw, mrun, sruns = proxy_window_stats(wmask, wt)
        rec[f"bu_{pname}"] = bu_s
        # Store rich per-day breakdown for key anchor thresholds (compact feature matrix)
        if pname in {"rh85", "rh90", "dpd15_rn05", "dpd20_rn05", "dpd25_rn05"}:
            rec[f"bumax_{pname}"] = bu_m
            rec[f"dge3_{pname}"]  = dg3
            rec[f"dge5_{pname}"]  = dg5
            rec[f"weth_{pname}"]  = tw
            rec[f"mrun_{pname}"]  = mrun
            rec[f"srun_{pname}"]  = sruns

    feat_rows.append(rec)

fdf = pd.DataFrame(feat_rows)
full = wdf.merge(fdf, on=["station_id", "start_ts"], how="inner")
full.to_parquet(OUT_EXP3_FEAT, index=False)
print(f"Saved Exp 3 feature matrix: {OUT_EXP3_FEAT} | shape={full.shape}")

# =============================================================================
# PART C: STRICT TRAIN-ONLY (<=2019) CALIBRATION OF INTERPRETABLE DPD+RAIN RULES
# =============================================================================
def bu_to_cls(arr):
    return np.where(arr <= 4, 0, np.where(arr <= 14, 1, 2))

def eval_proxy_grid(sub_df, label):
    y_bu = sub_df["bu_144_ms"].to_numpy()
    y_c  = bu_to_cls(y_bu)
    true_hi = (y_c == 2)
    rows = []
    for pname, _, _, _ in PROXY_SPECS:
        p_bu = sub_df[f"bu_{pname}"].to_numpy()
        p_c  = bu_to_cls(p_bu)
        pred_hi = (p_c == 2)
        hi_rec  = (true_hi & pred_hi).sum() / max(1, true_hi.sum()) * 100
        hi_prec = (true_hi & pred_hi).sum() / max(1, pred_hi.sum()) * 100
        hi_f1   = (2 * hi_rec * hi_prec / (hi_rec + hi_prec)) if (hi_rec + hi_prec) > 0 else 0.0
        rows.append({
            "rule": pname,
            "MAE_BU": mean_absolute_error(y_bu, p_bu),
            "QWK": cohen_kappa_score(y_c, p_c, weights="quadratic"),
            "MacroF1": f1_score(y_c, p_c, average="macro"),
            "Hi_Rec%": hi_rec,
            "Hi_Prec%": hi_prec,
            "Hi_F1%": hi_f1,
            "Pred_Hi%": pred_hi.mean() * 100,
            "True_Hi%": true_hi.mean() * 100,
        })
    res = pd.DataFrame(rows).sort_values(["QWK", "MacroF1"], ascending=False)
    print(f"\n--- Train-Only Rule Calibration: {label} (n={len(sub_df):,}) ---")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}" if x < 1.01 else f"{x:.2f}"))

tr_temp_apr = full[(full["temporal_split"] == "train") & (full["is_apr_sep"])]
tr_spat_apr = full[(full["temporal_split"] == "train") & (full["spatial_split_v3"] == "train") & (full["is_apr_sep"])]

eval_proxy_grid(tr_temp_apr, "TEMPORAL TRAIN (<=2019, 47 stations, Apr-Sep)")
eval_proxy_grid(tr_spat_apr, "SPATIAL TRAIN  (<=2019, 33 stations, Apr-Sep)")
print("\nDONE.")

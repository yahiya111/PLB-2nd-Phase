#!/usr/bin/env python3
"""Rebuild valid/test mask review using CVAT leaf polygons from Drive zips.

Leaf source (per Yahiya, 2026-12-29):
  val_set.zip / test_set.zip annotations.xml polygons, rasterized with PIL.
Lesion source (confirmed correct by Yahiya):
  Potato_Severity_Dataset_DEDUPED_FINAL.zip lesion_masks.
Old deduped leaf_masks are drawn only as a cyan comparison edge.
"""
import csv
import io
import os
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
GOAL_FILES = os.path.abspath(os.path.join(BASE, "..", "..", "files"))


def load_annotations(zip_name):
    with zipfile.ZipFile(os.path.join(BASE, zip_name)) as z:
        root = ET.fromstring(z.read("annotations.xml"))
    out = {}
    for im in root.findall(".//image"):
        polys = []
        for p in im.findall("polygon"):
            polys.append(
                [
                    (float(x), float(y))
                    for x, y in (pair.split(",") for pair in p.get("points").split(";"))
                ]
            )
        out[im.get("name")] = (int(im.get("width")), int(im.get("height")), polys)
    return out


def rasterize(w, h, polys):
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    for pts in polys:
        dr.polygon(pts, fill=255)
    return np.array(im) > 0


def severity_class(sev):
    return 0 if sev == 0 else 1 if sev < 10 else 2 if sev < 20 else 3 if sev < 30 else 4


def class_label(c):
    return "C4+" if c == 4 else f"C{c}"


def edge(mask):
    e = mask.copy()
    e[1:-1, 1:-1] = mask[1:-1, 1:-1] & ~(
        mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    return e


def main():
    anns = {
        "valid": load_annotations("val_set.zip"),
        "test": load_annotations("test_set.zip"),
    }
    rows = []
    overlays = {}
    with zipfile.ZipFile(
        os.path.join(BASE, "Potato_Severity_Dataset_DEDUPED_FINAL.zip")
    ) as z:
        names = z.namelist()

        def by_stem(split, kind, suffixes):
            out = {}
            for n in names:
                if f"/segmentation/{split}/{kind}/" not in n:
                    continue
                b = os.path.basename(n)
                stem = b
                for suf in suffixes:
                    if stem.endswith(suf):
                        stem = stem[: -len(suf)]
                        break
                out[stem] = n
            return out

        for split in ("valid", "test"):
            images = by_stem(split, "images", (".jpg", ".JPG", ".png"))
            old_leafs = by_stem(split, "leaf_masks", ("_leaf.png",))
            lesions = by_stem(split, "lesion_masks", ("_lesion.png", ".png"))
            assert set(images) == set(old_leafs) == set(lesions), split
            assert {os.path.splitext(k)[0] for k in anns[split]} == set(images), split

            split_rows = []
            for name, (w, h, polys) in anns[split].items():
                stem = os.path.splitext(name)[0]
                img = Image.open(io.BytesIO(z.read(images[stem]))).convert("RGB")
                old_leaf = (
                    np.array(
                        Image.open(io.BytesIO(z.read(old_leafs[stem]))).convert("L")
                    )
                    > 0
                )
                new_leaf = rasterize(w, h, polys)
                lesion = (
                    np.array(
                        Image.open(io.BytesIO(z.read(lesions[stem]))).convert("L")
                    )
                    > 0
                )
                sev_old = 100 * (lesion & old_leaf).sum() / old_leaf.sum()
                sev_new = 100 * (lesion & new_leaf).sum() / new_leaf.sum()
                spill_new = int((lesion & ~new_leaf).sum())
                near = bool(
                    sev_new > 0
                    and min(abs(sev_new - t) for t in (10, 20, 30, 60)) <= 3
                )
                flags = []
                if near:
                    flags.append("near_boundary")
                if spill_new > 0:
                    flags.append("spillover")
                if severity_class(sev_old) != severity_class(sev_new):
                    flags.append("class_changed")
                if not flags:
                    continue
                dist = (
                    min(abs(sev_new - t) for t in (10, 20, 30, 60))
                    if sev_new > 0
                    else 99
                )
                row = {
                    "split": split,
                    "stem": stem,
                    "severity_old_pct": round(float(sev_old), 3),
                    "severity_new_pct": round(float(sev_new), 3),
                    "class_old": class_label(severity_class(sev_old)),
                    "class_new": class_label(severity_class(sev_new)),
                    "spillover_new_px": spill_new,
                    "leaf_area_old_px": int(old_leaf.sum()),
                    "leaf_area_new_px": int(new_leaf.sum()),
                    "flags": ";".join(flags),
                    "_dist": dist,
                    "_priority": (
                        0 if "class_changed" in flags else 1 if near else 2,
                        dist,
                    ),
                }
                split_rows.append(row)

                arr = np.array(img).astype(float)
                inside = lesion & new_leaf
                spill = lesion & ~new_leaf
                arr[inside] = arr[inside] * 0.45 + np.array([255, 0, 0]) * 0.55
                arr[spill] = np.array([255, 220, 0])
                arr[edge(old_leaf)] = np.array([0, 220, 255])  # cyan: old leaf
                arr[edge(new_leaf)] = np.array([0, 255, 0])  # green: CVAT leaf
                overlays[(split, stem)] = Image.fromarray(arr.astype("uint8"))

            split_rows.sort(key=lambda r: r["_priority"])
            prefix = "NV" if split == "valid" else "NT"
            for i, r in enumerate(split_rows, 1):
                r["review_id"] = f"{prefix}{i:02d}"
            rows.extend(split_rows)

    os.makedirs(GOAL_FILES, exist_ok=True)
    csv_path = os.path.join(GOAL_FILES, "mask_review_corrected_list.csv")
    fields = [
        "review_id",
        "split",
        "stem",
        "severity_old_pct",
        "severity_new_pct",
        "class_old",
        "class_new",
        "spillover_new_px",
        "leaf_area_old_px",
        "leaf_area_new_px",
        "flags",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17
        )
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font

    for split in ("valid", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        chunks = [split_rows[:18], split_rows[18:]]
        for ci, chunk in enumerate(chunks, 1):
            if not chunk:
                continue
            cols = 3
            cell_w, cell_h = 256, 256 + 46
            sheet_rows = (len(chunk) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * cell_w, sheet_rows * cell_h), "white")
            dr = ImageDraw.Draw(sheet)
            for i, r in enumerate(chunk):
                x = (i % cols) * cell_w
                y = (i // cols) * cell_h
                sheet.paste(overlays[(split, r["stem"])], (x, y))
                label = (
                    f"{r['review_id']} {r['class_old']}->{r['class_new']} "
                    f"{r['severity_new_pct']:.2f}%"
                )
                dr.text((x + 4, y + 258), label, fill="black", font=font)
                short_flags = r["flags"].replace("near_boundary", "NB").replace(
                    "spillover", "SP"
                ).replace("class_changed", "CC")
                dr.text(
                    (x + 4, y + 280),
                    f"spill {r['spillover_new_px']}px  {short_flags}",
                    fill="black",
                    font=small,
                )
            out = os.path.join(
                GOAL_FILES, f"mask_review_corrected_{split}_{ci}.jpg"
            )
            sheet.save(out, quality=92)
            print(out, len(chunk))

    print(csv_path)
    for split in ("valid", "test"):
        sr = [r for r in rows if r["split"] == split]
        print(
            split,
            "review",
            len(sr),
            "class_changed",
            sum("class_changed" in r["flags"] for r in sr),
        )


if __name__ == "__main__":
    main()

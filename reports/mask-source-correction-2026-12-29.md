# Mask source correction — 2026-12-29

Yahiya corrected the mask sources:
- Lesion masks in `Potato_Severity_Dataset_DEDUPED_FINAL.zip` are from the
  right place.
- Leaf masks must come from the four Drive zip files:
  `train_400_first.zip`, `train_restAll.zip`, `test_set.zip`, `val_set.zip`.

## What the four files contain
Each zip contains only `annotations.xml` (CVAT polygon export), no PNG masks.
Leaf masks therefore have to be rasterized from the polygons.

- `val_set.zip`: task "vaal some", 107 images, 107 polygons, all
  `source=manual`.
- `test_set.zip`: task "test set", 106 images, 106 polygons, all
  `source=manual`.
- `train_400_first.zip`: task "Potato_Leaf_Train", 895 images,
  896 polygons: 400 manual (400 images), 495 `source=file`, 1 semi-auto.
- `train_restAll.zip`: task "train some", 895 images, 549 polygons:
  498 manual (494 images), 51 `source=file`.

Train manual coverage: first-file manual 400 images, rest-file manual
494 images, overlap 2 images, union 892/895. Three train images have no
manual polygon in either file (197_...d47c259a, 321_...af902d43,
335_...901f7b4f, all Healthy); two have manual polygons in both files
(281_...0040ce7c Late Blight, 288_...5487943d Healthy).
The `source=file` polygons in train_400_first match the deduped zip's
existing leaf_masks almost exactly (mean IoU 0.9953), i.e. they appear to
be imported copies of the old leaf masks, not manual annotation. The
manual polygons differ from the old leaf_masks at mean IoU ~0.95, the same
as valid/test manual polygons vs old leaf_masks (valid 0.9518, test 0.9492).

Proposed train rule (needs Yahiya's confirmation): manual polygon wins —
train_400_first manual for its 400, train_restAll manual for its 494,
first-file polygon as fallback for the 3 with no manual polygon, and a
choice needed for the 2 with manual polygons in both.

## Corrected valid/test review
Rebuilt with leaf = rasterized CVAT polygon (val/test zips), lesion =
deduped zip lesion_masks (unchanged). Overlay: green = new CVAT leaf edge,
cyan = old leaf edge, red = lesion inside new leaf, yellow = spillover.

- Valid review set: 35 images (NV01–NV35); near_boundary 27, spillover 17.
- Test review set: 24 images (NT01–NT24); near_boundary 20, spillover 7.
- Class changes vs old leaf masks: 4 total.
  - NV01 valid C3 20.682% -> C2 19.999%
  - NV02 valid C2 10.144% -> C1 9.958%
  - NT01 test C2 10.201% -> C1 9.903%
  - NT02 test C3 20.022% -> C2 19.390%
- New class counts: valid C0 51, C1 15, C2 21, C3 10, C4+ 10;
  test C0 49, C1 29, C2 10, C3 10, C4+ 8.
- Spillover is no longer trivial everywhere: valid max 212 px, test max
  77 px (old leaf masks: max 6 px in valid/test).

Files:
- `mask_review_corrected_valid_1.jpg`, `mask_review_corrected_valid_2.jpg`
- `mask_review_corrected_test_1.jpg`, `mask_review_corrected_test_2.jpg`
- `mask_review_corrected_list.csv`
Script: `hidden_files/leaf-mask-source-2026-12-29/make_corrected_mask_review.py`
(source zips downloaded there from Drive "Muse PLB Workspace").

## Decision needed from Yahiya
1. Do the green CVAT leaf outlines look right now? Lock valid/test masks,
   or name NV/NT IDs that still look wrong.
2. Confirm the proposed train manual-polygon rule, including the
   2 both-manual and 3 no-manual exceptions.

After mask lock: recompute severity/classes for all splits with corrected
leaf masks, then V1 final 3-seed plan via Gemini (sequential order stands).

# Valid/Test mask review — prepared 2026-12-29

Yahiya: "একটা একটা করে করো" — sequential order locked:
1. Mask review (this step) → 2. V1 final 3-seed plan lock via Gemini →
3. V1 3-seed run + Exp 2 temperature calibration → 4. Exp 4 + stress tests.

## Review set
From deduped dataset (valid 107, test 106), flagged near_boundary
(severity within ±3% of 10/20/30/60) or spillover>0:
- Valid: 36 images (near_boundary 30, spillover 15, both 9) — IDs V01–V36
- Test: 26 images (near_boundary 20, spillover 12, both 6) — IDs T01–T26
- No tiny-lesion (<50px) or small-leaf (<20%) flags in valid/test.

Key finding: spillover in valid/test is trivial — 1–6 px per image,
max 0.09% of lesion area. It cannot change severity class. The real
review question is whether lesion masks on near-boundary images are
visually complete (no missed/extra lesion area that would flip class).

Closest to a class boundary:
- V10 C2 10.053%, V01 C2 10.144%, T07 C3 20.022%, T01 C2 10.201%,
  T08 C2 19.787%, V11 C1 9.640%, V12 C3 29.619%, V14 C3 29.230%.

## Files (laptop, muse-agent Workspace, visible to Yahiya via ACL)
- `plb_pipeline/output/mask_review/mask_review_list.csv`
  (review_id, severity, class, flags, empty review_decision/review_note)
- `plb_pipeline/output/mask_review/mask_review_valid_1.png`
- `plb_pipeline/output/mask_review/mask_review_valid_2.png`
- `plb_pipeline/output/mask_review/mask_review_test_1.png`
- `plb_pipeline/output/mask_review/mask_review_test_2.png`
Overlay: red = lesion inside leaf, yellow = spillover, green = leaf edge.
Script: `plb_pipeline/mask_review_prepare.py`.

## Decision needed from Yahiya
Look at the 4 contact sheets; either lock masks as-is, or name the
review IDs (e.g. V10, T07) whose mask looks wrong. After lock, step 2
starts: V1 final 3-seed plan via Gemini.

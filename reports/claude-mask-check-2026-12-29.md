# Claude mask check — 2026-12-29

Yahiya gave the Drive folder "claude mask" (inside Muse PLB Workspace) and
asked to check the masks in Colab. Folder contents:
`potato_leaf_refinement.zip` (24 MB) and `best_unet_resnet34.pth` (23.8 MB).

## What the zip is
U-Net (ResNet-34) whole-leaf refinement by Claude:
- Train 895 + valid 107 + test 106 = 1,108 refined leaf masks, plus
  `original/` and `model_prediction/` masks for the 400 target images,
  QC CSVs/sheets, CVAT/COCO exports, scripts, model config/history.
- Targets were train IDs 0–399 (train_400_first manual batch). Model was
  trained on later-export IDs 400–894 (IDs 400–699 grown outward by 1 px).
- 318 high_confidence_candidate: final mask = model prediction, unverified.
- 82 uncertain_review: final mask = original (74) or later annotation (8),
  manual review required. Valid/test annotations unchanged (rasterized only).
- README: "No mask has been verified by a person." Checkpoint stores conv
  weights as int8; reported scores used full precision.
- Benchmark IDs 353–399 vs later export: original IoU 0.9741, model 0.9639,
  model wins IoU on 2/47 (high-only: original 0.9771 vs model 0.9655).
  Against the later reference grown by 1 px, model IoU 0.981 — i.e. the
  model mainly learned the grown boundary convention.

## Colab check (Enid)
Notebook `claude_mask_check_colab.ipynb` (Drive Muse PLB Workspace root;
<private-link-redacted>)
ran on Yahiya's laptop Colab 2026-12-29 evening with no cell errors, after
Yahiya approved terminating the old mask_review_alt1 session. Six contact
sheets rendered (U1–U2 uncertain worst-36, H1–H2 high-confidence worst-36,
R1 random high-18, X1 outliers-18); overlay green = refined, cyan = CVAT
manual-wins reference, blue = XOR, red = lesion inside, yellow = spillover.
Outputs saved to Drive `claude_mask_check_outputs_2026-12-29/`
(qa CSV, review list, 6 sheet JPGs). Colab warned automatic saving of the
notebook itself failed at one point; sheets/CSVs are verified in Drive.

## QA results (refined vs CVAT manual-wins reference, PIL raster)
- Pairing complete all splits; size mismatch 0; mask values {0,255}; empty 0.
- Train n=895: IoU mean 0.9782 min 0.8977; class changes vs CVAT 5
  (all downward: C2→C1 ×2, C4+→C3 ×3); holes>0 18 (max 162 px);
  components>1 7; spillover>0 77 (max 222 px);
  severity refined−CVAT diseased mean −0.338 pp, median −0.181 pp.
- Valid n=107: IoU mean 0.9878 min 0.9798; class changes 0; holes>0 7
  (max 76 px); components>1 2; spillover max 206 px; severity mean −0.053 pp.
- Test n=106: IoU mean 0.9883 min 0.9814; class changes 1 (C3→C2,
  20.01%→19.95%, raster-boundary effect); holes>0 5 (max 1 px);
  spillover max 66 px; severity mean −0.046 pp.
- High-confidence 318: all identical to model prediction, holes 0,
  components 1 — clean topology, but human-unverified.
- Uncertain 82: 74 identical to original, holes>0 7.
- Class counts refined: train C0 445/C1 178/C2 116/C3 76/C4+ 80;
  valid 51/15/21/10/10; test 49/29/11/9/8.

## Cautions before mask lock
1. Model masks systematically enlarge leaf area (grown-boundary training),
   lowering severity; 5 train + 1 test class flips vs CVAT reference are
   all downward. Decide whether that boundary convention is intended.
2. Benchmark does not show model beating the original first-400 manual
   masks against the later export; high-confidence replacement is a
   convention/consistency choice, not a verified accuracy gain.
3. Exported train CVAT XML labels changed polygons source="manual" even
   where they came from the model — provenance is only in the QC CSV.
4. Uncertain 82 still need Yahiya's visual decision (U sheets first).
5. Severity must be recomputed with whichever leaf masks are locked.

Decision needed from Yahiya: visual check of U/H/R/X sheets in the Colab
tab, name any wrong review IDs, and decide accept/reject model masks for
the 318 high-confidence images.

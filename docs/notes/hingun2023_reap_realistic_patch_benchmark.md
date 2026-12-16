# Paper Review: REAP — Realistic patch benchmark (14,651 real road signs, per-sign 3D + lighting rendering)

## Citation
- Hingun*, Sitawarin*, Li, Wagner (UC Berkeley / Microsoft). "REAP: A Large-Scale Realistic Adversarial Patch Benchmark." ICCV 2023; arXiv 2212.05680 (v2, Aug 2023).
- Code + annotations: https://github.com/wagner-group/reap-benchmark (detectron2-based; rendering in PyTorch + Kornia; App. A.1).
- Images come from Mapillary Vistas, which you must obtain separately under Mapillary's own terms. The paper does not state the license. I have not checked the repo license.

## Problem
Digital patch evaluations paste a square, axis-aligned, perfectly lit patch anywhere in the image. Real-world tests are tiny and can't be compared across papers. REAP is a middle road: real photos, plus a realistic and differentiable rendering of a patch onto each object.

## Method
- 14,651 traffic signs in 8,433 Mapillary Vistas images (Sec. 3.1). Each sign has a segmentation mask, a class and **its own rendering transform**.
- Classes (Sec. 3.3):
  - REAP: the 100 most common MTSD classes, labelled with a ConvNeXt (~98% acc) plus manual fixes.
  - REAP-S: 11 shape/size groups (circle, triangle, octagon…), each tied to a real physical size, so patch size can be given in inches.
- Geometric transform (Sec. 3.4.1): mask → contour → convex hull → ellipse/polygon fit → 4 keypoints → perspective (homography); affine for triangles. All signs manually checked.
- Relighting (Sec. 3.4.2): patch' = α·P + β, with α and β taken from the 20th/80th percentile of the real sign's pixels vs a canonical sign ("percentile", p=0.2).
- Realism test (Sec. 3.5, Table 1): 44 real photos of signs with and without printed patches. Perspective beats affine and translate/scale (corner RMSE 1.13 vs 1.35 vs 1.72). Percentile-RGB relighting has the best pixel RMSE (0.110).

## Experimental Setup
- Detectors (App. C.1): Faster R-CNN R50, YOLOF R50, and **DINO (DETR-family, Swin-T)**, all trained on MTSD at 1536x2048, plus adversarially trained versions of each.
- Attacks: RP2 and DPatch (re-implemented), with Adam or PGD; DPatch+PGD reported. Per-class universal patch: one patch per sign class, made from 5 held-out images (50 for REAP-S), 1,000 iterations, EoT rotation ≤15° (Sec. 4.1, App. C.2). White-box.
- Patch sizes: 10"x10", 10"x20", two 10"x20" (Fig. 7).
- Metrics: FNR, ASR (sign detected clean → missed or misclassified with patch), mAP. Threshold = best F1 on clean data (Sec. 4.2).
- Synthetic baseline: a canonical sign pasted on random backgrounds, rotated 0-15° (the usual way papers evaluate).

## Results
Table 2 (REAP, 100 classes; FNR % / mAP):

| Patch | FRCNN | YOLOF | DINO | Adv. FRCNN | Adv. YOLOF | Adv. DINO |
|---|---|---|---|---|---|---|
| None | 4.3 / 72.9 | 18.5 / 54.8 | 14.1 / 68.2 | 3.1 / 73.3 | 21.0 / 55.0 | 9.4 / 74.2 |
| 10"x10" | 15.4 / 59.4 | 33.7 / 43.5 | 32.0 / 60.4 | 3.8 / 71.8 | 22.5 / 54.7 | 1.8 / 80.6 |
| two 10"x20" | 50.0 / 18.2 | 72.8 / 19.4 | 62.8 / 39.5 | 13.9 / 56.3 | 57.7 / 34.1 | 3.6 / 77.8 |

- A 10"x10" patch adds only 11-18 points of FNR on undefended models (Sec. 4.3).
- Synthetic evaluation overestimates ASR, by up to 50-60 points on average, and its ranking does not predict REAP's (Table 3, Fig. 8, Table 9). Example, 10"x10" REAP-S ASR: YOLOF synthetic 88.6 vs REAP-S 38.9; FRCNN 73.1 vs 39.2.
- **Lighting matters more than geometry.** Removing the relighting step raises the attack's apparent strength: mAP drops by 15 points (FRCNN) / 17 points (YOLOF) (Sec. 4.3(3), Fig. 9, Table 11).
- Adversarial training (DPatch, 5-step PGD, per-instance random location) nearly stops the attacks, at ~5 points clean mAP cost (Sec. 5).
- Adv. DINO is the most robust model:
  - per-class ASR 0.1%, per-instance 2.7% (Table 4);
  - even a 50"x50" patch covering the whole sign gives only 66% ASR on REAP-S, which the authors attribute to shape bias (App. D.6, Tables 12-13).
  - On the full 100-class REAP, the covering patch reaches 78% ASR.
- Undefended DINO is also *less* hurt than YOLOF at equal patch size (Table 2).
- EoT colour jitter / noise did not change attack strength (Table 5).

## Adaptive-Attack / Defense Evaluation
- Defense: adversarial training only. They checked for gradient masking with:
  - per-instance white-box attacks (an upper bound; 100 PGD steps, ~1 GPU-week, Table 4 / App. D.5);
  - transfer attacks from other models and from synthetic data;
  - stronger EoT (Table 5);
  - whole-sign patches (D.6).
- No other defenses were tested. The authors say the robustness result is "surprising" and needs more work. Their alternative reading is that current patch attacks are weak (App. D.5).

## Cost
- Eval: 1-2 images/s on a V100 + 6 CPU cores at 1536x2048; full REAP ≈5 h, bound by CPU cores (App. A.1).
- Per-class attack: 1,000 iterations on 5-50 images (cheap).
- Per-instance attack: ~7 GPU-days.
- Rendering is pure PyTorch/Kornia, so it runs on CPU.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Domain mismatch: the targets are signs, not persons. The detectors are MTSD-trained, not COCO. Using REAP data directly would mean training a sign detector.
- **Transferable lesson 1 — the "fair size" COCO result (0.736→0.693 AP50) is consistent with REAP.** Realistic size and lighting make patches far weaker than lab numbers suggest. Report results at physically meaningful sizes.
- **Transferable lesson 2 — the relighting step should go into Colin's own pipeline.** Patches pasted at full brightness look stronger than they are. Copying the percentile relight (α, β from the person/shirt region) into EoT and into evaluation is cheap and makes the numbers more honest.
- DETR-family DINO was harder to attack, and adversarially trained DINO very hard. This is a weak echo of YOLO26's resistance (one-to-one/DETR-like assignment). REAP does not explain why. Its own guess is shape bias plus suboptimal attacks.

## What This Means for Bad Triangle
- **Evaluation-method idea (S-M, CPU ok):**
  - Add a "realistic render" mode. Paste patches onto person boxes with perspective warp (from torso keypoints or box corners) plus percentile relighting.
  - Report ASR under both naive and realistic pasting.
  - Treat a defense that only wins under naive pasting as suspect.
- **Defense baseline:** patch adversarial training is the bar to beat. It nearly zeroed ASR here, so a cheaper Bad Triangle defense should be compared against it.
- **Adaptive-attack checklist to copy:** per-instance upper bound, transfer from undefended and other defended models, stronger EoT, oversized patch.
- **As a dataset:** low fit (signs). Optional M-effort port if Bad Triangle adds a traffic-sign track.

## Open Questions
- Would person-on-clothing realism (cloth folds, non-planar surfaces) shrink patch strength as much as relighting did for signs?
- Is DINO's robustness about one-to-one matching / set prediction, or the Swin backbone and shape bias? REAP can't separate these. Relevant to YOLO26.
- The repo's licence and whether pre-trained MTSD weights are released (not checked).

## Evidence Confidence
pdf_verified (full arXiv v2 incl. appendices read via pdftotext; Table 2 values reconstructed from the garbled layout and cross-checked against the Sec. 4.3 text and Table 5). Read 2026-11-21.

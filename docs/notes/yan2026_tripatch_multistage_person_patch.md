# Paper Review: TriPatch — person-hiding patch with a 3-part loss (confidence + box-IoU + NMS disruption) plus colour regularizer

## Citation
- Yan, Zhou, Song, Hu, Li, Hu (Huazhong Univ. of Science & Technology). "Transferable Physical-World Adversarial Patches Against Pedestrian Detection Models." arXiv 2604.22552 (v1, 24 Apr 2026). The ACM template is unfilled ("Conference acronym 'XX"), so the venue is unknown / under review.
- Code: **none given** (no GitHub link in the paper).

## Problem
Physical person patches usually attack one output (objectness or class score). The authors argue that the other stages compensate: the box regression stays accurate, or NMS recovers a box. Patches also break under real lighting and imaging changes.

## Method (Sec. 3)
- Patch on the person's body. Placement uses detection-box semantics, "dynamic patch positioning" (Sec. 1). Optimised with PGD at lr 0.02, batch 8, 25 epochs, 640x640 input, 128x128 patch (Sec. 4.1).
- Total loss (Eq. 2) = λdet·Ldet + λiou·Liou + λnms·Lnms + λapp·Lapp. The λ values are **not reported**.
  - **Ldet (Eq. 3):** mean confidence over person candidates above a threshold τconf (attack only the high-confidence ones).
  - **Liou (Eq. 4):** confidence-weighted IoU between high-confidence person candidates and ground-truth boxes. Pushes predicted boxes off the person.
  - **Lnms (Eq. 5):** over pairs of top-k boxes, a softplus-style penalty φ(IoU − τnms), meant to make boxes suppress each other or scatter. The text is ambiguous about which direction it pushes.
  - **Lapp (Eq. 6):** (mean − 0.5)² + a hinge keeping variance above σmin + λsmooth·‖∇P‖² (a TV-like term). For printability and robustness.
- Augmentation (Eq. 7): brightness scaling, Gaussian noise, rotation/scale/perspective.
- Threat model claims "black-box" (output-only access) (Sec. 3.1). In practice it is **white-box on a surrogate, then transfer**: PGD needs surrogate gradients.

## Experimental Setup
- Data: INRIA Person and MS-COCO (person).
- Detectors: YOLOv2, v3, v3-tiny, v4, v5, v8, v9, Faster R-CNN. **No DETR / RT-DETR / NMS-free model.**
- Metric: mAP where the **clean-image detections are the ground truth** (clean mAP = 100%) (Sec. 4.1, following AdvPatch/NAP).
- Baselines: AdvPatch (Thys), T-SEA, UPC, NAP, CAP (Table 2).
- Physical: printed 24x24 cm patch; distances 0.5/1/1.5 m; angles −30/0/+30°; 20 trials per cell; ASR (Sec. 4.5, Fig. 6).

## Results
Table 2 (INRIA, mAP %, lower = stronger attack; the patch-source model is unclear, probably white-box on each detector):

| Method | v2 | v3 | v3t | v4 | v5 | v8 | v9 | FRCNN |
|---|---|---|---|---|---|---|---|---|
| AdvPatch | 5.66 | 13.89 | 8.74 | 19.67 | 13.39 | 16.24 | 15.78 | 39.41 |
| T-SEA | 1.73 | 14.17 | 4.28 | 23.08 | 8.76 | 12.35 | 11.89 | 31.16 |
| CAP | 3.25 | 13.52 | 6.18 | 21.15 | 10.84 | 14.67 | 13.92 | 35.73 |
| TriPatch | 0.89 | 11.98 | 2.15 | 18.87 | 6.19 | 7.42 | 6.95 | 28.40 |

- Transfer matrix (Table 1): the text says "below 45% across all configurations". Examples: YOLOv9 white-box on INRIA 6.95; YOLOv3-tiny white-box on COCO 0.40. The PDF layout of Table 1 is too garbled to rebuild individual off-diagonal cells reliably, so I don't quote them.
- Attacks are weaker on COCO-style scenes than on INRIA? The text says the attack is "generally more effective on INRIA" (Sec. 4.3). Note this does not match the COCO 0.40 example.
- Physical (Fig. 6): ASR is roughly 0.50-0.85 across distance/angle cells. Best at 0° and 1-1.5 m (values read off the figure labels, approximate).
- Ablation (Fig. 5c-d): removing any of Ldet/Liou/Lnms hurts. Only a bar chart, no table.
- Seeds (Fig. 7): 4 seeds converge similarly, mAP ≈6-13 over 50 iterations (YOLOv5, INRIA).

## Adaptive-Attack / Defense Evaluation
- **None.** No defenses were tested (no LGS, PAD, NAPGuard, adversarial training, etc.).

## Cost
- 25 epochs over INRIA (~600 train images) at batch 8 per patch: a GPU-hours scale job. Hardware is not reported.
- Inference-time cost is none (it's a patch).

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- **Directly relevant to Colin's weak v8n→v26n transfer.** TriPatch's argument is that confidence-only losses get "compensated" by the regression head and NMS. YOLO26 has **no NMS** and a one-to-one head that outputs one box per object. Implications:
  - Lnms is meaningless against YOLO26 directly, but it could still help v8 patches.
  - The one-to-one head may make "kill all person candidates' confidence" easier in principle, because there are fewer redundant boxes to suppress. That does not match Colin's 16% observation.
  - A plausible reason confidence losses transfer poorly to YOLO26: the one2one head's score ranking differs from the one2many head's. TriPatch does not test this.
- **Usable loss idea:** add Liou (confidence-weighted IoU-to-GT penalty) to Colin's COCO-trained patch loss. It targets localization, which may be more shared across heads than raw score calibration. Cheap to try on CPU at small scale.
- Lapp (mean/variance/TV) is a sensible printability regularizer to compare with plain TV.
- Evaluation caveat: "clean detections as GT" mAP inflates the attack effect versus real-GT AP50. Colin's COCO AP50 numbers (0.736→0.693) use real GT, so they are **not comparable** to TriPatch's numbers.

## What This Means for Bad Triangle
- **Attack plugin (S-M, CPU ok for small runs):** "TriPatch-style multi-stage loss". Toggle Ldet / Liou / Lnms / Lapp on and off. Run on v8n (NMS) and v26n (NMS-free) to test whether the box-IoU term improves transfer to the one2one head.
- A defense that only checks objectness/score anomalies may miss box-shift attacks. Bad Triangle should report box-quality (IoU-to-GT) as well as recall.
- Not a dataset. No code release, so re-implement from Eqs. 3-7 (λ values unknown → small sweep).

## Open Questions
- λ weights, τconf, top-k and the exact Lnms sign/semantics are unspecified.
- Is Table 1's off-diagonal transfer real-GT or clean-as-GT? Clean-as-GT per Sec. 4.1.
- No DETR/RT-DETR/YOLO26 results. Does the triple loss help or hurt on NMS-free heads?
- The physical trials are small (20 per cell, one patch, indoor) and there are no baseline physical comparisons.

## Evidence Confidence
pdf_verified (full arXiv v1 read via pdftotext; Table 1 layout garbled so only text-cited values used; Fig. 6 values approximate). Read 2026-11-21.

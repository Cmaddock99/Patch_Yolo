# Paper Review: Bayer 2026 — input resolution, relative patch size, and adversarial training for YOLOv10n person detection

## Citation
Jens Bayer (Fraunhofer IOSB, Ettlingen). "A Note on Image Resolution in Adversarial Patch Attacks and Defenses." In: J. Beyerer, T. Zander (Eds.), *Proceedings of the 2025 Joint Workshop of Fraunhofer IOSB and Institute for Anthropomatics, Vision and Fusion Laboratory*, Karlsruher Schriften zur Anthropomatik Band 74, KIT Scientific Publishing, 2026, pp. 19–31 (approx.). Volume DOI 10.5445/KSP/1000191946 (CC BY 4.0). Read from Colin's local PDF of the full proceedings volume. A short internal technical report (workshop proceedings, PhD-student reports), not peer-reviewed at a main venue. No code link.

## Problem
Deployed detectors often run at reduced input resolution for latency/power. How does input resolution interact with patch size, attack success, and a simple defense (adversarial training) for a modern one-stage detector?

## Method / Main Argument
- Patch attack follows Thys et al. 2019 (Sec 3.1): minimize pre-sigmoid, pre-NMS box confidence (objectness) + smoothness (TV-like L1 of gradients) + validity (keep pixels in [0,1]) loss; weights 1/2/1.
- Patch EOT during training (Sec 5.2): random resize to 75–100% of the bbox's shorter side, random location inside the box, color jitter, rotation ±30°, random perspective. 3 patches per model, 5 epochs AdamW on COCO train.
- Adversarial training (Sec 3.2, 5.3): paste random pre-made patches into GT boxes with probability δ = 0.05 per box, resize range [0.4, 0.8]; fine-tune from baseline weights.
- Evaluation protocol (Sec 5.2): patches placed at the **centre** of GT boxes with probability p_box; plus "hallucinated" patches at random positions with probability p_hal (up to one per GT box, may overlap people). Shared random seed across all evaluations. Relative patch size = fraction of the **shorter side** of the GT box.

## Experimental Setup
COCO person-only: 64,115 train images (262,464 persons), 2,693 val images (11,004 persons). Images resized so the long side = 640/480/320/160/96 px; separate YOLOv10n trained from scratch at each resolution, 100 epochs, multi-scale training off (Sec 4). Metric AP@[.5:.95] (single class). Because >5% of COCO person boxes are <64 px area, GT boxes smaller than a resolution-specific area threshold (1–5% of image area) are filtered out (Sec 5.1).

## Results
| Resolution | Clean AP (filtered) | Unfiltered AP | AP-AUC under attack, baseline | AP-AUC, adv-trained |
|---|---|---|---|---|
| 640 | 0.61 | 0.50 | 0.22 | 0.24 |
| 320 | 0.56 | 0.38 | 0.20 | 0.22 |
| 160 | 0.47 | 0.24 | 0.17 | 0.16 |
| 96 | 0.38 | 0.16 | 0.13 | 0.19 |
Sources: Table 5.1 (clean) and Table 5.2 (area under AP vs relative patch size 25–75%, p_box = p_hal = 0.5). 480 px ≈ 640 px throughout.
- With a patch in every box (p_box = 1, p_hal = 0), AP drops to **0.07 ± 0.02 at 75% relative size** for all resolutions (Sec 5.2, Fig 5.2a). Attack strength grows sharply with relative patch size; model differences are small for small patches and grow for large ones.
- 320 px beats 640/480 under large patches (≥45–55%); author suspects unadjusted strides.
- Adversarial training flattens the curve (helps large patches) but **lowers AP at small patches (~25%)** and lowers the 160 px model's AP-AUC (0.17 → 0.16); 96 px gains most (0.13 → 0.19), attributed to occlusion-style regularization (Sec 5.3, 6).
- Mostly plots; exact per-size AP only readable from figures.

## Adaptive-Attack Evaluation
None stated. Hardened models are evaluated "with the same parameterization as Figure 5.2(b)"; the text does not say patches were re-optimized against the hardened models, so this appears to be a non-adaptive (baseline-patch) evaluation of adversarial training — a known overestimate risk.

## Cost
YOLOv10n trained from scratch ×5 resolutions plus adversarial fine-tuning (100 epochs each); GPU. No timings.

## Relevance to the Project
Very close to our setting (COCO persons, small YOLO, Thys-style objectness patch). It gives a concrete protocol for patch size and resolution, plus a useful random-placement control (hallucinated patches). One caution from comparing definitions (my inference, not in the paper): Bayer sizes patches by the box's *shorter* side (usually width for standing people), while we size by person *height*. For a typical person box with width ≈ 0.4–0.5× height, our "25% of height" ≈ 50–60% of the shorter side — the range where Bayer already sees large AP drops. Our much smaller AP50 drop (0.736 → 0.693) may come from a weaker/less EOT-trained patch, from AP50 vs AP@[.5:.95], or from placement; worth checking before claiming the patch is weak.

## What This Means for Bad Triangle
1. **State the patch-size definition explicitly** and report both: % of person height and % of box shorter side (and patch area / box area). Sweep 10–75% so results line up with Bayer's 25–75% curve.
2. **Report AP@[.5:.95] alongside AP50** (Bayer and COCO convention); purifier/inpainting artifacts can hurt localization quality without hurting AP50.
3. **Resolution axis**: run each defense at the inference size actually used (YOLO default 640) and at least one reduced size (320); patches and defenses (median kernel, JPEG quality, purifier) behave differently with scale. Resize the patch with the image, not after.
4. **Small-box handling**: declare a GT filter (e.g. drop persons < 1% image area or <32 px height) or report per COCO size bucket; a patch can't be placed meaningfully on tiny persons and they dominate AP noise.
5. **Placement protocol**: deterministic centre placement for the main table + random-in-box placement as a robustness row; fix and publish the seed so every defense sees identical patched images.
6. **Hallucinated-patch control**: add p_hal-style random patches outside/overlapping persons to measure false positives and clean-region damage caused by defenses (e.g. blind patch-recover inpainting non-person regions).
7. **Adversarial-training row = adaptive**: if we add adv-training as a baseline defense, re-optimize the patch against the hardened model; also report small-patch and clean AP, since Bayer saw them drop.
8. **Area-under-curve summary**: report AP-AUC over relative patch size per defense (Table 5.2 style) in addition to the APDE mean/min — it captures the size dependence in one number.

## Open Questions
- Are hardened models attacked adaptively? Not stated.
- Strides not adjusted for low resolution; resolution-specific GT filtering makes cross-resolution comparison partly apples-to-oranges (author's own caveat, Sec 6).
- Single model (YOLOv10n), single class, 3 patches per model; no CIs beyond ± over patches.

## Evidence Confidence
pdf_verified — full chapter read (Sections 1–7, Tables 5.1–5.2, Figure captions) from the local proceedings PDF, read 2026-11-21. Figure values not extractable as text.

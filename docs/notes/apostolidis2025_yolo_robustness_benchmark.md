# Paper Review: Apostolidis & Papakostas 2025 (YOLO robustness survey) — FGSM/PGD and corruption sweep over YOLOv3 to YOLO11 on COCO; claims YOLOX is the most robust, but the attack setup is weak

## Citation
- Title: Delving into YOLO Object Detection Models: Insights into Adversarial Robustness
- Authors: Kyriakos D. Apostolidis, George A. Papakostas (MLV Research Group, Democritus University of Thrace)
- Venue/year: Electronics (MDPI) 14(8):1624, published 17 Apr 2025, open access CC-BY
- DOI: 10.3390/electronics14081624. PDF via mdpi-res.com.
- Code: none found (the paper has no code link; data statement points only to COCO)

## Problem
- Threat model: whole-image L-inf FGSM and PGD noise from ART, at eps 0.01/0.03/0.05/0.07/0.1 (on a [0,1] scale, so 0.1 ≈ 25/255). Also six Hendrycks-style corruptions: fog, pixelate, Gaussian noise, impulse noise, defocus blur, motion blur.
- The authors call it "black-box" (Sec 3.3). But FGSM/PGD are gradient attacks, and the paper never says whose gradients were used (no surrogate model is named). The threat model is therefore unclear.
- No patches. No adaptive or defense setting (all models undefended).
- Detectors (pretrained official weights, all sizes n-x where available):
  - YOLOv3 (official and ultralytics "v3u"), YOLOv4, YOLOv5u, YOLOX, YOLOR-CSP, YOLOv6, YOLOv7, YOLOv8u, YOLOv9, YOLO-NAS, YOLOv10, YOLO11.
  - No YOLO12 or YOLO26.

## Method
- A benchmark, not a defense. Each model is run on the 5,000 COCO val images, resized to 640x640.
- The mAP of the resized clean images is the "clean" baseline. Degradation = clean mAP minus attacked mAP, in absolute points (Tables 3-5).
- PGD settings: L-inf, max 10 iterations, step size alpha = 0.1 for EVERY eps (Table 1). With alpha far larger than eps (e.g. alpha 0.1 vs eps 0.01), each step jumps to the corner of the eps-ball. That makes it close to a repeated FGSM, not a tuned PGD.
- Extra analyses:
  - per object size (Table 6) and per class (Table 7);
  - a Sec 6 discussion attributing YOLOX's robustness to SimOTA, by elimination over its five changes from YOLOv3.

## Experimental Setup
- COCO val 5,000 images, 640x640, ART for the attacks, Hendrycks corruption package.
- Hardware, runtime and attack gradient source: not reported.
- No repeated runs and no confidence intervals (a limitation the authors acknowledge).

## Results
| Model (source) | Clean mAP (resized) | FGSM eps=0.1 drop | PGD eps=0.1 drop |
|---|---|---|---|
| YOLOv8nu (Tables 3, 4) | 33.8 | 11.3 | 7.8 |
| YOLO11n (Tables 3, 4) | 36.8 | 12.1 | 8.2 |
| YOLOv10n, NMS-free one2one (Tables 3, 4) | 36.1 | 10.8 | 7.4 |
| YOLOv8xu (Tables 3, 4) | 50.7 | 7.2 | 4.9 |
| YOLO11x (Tables 3, 4) | 51.6 | 6.5 | 4.0 |
| YOLOX-X (Tables 3, 4) | 35.4 (nominal 51.1) | 4.3 | 2.8 |
| YOLOX-S (Tables 3, 4) | 27.1 (nominal 40.5) | 5.6 | 3.8 |
| YOLOv3 official (Tables 3, 4) | 27.8 | 6.4 | 3.9 |

- Headline claim: YOLOX (especially -l/-x) is the most robust. Bigger models generally degrade less under the adversarial attacks, but not under corruptions. YOLOX's robustness is attributed to SimOTA (Sec 6-7).

My reading of these numbers (my analysis, not the paper's):
1. PGD is consistently WEAKER than FGSM for every model (e.g. v8nu 7.8 vs 11.3). A working PGD should be at least as strong as FGSM, so the attack is mis-configured or not white-box.
2. The drops are tiny for eps up to 25/255. Proper white-box L-inf attacks at 8/255 drive detectors to about 0 AP (Li et al. 2025 Table III). These results cannot be read as white-box robustness.
3. YOLOX's clean mAP after resizing collapses (51.1 -> 35.4), probably a preprocessing mismatch. Absolute-point drops then favor YOLOX. In RELATIVE terms YOLOX-X drops 12% under FGSM at 0.1, almost the same as YOLO11x (12.6%) and YOLOv8xu (14%).
4. Table 2's parameter column appears row-shifted (e.g. YOLOv8nu listed with 71.3M parameters), which suggests data-handling errors.

## Adaptive-Attack Evaluation
- Not applicable: no defense is evaluated.
- Even the basic attacks are weak and possibly non-white-box. No tuned step size, no stronger attacks; AutoAttack, APGD and Square were listed as future work (Sec 6 limitations).

## Cost
- Training: none (pretrained weights).
- Inference overhead: n/a.
- Benchmark cost: not reported. Small on GPU for single-step FGSM over 5k images per model.

## Relevance to the Project
- Its one data point on the YOLO26 question: YOLOv10n, the NMS-free one2one predecessor of YOLO26's head design, degrades about as much as YOLOv8n and YOLO11n (FGSM 0.1: 10.8 vs 11.3/12.1; PGD 7.4 vs 7.8/8.2).
  - In this (weak) setting, the NMS-free head gave no robustness advantage.
  - That is weak evidence against "the one2one head makes YOLO26 robust" and in favour of checking for a measurement artifact. Examples: confidence threshold or top-k handling of one2one outputs in our evaluation, whether the patch loss actually reaches the one2one head, and whether the patch was optimized on YOLO26 at all.
- Methodology lessons for Bad Triangle, as cautionary examples:
  - report relative and absolute drops;
  - verify clean mAP matches nominal before comparing models;
  - sanity-check that PGD >= FGSM;
  - state the gradient source.
  Our YOLO26 16% figure needs the same checks.
- Not useful for hardening.

## Bad Triangle Plugin Fit
- Plugin kind: evaluation-method / dataset-style benchmark. Corruption plus FGSM/PGD sweep across ultralytics models.
- Effort: S. We already have the attack machinery. Adding Hendrycks corruptions and a model sweep is easy.
- CPU ok? Yes for n-models on a few hundred images (FGSM is one gradient step).
- Needs: the imagecorruptions package (Hendrycks), ultralytics weights for v8n/11n/10n/26n.
- Colab feasibility: trivially feasible. A full 5k-image sweep over the n/s models takes minutes to an hour on a T4 (my estimate).

## Open Questions
- What were the gradient source and the exact ART detector wrapper? Neither is stated.
- Do the rankings hold under properly tuned white-box PGD, or for patches?
- Does YOLOX's advantage survive once its clean-mAP preprocessing issue is fixed?

## Evidence Confidence
pdf_verified (full MDPI PDF read: Sections 1-3 and 5-7 in full, Section 4 YOLO history skimmed; Table 5 text layer garbled so its per-model values were not used), read 2026-11-21.

# Paper Review: OODSmoother / SemPrior — two-loss adaptive attack breaks SAC & PatchZero; color-prior masking helps

## Citation
- Title: Defending Object Detectors against Patch Attacks with Out-of-Distribution Smoothing
- Authors: Ryan Feng, Neal Mangaokar, Jihye Choi, Somesh Jha, Atul Prakash (U. Michigan, U. Wisconsin)
- Venue/year: arXiv preprint, v1 2022, v2 6 Dec 2024. No venue is named in the arXiv text.
- arXiv: 2205.08989
- Code: none found. The paper says code "will be released upon acceptance" and is in the supplementary material (Sec. 7); a web search found no public repo.

## Problem
- Threat: one small, contiguous patch region per image, arbitrary pixel values; white-box attacker who knows the model AND the defense (Sec. 3.2). The defender cannot retrain the detector.
- Attack used: per-image Mask PGD (square patches 75x75, 100x100, 125x125; on CARLA, predefined masks). Not a universal or physical patch. Goals include hallucination, disappearance, and misclassification (Sec. 3.5).
- Detector: Faster R-CNN R50 only (torchvision COCO weights; VOC-trained; Armory CARLA model).

## Method
1. OODSmoother framework (Sec. 3): any patch-removal defense = OOD oracle (scores how unnatural each pixel is: SAC's U-Net, PatchZero's PSPNet, an entropy map, ...) + OOD smoother (mask to black or mean colour, inpaint). The detector then sees the smoothed image.
2. Adaptive attack (Sec. 4.2, Fig. 2): do not rely on end-to-end BPDA alone. Maximize L_obj_det(x+p) + lambda * L_patch_seg, with L_patch_seg = -||ood(x+p)||_2, i.e. separately push the oracle to call every pixel in-distribution while attacking the detector on the un-smoothed image. 1000 steps, step size 0.002. (Lambda value not reported.)
3. SemPrior defense (Sec. 5), two hand-crafted oracles, OR'd together, masked pixels set to black:
   - Color-histogram oracle: B x B x B colour histogram (B = 16). Mark a colour bin as OOD if the image has more pixels in it than mu = k standard deviations above the training-set mean for that bin (k = 6 COCO, 8 VOC, 4 CARLA), but only if the bin's mean count exceeds nu (10 / 5 / 25). Every pixel in a flagged bin is masked.
   - HSV oracle: sliding window t = 9 on the hue channel. Flag a pixel if the window holds more than 11 distinct hue bins AND the pixel saturation > 60/255.
   - Optionally composed with SAC's oracle ("OURS + SAC").
4. Attacking SemPrior: the oracles are non-differentiable, so the authors train U-Net surrogates (SAC architecture; 30% natural / 70% images with a random-colour 100x100 square; 5 epochs, Adam 1e-4) to mimic each oracle, and use them for BPDA inside the two-loss attack (Sec. 5.4, 6.1).

## Experimental Setup
- COCO, Pascal VOC (07+12 train, 07 test), CARLA (Armory hallucination/disappearance splits); 1000 evaluation images, following SAC.
- Metrics: COCO-style 101-point box mAP and mAP@0.5, all classes (not person-only).
- SAC and PatchZero with their default settings.

## Results
| Setting | Number | Source |
|---|---|---|
| SAC, COCO mAP50, 100x100 patch: clean / original BPDA (200 steps) / two-loss attack | 0.618 / 0.536 / 0.062 | Table 1 |
| PatchZero, VOC mAP50, 100x100: clean / original BPDA / two-loss | 0.767 / 0.689 / 0.070 | Table 1 |
| COCO mAP50, 100x100, two-loss adaptive: SAC / SemPrior / SemPrior+SAC | 0.062 / 0.224 / 0.449 | Table 2 |
| COCO clean mAP50: SAC / SemPrior / SemPrior+SAC | 0.618 / 0.569 / 0.568 | Table 2 |
| VOC mAP50, 100x100 adaptive: PZ / SemPrior / SemPrior+SAC | 0.070 / 0.421 / 0.683 | Table 2 |
| CARLA mAP50 adaptive: SAC / PZ / SemPrior | 0.035 / 0.156 / 0.316 (= its clean value) | Table 3 |
| Transfer, VOC 100x100: SAC-crafted attack on SemPrior | 0.514 | Table 4 |
| PatchZero stage-2 training cost | ~25 h/epoch VOC, 21 h CARLA on 2x RTX 3090 | Sec. 7 |

## Adaptive-Attack Evaluation
- Yes; adaptive evaluation is the paper's main contribution. The two-loss attack (attack the localizer directly, plus the detector) cuts SAC on COCO from 0.536 to 0.062 mAP50, versus the authors' own BPDA. Even plain BPDA with 1000 instead of 200 steps already drops SAC to 0.257 (Table 1).
- SemPrior is attacked with the same two-loss strategy through trained U-Net surrogates. Caveat: robustness depends on how well the surrogate mimics the hand-crafted oracle. A weak surrogate gives weak gradients, so SemPrior's numbers may overstate its robustness; there is no gradient-free or EOT check. Its CARLA adaptive mAP exactly equals its clean mAP (0.316), which is suspicious.
- An obvious adaptive attack against colour priors is to constrain the patch to common, low-saturation colours. It is not tested, although the paper notes the attack shifts colours (Fig. 3).

## Cost
- SemPrior: histogram + sliding-window hue counting, no training (only threshold calibration on training-set statistics). Latency not reported, but it is cheap pixel arithmetic.
- The attack: 1000 PGD steps per image through Faster R-CNN plus the segmenter; GPU time not reported.

## Relevance to the Project
- Most important for our evaluation, not as a defense: our adaptive attacker should include a separate "evade the localizer" loss term for every masking/inpainting defense (blind patch-recover, SAC, ASD-style DWT mask, ObjectSeeker is different). End-to-end BPDA alone underestimates attack strength by about 5-9x on SAC (Table 1).
- Use 1000+ steps; 200 steps clearly under-attacks (Table 1).
- Directly warns that our planned SAC build will look much better than it is if we only test it with BPDA.
- SemPrior is a cheap CPU defense for our universal patch, which (like most unconstrained patches) is saturated and multi-hued, but it is easy to evade by a colour-constrained patch.
- Not tested on YOLO, person-only AP, or universal patches.

## Bad Triangle Plugin Fit
- (a) Attack plugin: "two-loss localizer-evasion" term inside the adaptive attacker. Effort S-M (needs a differentiable localizer or a trained surrogate). CPU ok for small runs.
- (b) Preprocess plugin: SemPrior colour-histogram + HSV masker, composable with other localizers (OR of masks), feeding our inpainting recover step instead of black fill. Effort S, CPU yes. Needs COCO per-bin histogram statistics (one pass over the COCO person images).

## Open Questions
- How do SemPrior thresholds behave on COCO person crops with bright clothing (false-positive masking of real people)?
- Is a colour-constrained (natural-palette) patch enough to defeat SemPrior completely?
- Value of lambda in the two-loss attack, and sensitivity to it: not reported.
- Does the two-loss result carry over to universal patches, which are weaker than per-image Mask PGD?

## Evidence Confidence
pdf_verified (full arXiv v2 text read via pdftotext, Tables 1-4, Sec. 3-7), read 2026-11-21.

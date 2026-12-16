# Paper Review: RLID — learned patch localizer + inpainter as a preprocessing defense

## Citation
- Title: Defending Adversarial Patches via Joint Region Localizing and Inpainting
- Authors: Junwen Chen, Xingxing Wei (Beihang University)
- Venue/year: arXiv preprint, July 2023 ("Preprint submitted to Elsevier"); no published venue stated in the PDF
- arXiv: 2307.14242 (v1)
- Code: none found (no code link in the paper)

## Problem
- Threat: a visible, unbounded patch pasted on the object (2-5% of the image) that causes misclassification or missed/wrong detections.
- Attacks used: AdvP (Brown et al.), LaVAN, and "Meaningful Stickers" (MS, Wei et al. 2022, real sticker images placed at searched positions).
- Models: classifiers ResNet-50, VGG19, Inception-V3 (GTSRB traffic signs); one detector, **YOLOv4** (TT100K traffic signs). No person detection, no YOLOv5+.
- Attacker is non-adaptive in the main results (Sec 4.4 says so explicitly); one BPDA test on classification only.

## Method
Preprocessing network "Region Localizing and Inpainting Defense" (RLID), trained as a GAN generator (Fig. 2):
- Shared encoder: 8 ResBlocks without BatchNorm, channels growing 64 -> 256 (Sec 3.2.1).
- Patch Region Localizing (PRL), two decoders (Table 1, ResBlocks + CBAM attention + nearest upsampling, sigmoid output):
  - region branch: predicts the patch mask from "abnormally high" deep-feature activations (motivated by Feature Norm Clipping, Yu et al. 2021);
  - edge branch: predicts patch boundary lines (appearance inconsistency; inspired by MFCN splicing localization). Final mask = combination; edge result is filled before use.
- Patch Region Inpainting (PRI), decoder of PCN blocks (Table 2): Probabilistic Context Normalization fills the masked area by renormalizing it to the mean/std of a **dilated ring around the patch** (Eqs. 3-5), not the whole image, then a decoder completes it; tanh output.
- Losses: PRL uses a weighted L1 "hole" loss on region + edge masks (Eqs. 6-7; reweighted because the patch is <3% of pixels). PRI uses L1 + feature-matching loss on pretrained VGG19 feature maps with larger weights on deeper layers (Eq. 8) + GAN loss + another term (Eq. 9; coefficients not given in text).
- Training (Sec 3.2.4): 4 alternating stages — train a copy encoder + PRL with hole loss; train encoder + PRI with masks from PRL; freeze and fine-tune PRL; freeze and fine-tune PRI.
- Needs paired data: adversarial image, clean image, and ground-truth patch mask/edges.

## Experimental Setup
- GTSRB: 2,500 largest train images, 800 test images, 43 classes, resized/padded to 256x256 (Sec 4.1).
- TT100K detection: 546 train / 50 test images, 10 classes, crops around signs, 416x416.
- Patch size: 2/3/5% (classification), 3% (detection). Batch size 4 (cls) / 2 (det). AdvP/LaVAN: 100 iterations; Table 4 uses a per-image patch rather than a universal one.
- Baselines: Digital Watermarking (DW), LGS, PatchGuard (PG), Feature Norm Clipping (FNC); for detection only LGS.
- Metrics: top-1 accuracy, mAP, SSIM, PSNR. Defense trained on adversarial examples from the same attacks it is tested on.

## Results
| Setting | No defense | Best baseline | RLID | Source |
|---|---|---|---|---|
| Classification, avg over 3 models x 3 attacks, 5% patch | not summarized | FNC 67.18%, LGS 64.50%, DW 46.46% | 87.14% | Sec 4.2.1 text / Table 3 |
| ResNet-50, 2/3/5% patches, avg | - | PG 80.98%, LGS 80.19% | 90.34% | Sec 4.2.1 / Table 4 |
| YOLOv4 TT100K mAP, clean 0.89: MS | 0.18 | LGS 0.07 | 0.51 | Table 9 |
| YOLOv4 AdvP | 0.22 | LGS 0.27 | 0.44 | Table 9 |
| YOLOv4 LaVAN | 0.25 | LGS 0.10 | 0.45 | Table 9 |
| BPDA + AdvP, ResNet-50 | 4.38% | LGS 77.37% | 89.38% | Table 7 |
| BPDA + LaVAN, ResNet-50 | 8.75% | LGS 68.50% | 88.00% | Table 7 |
| Image quality (avg) | - | - | SSIM 0.9591, PSNR 27.79 | Tables 5-6 |
- Ablation (Table 8, AdvP 5%, ResNet-50; the table text is misaligned in extraction, values read in row order): w/o inpainting (black fill) 73.88%; w/o dilation 87.38%; w/o region branch 91.75%; full 92.88%.
- Detection recovery is only partial: mAP 0.47 average vs 0.89 clean. Authors say the defense weakens on large images with small targets (Sec 4.6.2).
- Generalization caveat (Sec 4.2.1): works on a different attack with similar patch shape, but "if the shape of the patches is far from the ones in the training set or the patch edges are smoother, the defensive effect will be greatly reduced." No numbers given.

## Adaptive-Attack Evaluation
- Partial. Sec 4.4 / Table 7: AdvP and LaVAN combined with BPDA against ResNet-50 + RLID; accuracy stays ~88-89%.
- Weaknesses of that test: classification only (no detector); BPDA is meant for non-differentiable steps, but RLID is a fully differentiable network, so a direct end-to-end white-box gradient attack is possible and stronger — not tried. No attack that optimizes the patch to evade the localizer (e.g., smooth edges, low feature norm), even though the paper itself admits smoother edges hurt it. No EOT, no physical test. Number of attack iterations for BPDA not reported.

## Cost
- Inference: one encoder + 3 decoders per image; runtime/FLOPs not reported.
- Training: needs paired clean/adversarial images + masks; ~11 epochs to 90% accuracy, peak at epoch 77, authors suggest 20 epochs (Sec 4.3, Fig. 5). GPU type and wall time not reported.

## Relevance to the Project
- Same family as the lab's existing blind/oracle patch-recover (inpainting) plugin; RLID is a "learned blind localizer + context-aware inpainter" version of it.
- Evidence is weak for our setting: tiny test set (50 detection images), traffic signs, YOLOv4, 3% patches. Our patches are 25% of person height on COCO — much bigger, and naturalistic/smooth-edge patches are exactly the stated failure mode.
- Useful ideas to borrow cheaply: (1) fill masked region using statistics of a dilated ring around it rather than the whole image (Eqs. 3-5, ablation +~5 points); (2) feature-norm "abnormal activation" cue for localization, which can be computed from YOLOv8 backbone features with no training.
- Lesson for fair evaluation: report detector mAP after inpainting, plus a white-box end-to-end attack through the purifier (it is differentiable), not just BPDA-identity.

## Bad Triangle Plugin Fit
- Kind: preprocess / patch-recover (blind localize + inpaint).
- Effort: L for full RLID (no code, GAN training, paired data generation); S for borrowing the dilated-ring normalization fill into the existing inpainting plugin.
- CPU ok? Inference probably yes at 640 px (small conv net, unmeasured); training needs Colab GPU.
- Needs: generator of paired (clean, patched, mask) person images from our patch library; VGG19 weights; a detector-specific adaptive attack (end-to-end gradients through RLID + YOLO).

## Open Questions
- Does the localizer generalize to unseen patch styles/shapes (naturalistic, printed, large)? Paper says it degrades; unquantified.
- Is the BPDA result meaningful when exact gradients exist? What happens under full white-box PGD/EOT through RLID + YOLO?
- Inference latency at 640x640?
- What are the Eq. 9 loss coefficients and the missing fourth loss term?

## Evidence Confidence
pdf_verified (full arXiv v1 text read via pdftotext; Tables 3, 5, 6, 8 partially garbled in extraction, so per-cell values there are not quoted except where confirmed by text), read 2026-11-21.

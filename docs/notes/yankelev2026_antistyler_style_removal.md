# Paper Review: AntiStyler — training-free patch masking via "style removal" with a VGG-19 style-transfer loss

## Citation
- **Title:** AntiStyler: Defending Object Detection Models Against Adversarial Patch Attacks Using Style Removal
- **Authors:** Idan Yankelev, Edita Grolman, Yarin Yerushalmi Levi, Amit Giloni, Omer Hofman, Toshiya Shimizu, Yuval Elovici, Asaf Shabtai (Ben-Gurion Univ. / Fujitsu)
- **Venue / Year:** CVPR 2026, pp. 27936–27945
- **arXiv / DOI:** no arXiv ID found. CVF open access: openaccess.thecvf.com/content/CVPR2026/html/Yankelev_AntiStyler_..._CVPR_2026_paper.html (paper + supplementary)
- **Code:** https://github.com/IdanYankelev/AntiStyler. It holds a single demo notebook `AntiStyler_Demo.ipynb` (Faster R-CNN + VGG-19), with no eval scripts and no attack dataset. The supplement says the attack dataset is "available upon request".

## Problem
- **Threat:** localized adversarial patches against object detectors. Covers both hiding/misdetection attacks (Google patch, M-PGD, DPatch, Thys printable "OBJ/UPPER/CLS-DET", T-SEA, naturalistic patches) and creation attacks (APRICOT).
- **Digital and physical:** digital on COCO and INRIA; physical on APRICOT and Superstore (printed patches).
- **Attacker knowledge:** the main evaluation uses non-adaptive patches (white-box against the detector, defense unknown). §5.4 adds black-, gray- and white-box adaptive variants.
- **Detectors:** the main paper uses Faster R-CNN R50-FPN and DETR R50. Supplement Table 7 adds RT-DETR2, SSD, YOLO3, YOLO4 and **YOLO11 (Ultralytics)**.

## Method
The pipeline is a pure preprocessing step with no training (§4, Fig. 2):
1. **Pad.** Resize the image to 600×600 (demo code) and add a 10-px border of uniform-random pixels. The padding guarantees that some "random style" exists even in benign images.
2. **Style removal (SR).** One optimization step on the output image, using a Gatys-style loss with the style term negated: `L_SR = α·L_content − β·L_style` (Eq. 5). The style image is random noise. Backbone: ImageNet VGG-19, with style layers conv1–conv5 and content layer conv4. α:β = 1:1000, **1 step** (§5.1).
3. **Filter.** Compute `|AntiStyled − PaddedInput|` and keep pixels at or above the τ-quantile of change (Eq. 6–8). Strip the padding.
4. **Enhance.** Dilate (k=11), erode (k=11), mean-smooth (k=51), threshold (0.5), then dilate again (k=11).
5. **Mask.** Zero out the masked pixels and pass the image to the detector.

Hyperparameters are tuned **per dataset** on attacked validation images (Supp §2.1.5):
- COCO: τ=0.99, smoothing k=51, threshold 0.5
- INRIA: τ=0.9575, smoothing k=5, threshold 0.6
- Superstore: τ=0.94
- APRICOT: τ=0.99, threshold 0.1

Supp §2.1.4 uses seed 123.

**Where the demo code differs from the paper (official notebook):**
- The style image is `torch.randn` (Gaussian). The paper says uniform [0,1).
- The final mask is applied to the *AntiStyled* image, not the original input as §4.4 states.
- If the mask is empty, the original image is returned unchanged.

## Experimental Setup
- **Datasets:** COCO (~300 ART-generated patches per attack, placed on the highest-confidence object and sized at 30–50% of min(bbox side)). INRIA (288 test images, with one patch per person). APRICOT (138 test images). Superstore (600 test images).
- **Attacks:** Google, M-PGD and DPatch are ART defaults. T-SEA, Thys printable and naturalistic patches use the original authors' released patches.
- **Metric:** COCO-API mAP@0.5. "Adv" columns count only images where the attack fooled the undefended model; "Mean" averages benign and adv (§5.2).
- **Baselines:** ObjectSeeker, PAD, DIFFender, NutNet, KDAT. The supplement adds LGS, Grad-Defense, SAC and NAPGuard.
- **Hardware:** RTX 3090, Torch 1.13, ART 1.15.1.

## Results
| Setting (source) | Undefended (benign / adv) | AntiStyler (benign / adv) |
|---|---|---|
| COCO, Faster R-CNN, Google (Tab. 1) | 51.6 / 16.6 | 51.6 / 32.5 |
| COCO, Faster R-CNN, M-PGD (Tab. 1) | 45.8 / 22.3 | 45.8 / 38.0 |
| COCO, Faster R-CNN, DPatch (Tab. 1) | 49.4 / 23.0 | 48.9 / 38.3 |
| COCO, DETR, Google (Tab. 1) | 52.8 / 30.8 | 53.0 / 41.7 |
| INRIA, Faster R-CNN, Thys OBJ (Tab. 4) | 94.9 / 45.6 | 95.8 / 82.0 |
| INRIA, Faster R-CNN, T-SEA B-Patch (Tab. 4) | 94.9 / 17.6 | 95.8 / 94.9 |
| **INRIA, YOLO11, Thys OBJ (Supp Tab. 7)** | 85.4 / 44.2 | 82.4 / 52.0 |
| **INRIA, YOLO11, Thys UPPER (Supp Tab. 7)** | 85.4 / 30.1 | 82.4 / 53.2 |
| **INRIA, YOLO11, naturalistic P1–P3 (Supp Tab. 7)** | 40.3 / 38.1 / 36.0 | 39.1 / 35.2 / 33.3 (slightly worse) |

- **Timing (Tab. 1):** 92.7 ms per image (Faster R-CNN) and 85.6 ms (DETR), against 43.2 ms and 39.3 ms undefended. On the same setup DIFFender took about 7,600 ms and PAD about 55,000 ms.
- **What worked:** benign mAP is essentially unchanged. The method works best on noisy, high-frequency patches (T-SEA, Thys) and with two-stage detectors and DETR.
- **What stayed weak:**
  - Naturalistic patches (P3: 57.3 on Faster R-CNN; P1–P3 below undefended on YOLO11).
  - YOLO11 gains are much smaller than for Faster R-CNN, and benign mAP drops 3.0.
  - Large patches covering key object parts (§6 limitation).
  - APRICOT: second to PAD (Fig. 4).
  - Backbone choice matters: EfficientNetV2 is clearly weaker (Tab. 2).

## Adaptive-Attack Evaluation
- **Partial.** §5.4, Table 5 and Supp §2.1.3 use M-PGD (ART defaults) on COCO with Faster R-CNN at three levels:
  - **Black-box:** TV-smoothed patch, Eq. 14. Undefended 23.4 vs defended 30.5.
  - **Gray-box:** attack differentiates through the AntiStyle step only. 22.3 vs 28.2.
  - **White-box:** full pipeline with "Gradient Approximations (GAPs)" for the thresholds. 18.7 vs 23.9.
- **Takeaway:** under a full-knowledge attacker the gain shrinks to about +5 mAP. The defense helps but is far from robust.
- **Not done:**
  - No EOT over the random padding or random style image. The gray-box text concedes per-iteration randomness, which is a classic source of gradient obfuscation.
  - No attack that adds a "low-style" or naturalistic prior together with the full pipeline.
  - No iteration or budget sweep.
  - No adaptive test on YOLO.
- The paper does not say exactly which GAP was used (BPDA identity vs STE).

## Cost
- 85–93 ms per image on an RTX 3090 (Tab. 1). That is one VGG-19 forward/backward at 600×600 plus cheap morphology.
- No training. Weights are torchvision VGG-19 only.
- CPU timing is **not reported**; it needs a local measurement on a 4-core CPU. One VGG-19 fwd+bwd at 600² should be feasible but not real-time (my expectation, not verified).

## Relevance to the Project
- **YOLOv8n (90% person suppression):** our universal patch is a high-frequency, PGD-style patch, the kind AntiStyler masks best (T-SEA / Thys-like). It should recover persons on the non-adaptive baseline, which makes it a good "cheap preprocess" comparison point.
- **YOLO11n:** this is the only paper of the three with **any YOLO11 numbers** (Supp Tab. 7, INRIA, transferred patches). Cite it for "gains on YOLO11 are modest (OBJ +7.8, UPPER +23.1 mAP; benign −3.0)".
- **YOLO26n:** not tested. It is a preprocess step, so it is architecture-agnostic, but our YOLO26 attack is already weak (16.3%), so expected headroom is small.
- **Cite for:** a fast, training-free patch-masking baseline; the ~5 mAP white-box residual gain (Tab. 5) as evidence that cheap masking defenses partly collapse under adaptive attack; and DIFFender's measured cost on detection (7.6 s per image, Tab. 1).

## Bad Triangle Plugin Fit
- **Kind:** `recover` / `preprocess`. It produces a mask, then zero-fills. It slots next to `blind_patch_recover`, and its mask could feed our existing inpainting recover step, which the authors list as future work in §7.
- **Effort:** **S.** About 100 lines ported from the notebook (AntiStyle loss, quantile mask, max-pool morphology). Expose τ, kernels and threshold, and tune them on an attacked validation split separate from the 282-image eval set.
- **CPU:** yes (torch + torchvision VGG-19 weights).
- **Needs:** code from the notebook (no license file seen in the repo listing; check before vendoring); VGG-19 ImageNet weights; no training data.
- **Adaptive eval plan:** run our `eot_pgd` through the full pipeline. Use BPDA (identity or STE) through the quantile and threshold steps, and take EOT over the random padding and random style draws (≥8 samples per step). Also run a gray-box variant that only differentiates through the SR step. Report clean mAP50, non-adaptive mAP50 and adaptive mAP50.
- **Compared with our defenses:** more targeted than jpeg/bit_depth/median (it removes the patch region instead of filtering globally). Cheaper than the DPC-UNet purifier. Same family as blind_patch_recover but with a different localizer.

## Open Questions
- Does it hold on Ultralytics letterboxed 640 inputs? The code resizes to a square 600, which distorts the aspect ratio.
- Sensitivity to τ when patches are small (our person patches) versus 30–50% of the bbox in their COCO setup.
- Does zero-filling a person's torso still suppress YOLO person detection (the occlusion problem)? Compare mask+inpaint against mask+zero.
- Which "GAP" was used in the white-box attack, and how many iterations?

## Evidence Confidence
pdf_verified. I read the full main paper (local CVF PDF, §1–7, Tables 1–5) and the full CVF supplementary (§1–3, Tables 6–8, hyperparameters, adaptive-attack details), and inspected the official README and demo notebook code. Date read: 2026-11-19.

# Paper Review: Jedi — local-entropy heat map + sparse autoencoder mask completion + inpainting

## Citation
- **Title:** Jedi: Entropy-based Localization and Removal of Adversarial Patches
- **Authors:** Bilel Tarchoun, Anouar Ben Khalifa, Mohamed Ali Mahjoub, Nael Abu-Ghazaleh, Ihsen Alouani
- **Venue / Year:** CVPR 2023 (pp. 4087–4095)
- **arXiv:** 2304.10029 (v1, 20 Apr 2023). Supplementary is a CVF zip.
- **Code:** https://github.com/ihsenLab/jedi-CVPR2023
  - The **core is MATLAB** (`jedi.m`, `autoencoder_train.m`). Python is used only for evaluation (darknet YOLOv2/3/4).
  - Pretrained autoencoders on Google Drive cover only **224×224** (ImageNet/VOC) and **320×240** (CASIA) inputs.
  - Also includes `adaptive_attack/le_attack.py` (the low-entropy attack).

## Problem
- **Threat model:** universal, physically realisable patches. Classification (ImageNet, VOC) and person detection (CASIA, INRIA).
- **Digital only:** pre-generated patches pasted onto images. There is no physical capture experiment; a demo video is in the supplementary.
- **Detection side:** the attack is hiding (person detection suppressed).
- **Knowledge model:** non-adaptive for the main results. Sec. 6 adds two attacks the authors call "adaptive".
- **Detectors:** **YOLOv2, YOLOv3, YOLOv4** (darknet), per supp Tables 5–6. Main Table 3 uses YOLOv2 (CASIA, via supp Table 2). Classifiers: VGG-16/19, ResNet-18/50/101, InceptionV3.

## Method
1. **High-entropy kernels (Sec. 3.1):** slide a window and compute Shannon entropy to build a heat map.
   - Window = **1% of the image's largest side, minimum 8 px**. Stride = half the window (supp Sec. 1, Table 1).
   - Dynamic threshold thr = μ_clean + (w_tolerance + w_image)·σ_clean (Eq. 1). μ_clean and σ_clean come from **known-clean images of the target domain**; w_image adapts to the current image.
   - Scattered clusters are filtered out, because natural high-entropy regions are mostly edges.
2. **Mask completion (Sec. 3.2):** a **sparse autoencoder** whose input is the full-image-size kernel map, with **one hidden layer of 100 units**, sparsity proportion 0.15 and sparsity regularisation 4. Output is the patch mask.
   - It is trained on synthetic masks of "likely patch positions, sizes and shapes" for that image size.
3. **Removal (Sec. 3.3):** coherence-transport inpainting (Bornemann & März, "inpaintBCT").
- **Training needed:** only the tiny AE (masks only, no adversarial images) plus clean entropy statistics per domain.
- **Prior knowledge:** the code hard-codes patch and clean entropy means and standard deviations (e.g. clean mean 2.75–3.47 bits).

## Experimental Setup
- **Data:** ImageNet and Pascal VOC 07 (classification); CASIA gait (indoor) and INRIA (outdoor) for person detection.
- **Patches:** Brown et al. Adversarial Patch and LaVAN (classification). Thys et al. YOLO patch (trained on Wildtrack) and the Naturalistic Patch (detection).
- **Metrics:** accuracy or AP, plus three new metrics: **patch detection rate** (IoU > 0.5 with the true patch), **recovery rate** (share of successful attacks undone) and **lost-prediction rate** (correct outputs broken by the defence).
- **Baselines:** LGS and Jujutsu (classification only). Certified defences for reference: De-randomised Smoothing, PatchGuard, Smoothed ViT, ViP and PatchCleanser.

## Results
| Setting (Table / supp) | Clean | Attacked | Jedi | Patch det. | Recovery |
|---|---|---|---|---|---|
| ImageNet, ResNet-50, Brown patch (T2, supp T3) | 74.10% | 39.26% | 64.34% | 85.31% | 66.95% |
| VOC07, ResNet-50 (T2, supp T4) | 72.17% | 26.94% | 66.40% | 92.62% | 82.74% |
| CASIA, YOLOv2, Thys patch (T3, supp T5) | 91.47 AP | 39.60 | **88.21** | 95.31% | 94.38% |
| CASIA, YOLOv3, Thys patch (supp T5) | 92.47 | 20.31 | 76.17 | 95.31% | 79.98% |
| **INRIA, YOLOv2, Thys patch** (T3, supp T6) | 51.11/53.22* | 12.17 | **28.03** | **38.80%** | 41.88% |
| INRIA, YOLOv3, Thys patch (supp T6) | 81.51 | 41.80 | 53.07 | 38.80% | 43.61% |
| INRIA, YOLOv2, Naturalistic (supp T6) | 51.11 | 33.04 | 47.04 | 56.56% | 68.39% |

\*Main Table 3 reports 53.22; supp Table 6 reports 51.11.

- **Localisation (Table 1):** Jedi 87–93% on ImageNet, VOC and CASIA, versus LGS 34–57% and Jujutsu 11–19%.
  - On **INRIA, Jedi is worse than LGS: 38.80% vs 73.11%.** The main text labels this row "[13]" (Naturalistic); supp Table 6 gives 38.80% for the Thys patch.
- **Weak spot:** outdoor, high-entropy scenes such as INRIA, the domain closest to ours. Entropy thresholds need per-dataset tuning; PAD's authors had to tune Jedi per patch.
- **Independent result (PAD supp Table 2), YOLOv8n on INRIA:**
  - Jedi gives OBJ 57.63, OBJ-CLS 64.35, Upper 58.13, versus undefended 56.74 / 75.30 / 65.77. That is **no help, or worse**, on Thys-style patches.
  - It does help on naturalistic P2–P6 (e.g. P6 69.51 vs 50.06).

## Adaptive-Attack Evaluation
- **Partial.**
  1. **Naturalistic GAN patch** (Sec. 6.1). It is not defence-aware, so it is a distribution-shift test, not an adaptive attack. Jedi still recovers it on CASIA/INRIA (Fig. 9; supp T6).
  2. **Entropy-budgeted patch** (Sec. 6.2, Alg. 1). Patch training is paused every n iterations and entropy is reduced by greedy colour-merging (variable neighbourhood search) until H(δ) ≤ ε. Tested only on **VOC07 classification**. With entropy limits of 7 and 5 the patch partly evades Jedi, but ASR falls from **64% to 8%** (Fig. 11).
- **Not tested:** gradient-based attacks through Jedi (BPDA/STE through the entropy threshold, the AE or the inpainting); EOT; detection-task adaptive attacks; a differentiable soft-histogram entropy penalty in the loss. The authors call entropy non-differentiable, which is a gradient-free choice rather than evidence of robustness.
- **Inference (ours):** the "low entropy kills the attack" result rests on one projection method and one classification task.

## Cost
- **Inference:** sliding-window entropy, a 1-hidden-layer AE and classical inpainting. CPU-friendly in principle.
- **Runtime:** absolute time is **not reported**. It is described as "comparable time per frame" to PatchCleanser 2×2 and about **10× faster** than PatchCleanser 6×6 (Sec. 7).
- **Training:** the AE is trained on synthetic masks, which is cheap, but **one AE per input resolution**. Clean entropy statistics are needed per domain.
- **No GPU needed.**

## Relevance to the Project
- **YOLOv8n:** PAD's measurement shows Jedi fails on Thys-style (OBJ/Upper) patches, the closest analogue to our universal person-suppression patch. Expect weak results on YOLOv8n/YOLO11n unless our patch has very high entropy.
- **YOLO11n / YOLO26n:** not tested. Jedi is a model-agnostic preprocessor. On YOLO26 the attack itself is weak (16.3%), so no defence conclusion is possible yet.
- **Cite it for:**
  - The entropy cue for localisation.
  - New metrics: patch detection rate, recovery rate and lost predictions. These are worth adopting next to mAP50.
  - The idea of an entropy-budget adaptive attack.
  - An example of "adaptive" evaluation that is not gradient-based.

## Bad Triangle Plugin Fit
- **Kind:** recover (blind localiser → inpaint). It overlaps heavily with `blind_patch_recover`.
- **Effort:**
  - **S** for an entropy-heat-map localiser in Python (`skimage.filters.rank.entropy` or numpy), feeding our existing inpainter.
  - **M** for a full port: rewrite the MATLAB sparse AE, retrain it for 640×640 letterboxed inputs, and find a BCT inpainting equivalent. OpenCV Telea/NS is a substitute, not identical.
- **CPU ok?** Yes.
- **Needs:** clean COCO-person entropy statistics (cheap) and synthetic patch masks for the AE. There are no released weights for our resolution.
- **Adaptive evaluation to add:** a differentiable soft-entropy penalty plus a TV term in our patch loss, BPDA through the mask, and a sweep of the entropy budget against suppression rate. That reproduces Sec. 6.2 properly on detection.

## Open Questions
- What is the entropy of our universal YOLOv8 patch versus COCO person crops? That number decides whether Jedi-style localisation can work at all.
- How large is the false-positive mask rate on cluttered COCO scenes (lost predictions)?
- Does the AE add anything over simple morphology or SAC-style square completion?
- Why the INRIA inconsistencies (clean AP 53.22 vs 51.11; patch label [13] vs [21])?

## Evidence Confidence
- **pdf_verified.** Read the full arXiv v1 text: Sec. 1–7, Tables 1–4, Alg. 1. Also read the CVF supplementary PDF (Sec. 1–7, Tables 1–7), the official repo README and the `jedi.m` header. Read on 2026-11-19.

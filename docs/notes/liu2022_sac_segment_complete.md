# Paper Review: SAC — learned patch segmenter + robust square "shape completion", then mask the patch out

## Citation
- **Title:** Segment and Complete: Defending Object Detectors against Adversarial Patch Attacks with Robust Patch Detection
- **Authors:** Jiang Liu, Alexander Levine, Chun Pong Lau, Rama Chellappa, Soheil Feizi (JHU, UMD)
- **Venue / Year:** CVPR 2022
- **arXiv:** 2112.04532 (v2, 2 May 2022)
- **Code:** https://github.com/joellliu/SegmentAndComplete (official PyTorch; README ships a COCO checkpoint `ckpts/coco_at.pth` and a drop-in `PatchDetector` API with a `bpda=True` flag)
- **Dataset release:** APRICOT-Mask (pixel masks for APRICOT), https://aiem.jhu.edu/datasets/apricot-mask

## Problem
- **Threat model:** one square patch per image, **image- and location-specific, untargeted** (the paper calls this strictly stronger than universal, location-invariant patches). ε = 1 inside the patch (pixels can be set to anything). Patch losses can cause hiding, misclassification and spurious detections. The attack is not hiding-only (Sec. 3.2).
- **Digital and physical:** digital PGD/MIM/DPatch on COCO and xView. Physical: APRICOT, a black-box transfer setting with targeted false-detection patches (Sec. 6).
- **White box:** both non-adaptive (attacks the detector only) and **adaptive** (attacks the full SAC + detector pipeline).
- **Detectors:** Faster R-CNN R50-FPN (torchvision for COCO, armory model for xView). SSD (torchvision) appears in Supp. B.3. **No YOLO.**

## Method
Pipeline (Fig. 2): image → **patch segmenter (PS)** → binary mask M_PS = PS(x) > 0.5 → **shape completion (SC)** → final mask M_SC → masked image x ⊙ (1 − M_SC), i.e. the patch area is filled with black → unchanged base detector.
1. **Patch segmenter:** a U-Net with **16 initial filters** (64 for APRICOT). Trained with BCE against ground-truth patch masks.
   - *Stage 1:* 55k pre-generated adversarial images with 100×100 PGD patches against the detector (50k train / 5k val). Each sample is swapped for its clean version with p = 0.3. Images are square-cropped and resized to 500×500. RMSprop, lr 1e-4, momentum 0.9, wd 1e-8, batch 16, 5 epochs. About 3 h on one GPU (Sec. 5.2, Supp. B.1).
   - *Stage 2, "self adversarial training":* PGD attacks **the segmenter itself** (maximise BCE on the mask, Eq. 6). It does not attack the detector, so it is **detector-agnostic**. Mix λ = 0.3 clean / 0.7 adversarial (Eq. 7). 1 epoch, PGD 200 iterations, step 0.01. About 8 h (COCO) or 4 h (xView) on **ten** RTX 2080 Ti GPUs.
2. **Shape completion (Sec. 4.2, Supp. B.4):** take the union of every s×s square whose normalised Hamming distance to M_PS is ≤ γ (Eq. 9), over patch sizes S = {25, 50, 75, 100, 125} on COCO. Guarantee: if d_H(M_PS, M*)/‖M*‖ ≤ γ, the true patch is fully covered (Eq. 8). It is computed in O(H·W) with cumulative-sum tensor operations. γ is searched with γ_t = 1 − α·β^(t−1), α = 0.9, β = 0.7, T = 15, and the first non-empty mask is returned (grid-searched on 200 xView val images).
3. **Unknown shapes:** use the final mask M_PS ∪ M_SC (Sec. 4.2.4).
4. **Removal:** black fill. The authors list inpainting as future work (Sec. 7).

## Experimental Setup
- **Data:** 1000 test images each from COCO (val2017, per the README) and xView. Metric is **mAP@0.5** (all classes). Each run uses 3 random patch locations and reports mean ± std (Sec. 5.1).
- **Attacks:** PGD with 200 steps and step 0.01. Unseen attacks: DPatch (lr 0.01) and MIM (μ = 1.0), each 200 iterations. Patch sizes: 75/100/125 px (COCO) and 50/75/100 px (xView). Also unseen shapes (circle, rectangle, diamond, triangle, ellipse) and lower ε.
- **Baselines:** JPEG (quality 50), spatial smoothing (3×3), LGS (block 30, overlap 5, threshold 0.1, smoothing 2.3), and vanilla PGD adversarial training of Faster R-CNN (10 epochs; about 32 h/epoch on COCO with 10 GPUs).

## Results
Table 1, COCO, mAP@0.5 (%). Clean mAP: undefended 49.0, SAC 49.0, AT 40.2, JPEG 45.6, smoothing 46.0, LGS 42.7.

| Defense | non-adaptive 100×100 | **adaptive 75 / 100 / 125** |
|---|---|---|
| Undefended | 14.4 | 19.8 / 14.4 / 9.9 |
| AT | 18.6 | 23.5 / 18.6 / 13.9 |
| JPEG (BPDA) | 37.2 | 22.8 / 18.0 / 13.4 |
| Spatial smoothing (BPDA) | 38.1 | 23.2 / 17.5 / 13.5 |
| LGS (BPDA) | 35.2 | 20.8 / 15.9 / 12.2 |
| **SAC** | 45.0 | **43.6 / 44.0 / 39.2** |

- **xView (Table 1):** clean 27.2 for both undefended and SAC. Adaptive 50/75/100: undefended 8.4/7.1/5.3 vs SAC 24.4/23.0/22.1.
- **Ablation, adaptive COCO 75/100/125 (Table 3):** PS only 23.3/18.7/13.1 → + self-AT 41.5/40.5/36.6 → + SC 43.6/44.0/39.2. **Self-AT accounts for most of the gain.**
- **Unseen attacks, adaptive COCO 75/100/125 (Table 2):** DPatch: SAC 45.3/44.1/42.1 vs undefended 33.6/29.1/25.0. MIM: SAC 42.2/43.5/40.0 vs undefended 20.1/14.2/10.5.
- **SSD (Supp. Table 4, COCO):** clean 44.5 undefended vs 44.4 with SAC. PGD at 100×100: 11.4 → 38.8.
- **Physical (APRICOT, Fig. 8):** targeted ASR 7.97% undefended → **2.17%** with SAC. Here the segmenter was trained on APRICOT-Mask (742 images).
- **Works well:** square or near-square noise-like patches, unseen shapes (Fig. 5), and lower ε. Fig. 6 shows degradation as ε shrinks, but SAC stays above undefended.
- **Weak spots:**
  - Failure modes from Supp. B.5.5: missed patches (described as rare), black blocks causing false detections (e.g. "TV"), and masks covering the object itself.
  - Independent evidence from the PAD paper (Jing 2024, Tables 1–2 and its supp Table 2): SAC's patch-localisation recall on naturalistic patches P1–P6 is **0–29.7%**. On **YOLOv8n**, SAC is roughly at undefended level on P2/P3/P6 (51.0/51.8/51.0 vs 50.9/51.8/50.1). On Thys-style patches it holds up well (OBJ 81.9 vs 56.7 undefended).

## Adaptive-Attack Evaluation
- **Yes, and the most careful of the three papers.** The attacker targets the full pipeline. BPDA is used for the preprocessing baselines (identity approximation). For SAC, a **straight-through estimator (STE)** passes gradients through the PS threshold and both shape-completion thresholds (Eqs. 18 and 21) and through the multi-size union.
- The authors also tried two stronger-sounding variants, both of which came out weaker (Supp. B.4.3, Figs. 11–12):
  - an STE through the γ search (Eq. 22)
  - a log-sum-exp smooth proxy (Eq. 25)
- **Not tested:** universal or EOT patches; adaptive attacks combined with naturalistic or low-frequency patch priors; attacks that steer the mask onto the person so the black fill erases them. The γ search is treated as non-differentiable, which is a possible source of residual gradient obfuscation.

## Cost
- **Inference:** one small U-Net (16 base filters) plus O(H·W) tensor operations for SC. **FPS and latency are not reported.**
- **Training:** stage 1 takes about 3 h on 1 GPU. Self-AT takes about 8 h on 10 GPUs for COCO. Self-AT is detector-agnostic, so the released COCO checkpoint should transfer to YOLO (inferred, not tested in the paper).
- **Extra models:** the U-Net only. No detector retraining is needed.

## Relevance to the Project
- **YOLOv8n:** directly measured in PAD's supp Table 2 (INRIA, mAP50): OBJ 56.74 → 81.92, OBJ-CLS 75.30 → 86.95, Upper 65.77 → 84.59. Our universal person-suppression patch is closest to Thys-style OBJ patches, which is where SAC does well.
- **YOLO11n:** not tested anywhere. SAC is a model-agnostic preprocessor, so it should transfer.
- **YOLO26n:** SAC cannot fix the gradient-masking issue on the attack side. With only 16.3% suppression there is little headroom to show a defence effect, so the attack needs fixing first.
- **Cite it for:** (1) a reference adaptive-evaluation protocol for mask-and-remove defences (STE through thresholds, three attack variants compared); (2) the conditional coverage guarantee; (3) "learned segmenters fail on unseen naturalistic patches", using PAD's numbers.

## Bad Triangle Plugin Fit
- **Kind:** recover (detect → mask). It is the learned-localiser counterpart to our `blind_patch_recover` (heuristic localiser + inpaint) and is bounded above by `oracle_patch_recover` (ground-truth mask).
- **Effort:**
  - **S** to wrap `PatchDetector` with the released `coco_at.pth` as a preprocess plugin.
  - **M** to retrain stage 1 on patches made by our own attacks against YOLOv8n (Colab, about 3 GPU-hours).
  - Self-AT at the paper's scale (10 GPUs) is not realistic. A shortened self-AT on Colab would be a deviation and must be reported as one.
- **CPU ok?** Yes for inference (small U-Net), but speed is unmeasured; benchmark it on the 4-core box.
- **Needs:** official code (present), checkpoint (present, COCO/Faster R-CNN-generated), and optionally our own patch masks for fine-tuning.
- **Adaptive hook:** the `bpda=True` path already exists. Plug it into our `eot_pgd` so the attack backpropagates through the segmenter with STE. This is mandatory for a fair evaluation.
- **Versus existing defences:** it should clearly beat jpeg/bit_depth/median under adaptive attack, as Table 1 shows for JPEG and smoothing collapsing. Option: swap SAC's black fill for our inpainting (SAC mask + our inpainter) and ablate.

## Open Questions
- Does the released checkpoint (trained on PGD noise patches at 500×500) detect our universal YOLOv8 patch at 640 px letterbox resolution?
- Does black fill produce false person detections or remove occluded people in our 282-image COCO-person set?
- Do stronger adaptive attacks break the segmenter: EOT over location, a low-frequency or naturalistic prior, or a mask-steering loss?
- How much does a shortened self-AT on Colab lose relative to the paper's?

## Evidence Confidence
- **pdf_verified.** Read the full arXiv v2 text: Sec. 1–7, Tables 1–3, Supp. A, B.1–B.5 (including Table 4 and the adaptive-attack variants). Also read the official repo README. YOLOv8n numbers come from the PAD supplementary (CVF open access), not from this paper. Read on 2026-11-19.
- Table 1 was extracted from a two-column PDF layout. Values were cross-checked against Table 3 and the intro text (45.0 / +30.6 mAP).

# Paper Review: PBCAT — patch + global-noise adversarial training for detectors against patches and adversarial clothing

## Citation
- **Title:** PBCAT: Patch-Based Composite Adversarial Training against Physically Realizable Attacks on Object Detection
- **Authors:** Xiao Li, Yiming Zhu, Yifan Huang, Wei Zhang, Yingzhe He, Jie Shi, Xiaolin Hu (Tsinghua Univ., USTB, Huawei)
- **Venue / Year:** ICCV 2025 (arXiv v2, 9 Jul 2025)
- **arXiv:** 2506.23581
- **Code:** https://github.com/LixiaoTHU/oddefense-PatchAT (MIT; mmdetection 2.28 / mmcv 1.7; configs + checkpoints for Faster R-CNN, FCOS, DN-DETR). Adversarial evaluation code lives in the authors' separate "A Single Set of Adversarial Clothes Breaks Multiple Defense Methods" repo (per README).

## Problem
- **Threat:** physically realizable **hiding** (evasion) attacks on person detection: printable patches (AdvPatch / Thys et al.) and full-body adversarial clothing textures (AdvTexture, AdvCaT).
- **Threat model for training:** every bounding box may carry an adversarial patch (Sec. 3.1). Evaluation is digital (patches pasted on Inria; textures rendered on a 3D person in synthetic scenes), plus a qualitative physical video demo.
- **White-box, adaptive:** all defenses attacked with full knowledge (Sec. 4.2).
- **Detectors:** Faster R-CNN R50-FPN (main), FCOS, DN-DETR. **YOLO is explicitly not tested** (Appendix C).

## Method
Adversarial training (min-max, Eq. 2) where each training image gets a *composite* perturbation (Eq. 3):
`x_adv = Apply(δ_p ⊙ M, x) + δ_g`
1. **Instance-level patch placement (Sec. 3.2):** for each GT box, a square patch is placed at a center sampled from a Gaussian around the box center (random placement, not fixed, to avoid bbox-regression "leakage"). Side length s = α·sqrt(w²+h²).
2. **Gradient-guided partition and selection (Sec. 3.3):** split the patch into N = n×n sub-patches; after a single backward pass, keep the top 50% of sub-patches by mean gradient norm → binary mask M. One forward/backward pass per step, regardless of the number of objects (Table A1).
3. **Global noise (Sec. 3.4):** add an L∞-bounded perturbation δ_g (ε = 4/255) over the whole image. The authors found that simply making patches bigger causes training collapse (Table 5).
4. **"Free" AT acceleration (Sec. 3.5, Alg. 1):** FreeAT-style replay (r = 8). The same backward pass updates the model and the sign-gradient steps for δ_p and δ_g.
- **Key hyperparameters (Faster R-CNN, Sec. 4.1):** patch step 8/255, patch bound 64/255, α = 2/5 (Table 5 text shows "2√2/10"-style values; the PDF rendering is garbled), N = 64, replay r = 8, 50% chance per box of getting a patch, global ε = 4/255. FCOS/DN-DETR: step 4/255, bound 32/255, size 0.2 (Sec. 4.4).
- **Training recipe (App. C):** initialize from an **adversarially pre-trained ImageNet ResNet-50 backbone** (Salman et al.); 48 epochs on COCO 2017, AdamW, lr 1e-4, decay ×0.1 after epoch 40; images at 800×1333. The authors say successful detector AT *requires* such a backbone.

## Experimental Setup
- **Train:** MS-COCO 2017 (118,287 images, all 80 classes).
- **Eval:** COCO val (PGDPatch, general detection); Inria Person (AdvPatch); synthetic set from Hu et al. (130 eval backgrounds, 3D-rendered person in AdvTexture / AdvCaT outfit).
- **Metric:** AP50 (person AP50 for the person tasks).
- **Attacks:** PGDPatch (masked PGD, 200 iterations, step 2, patch 1–5% of the box area, no TV loss), AdvPatch, AdvTexture, AdvCaT; transfer attacks T-SEA and NatPatch (App. D.4).
- **Baselines (Table 1):** LGS, SAC, EPGF, Jedi, FNC, APE, UDF, PatchZero, NAPGuard, AD-YOLO, L∞-AT (MTD), L∞-AT (AdvOD).

## Results
Table 1 (Faster R-CNN, AP50, adaptive white-box):

| Method | Clean Inria | AdvPatch | Clean Synth | AdvTexture | AdvCaT |
|---|---|---|---|---|---|
| Vanilla | 96.2 | 37.3 | 86.4 | 0.2 | 0.3 |
| SAC (best non-AT on AdvPatch) | 96.2 | 57.1 | 85.4 | 0.3 | 0.6 |
| Jedi | 92.3 | 64.4 | 88.1 | 2.3 | 0.7 |
| L∞-AT (AdvOD) | 95.9 | 56.1 | 92.5 | 30.5 | 39.6 |
| **PBCAT** | 95.4 | **77.6** | 92.5 | **60.2** | **56.4** |

- **COCO PGDPatch (Table A3):** PBCAT 37.8 AP50 (all classes) / 34.5 (person), vs AdvOD 30.7 / 30.1 and vanilla 18.4 / 17.5.
- **Other detectors:** FCOS (Table 6): AdvPatch 58.0 vs vanilla 53.9 and AdvOD 29.9; AdvTexture 55.1; AdvCaT 26.0. DN-DETR (Table 7): AdvPatch 56.3, AdvTexture 16.8, AdvCaT 56.8.
- **Ablation (Table 2):** patch-only AT gives AdvPatch 35.4 / AdvTexture 1.6. Adding global noise gives 72.8 / 24.9. Adding gradient selection gives 77.6 / 63.3 / 56.4. Random sub-patch selection is much worse (Table 3: 59.0 / 14.2 / 47.0).
- **Transfer attacks (Table A4):** T-SEA 90.9, NatPatch 86.3 AP50 (vanilla 31.7 / 54.4).
- **Weak spots:** DN-DETR on AdvTexture (16.8) and FCOS on AdvCaT (26.0) stay low. Clean AP drops slightly (stated as a limitation in Sec. 5). Clean COCO mAP for PBCAT is **not reported** in the main tables I read; only Inria and synthetic clean AP50.
- **Inconsistency:** AdvTexture for full PBCAT is 60.2 in Table 1 but 63.3 in Tables 2–3.

## Adaptive-Attack Evaluation
- **Yes.** Every defense is evaluated in the white-box adaptive setting (Sec. 4.2). PBCAT has full gradients, so the authors used a direct adaptive attack (re-optimizing the attack on the PBCAT model) rather than BPDA. Non-AT defenses were modified to allow adaptive attacks (App. D.2), and all of them broke under adaptive texture attacks.
- EOT is not described for the defense evaluation beyond what each original attack uses. The attack follows each attack's original config. Physical evaluation is qualitative only (videos).

## Cost
- **Inference:** none extra; it is the same detector.
- **Training:** 8× RTX 3090. Faster R-CNN takes 44 h vs 34 h for L∞-AT, FCOS 38 h, DN-DETR 48 h (Table A2), all for 48 epochs on full COCO at 800×1333.
- **Requirements:** an adversarially pretrained backbone, which YOLO lacks.

## Relevance to the Project
- **YOLOv8n:** not tested. The authors attribute this to the lack of adversarially pretrained YOLO backbones (App. C) and "believe" PBCAT would work with enough compute. The recipe itself is detector-agnostic. My estimate (not from the paper): fine-tuning YOLOv8n from COCO weights on a person-heavy subset at 640 px with Free-AT replay is plausible on a Colab T4/L4 in hours, but robustness without an adversarially pretrained backbone is unverified.
- **YOLO11n:** same as v8; it uses the same ultralytics trainer, so it is the same engineering.
- **YOLO26n:** AT on an NMS-free one2one head needs care. If ultralytics detaches the one2one branch in train mode, the inner-max gradients come only from the one2many head (an open question, not from the paper).
- **Cite it for:** (a) the strongest evidence that preprocessing/recovery defenses (SAC, Jedi, LGS, PatchZero, NAPGuard) break under adaptive attacks (Table 1); (b) the evaluation protocol (white-box adaptive, AP50 on Inria); (c) Free-AT plus composite perturbations as an efficient detector AT recipe.

## Bad Triangle Plugin Fit
- **Kind:** training (model-hardening). The output is a weights file that the lab evaluates like any detector.
- **Effort:** M–L. Port Alg. 1 into an ultralytics custom trainer: per-box patch mask, sub-patch gradient top-50%, global δ_g, replay r. The official code is mmdet-only.
- **CPU ok?** No for training (Colab); yes for evaluating the resulting weights.
- **Needs:** our own reimplementation, COCO person images with boxes, and a Colab GPU. Optionally test with and without global noise.
- **Comparison:** our jpeg / bit_depth / median / c_dog / DPC-UNet / recover defenses are all input-side. PBCAT's Table 1 predicts that these drop sharply under an adaptive attacker. PBCAT is the natural "hardened baseline", and our existing eot_pgd plus the universal patch attack re-optimized on the hardened weights serve directly as its adaptive evaluation.

## Open Questions
- How much robustness survives without an adversarially pretrained backbone on a nano-size YOLO?
- Clean COCO mAP cost is not quantified in the main text.
- Is r = 8 replay stable with ultralytics' mosaic/augment pipeline?
- How should the one2one head of YOLO26 be handled during AT?

## Evidence Confidence
pdf_verified. I read the full arXiv v2 PDF (Secs. 1–5, Tables 1–7, Appendices A–E incl. Tables A1–A6) and the official README. Date read: 2026-11-19.

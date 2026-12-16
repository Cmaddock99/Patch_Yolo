# Paper Review: InsCAT — shortcut-resistant adversarial training (contrastive RoI alignment) for YOLOv5n against adversarial clothing

## Citation
- **Title:** Detectors Learn the Wrong Thing: Shortcut-Resistant Adversarial Training Against Physically Realizable Attacks
- **Authors:** Yuanhao Huang, Yilong Ren, Jinlei Wang, Xuesong Bai, Zheng Zhang, Haiyang Yu (Beihang University et al.)
- **Venue / Year:** arXiv preprint, v1 23 Jul 2026. The paper names no venue.
- **arXiv:** 2607.21243
- **Code:** the paper gives https://github.com/Huangyh98/InsCAT.git, but it returned **HTTP 404** (GitHub API) on 2026-11-19. The author's account has related repos: AdvReal, yolov5-d435i.

## Problem
- **Threat (Sec. 3.1):** physically realizable **evasion/hiding** of the person class. The adversary has a printable UV clothing texture that is rendered on a 3D human mesh (PyTorch3D) under random viewpoint, lighting, background and pose.
- **Claimed failure of standard physical AT:** "patch texture shortcut". Because the adversarial texture always co-occurs with positive person labels, the AT detector learns the texture itself as person evidence. This causes false positives on human-free texture images and weak cross-attack transfer.
- **Detectors:** YOLOv5n (main, 640×640), Faster R-CNN, DN-DETR.
- **Evaluation attacks:** 8 "independently generated" textures, not re-optimized against the defended model. That is transfer / grey-box, not adaptive (see below).

## Method
InsCAT = ROPO + SICA + Guard (Alg. 1).
1. **ROPO (Sec. 3.3):** one global tiled UV texture, updated online.
   - Every f_i = 20 detector batches, the detector is frozen and np = 5 Adam steps are taken on the texture.
   - The attack loss is −s(I_3D) − s(I_2D) − λ_tv·TV (λ_tv = 3.5). The 3D branch renders onto nuScenes backgrounds; the 2D branch pastes onto INRIA train positives.
   - Renderings go into a FIFO render buffer (m = 120) that is reused between refreshes, a FreeAT-like amortization.
2. **Texture-only negatives (Sec. 3.4):** the current texture (or, with probability 0.7, a past snapshot) is tiled, cropped, sparsely masked and pasted onto a blank canvas with no human.
3. **SICA (Sec. 3.5):** a forward hook on the P5 neck feature (stride 32, chosen in Table 6) feeds RoIAlign on GT boxes, then avg-pool, a 2-layer MLP + BN, and L2 normalization.
   - Each instance forms a triplet (adversarial, matched clean rendering, texture-only negative).
   - Gap-aware hinge loss: w_pos(1 − s_pos) + w_gap·max(0, γ + s_neg − s_pos) + w_neg·max(0, s_neg − m_neg). Settings: γ = 0.35, m_neg = 0.10, w_pos = 0.05, w_gap = 0.8, w_neg = 0.8, base scale λ = 0.3.
   - Stop-gradient on the clean and negative embeddings. Backbone frozen; neck, head and projection head are trained.
4. **Guard / scheduler (Sec. 3.6):**
   - Clean floor = epoch-0 clean val metric − 0.03.
   - In the robust phase: w_c = 0.5, w_a = 2.0, SICA scale 1.5.
   - If adversarial val AP falls more than 0.03 below its best, adversarial weights are raised further.
- **Training:** COCO train2017, all 80 classes, ≤100 epochs, cosine lr, early stop after 10 epochs without improvement. ρ_adv = 0.30 of images get the texture pasted on persons. Detector-specific optimizers use standard configs (Sec. 4.1).

## Experimental Setup
- **Datasets:** COCO 2017 (training); INRIAPerson (614 train positives for the attack branch, 288 test positives for paste evaluation); nuScenes-mini backgrounds (404 CAM_FRONT for training; 2,020 from the other 5 cameras for rendered evaluation).
- **Metrics:** person AP (AP50), texture FPR on human-free texture images, ASR; physical precision / recall / F1 / FPR.
- **Eval attacks:** AdvPatch, AdvTexture, AdvT-shirt, T-SEA, AdvReal, AdvSerial, NatPatch, TRDPatch, plus RandomNoise and GrayBlock controls.
- **Baselines:** LGS, Jedi, PAD, SAC, PatchZero, NAPGuard (as preprocessing in front of the same frozen YOLOv5n); L∞-AT (MTD); AT-Mix (InsCAT without SICA); PBCAT (on Faster R-CNN and DN-DETR only).

## Results

| Setting (YOLOv5n) | Clean AP | Avg attack AP (8 textures) |
|---|---|---|
| nuScenes rendered, undefended (Table 1) | 85.9 | 35.9 |
| nuScenes rendered, PAD (best baseline) | 80.6 | 71.2 |
| nuScenes rendered, **InsCAT** | **96.0** | **82.3** |
| INRIA paste, undefended (Table 2) | 96.8 | 68.2 |
| INRIA paste, PAD | 95.8 | **89.3** |
| INRIA paste, L∞-AT (MTD) | 95.1 | 73.0 |
| INRIA paste, **InsCAT** | 95.9 | 78.3 |

- **Texture FPR (Fig. 5, Sec. 4.3.2):** undefended 14.1%, AT-Mix 46.9%, InsCAT 7.3%.
- **Physical test (Table 9; 6,372 frames, AdvReal-v5 / AdvSerial-v5 shirts):**
  - InsCAT: precision 98.2%, recall 95.0%, F1 96.6%, ASR 5.0%, FPR 1.8%.
  - Undefended: ASR 21.8%, FPR 2.2%.
  - AT-Mix: ASR 3.6% but FPR 32.5%.
- **Cross-detector (Table 8), INRIA adversarial AP50:**
  - Faster R-CNN: PBCAT 91.3 vs InsCAT 97.3.
  - DN-DETR: PBCAT 79.1 vs InsCAT 85.8.
  - InsCAT also beats PBCAT on the nuScenes domain.
- **Ablation (Table 5):** AT-Mix has the *highest* adversarial AP50 (0.802 vs 0.773 for InsCAT). The trade is a lower texture similarity (s_neg 0.140 vs 0.333).
- **Weak spots:**
  - PAD beats InsCAT on all 8 INRIA attacks: by 35.0 on T-SEA, 17.5 on AdvReal, 16.5 on TRDPatch.
  - INRIA T-SEA (47.7) and AdvReal (54.7) remain low.
  - Beyond ~15 m, physical detection collapses for every model.
  - AdvSerial physical recall improves only from 12.5% to 23.8% (Sec. 4.6).
- **Clean cost:** INRIA clean changes by ≤0.9 points (Table 8). Clean COCO mAP is **not reported**.

## Adaptive-Attack Evaluation
- **No.** The evaluation textures are "independently generated" and "never used during training" (Sec. 4.1). The paper does not re-optimize them against the InsCAT model. Some names (AdvReal-v5, AdvSerial-v5) suggest they were crafted against a YOLOv5, but the paper does not say which weights.
- The limitations section explicitly lists "adaptive attacks against the learned representation" as future work (Sec. 5.3).
- The preprocessing baselines also appear to be run non-adaptively.
- The online ROPO attacker during training is a weak adversary: 5 Adam steps every 20 batches.

## Cost
- **Inference:** 0.29 ms/img vs 0.25 ms undefended on an RTX 4080 (Table 3). The SICA head is training-only.
- **Training:** full COCO, ≤100 epochs, a PyTorch3D differentiable renderer, a human mesh with motion sequences, and nuScenes backgrounds.
- ROPO cuts rendering time 10.45× vs fresh rendering (Table 4: 40.9 s vs 427.2 s for 250 batches at batch size 64 on a single RTX 4080).
- Total GPU-hours for full training are **not reported**.

## Relevance to the Project
- **YOLOv8n:** not tested. The closest model is YOLOv5n, which shares the anchor-based/P5 feature layout and size class. The SICA hook on the P5 neck plus RoIAlign ports to the ultralytics v8 neck without much trouble (my assessment).
- **YOLO11 / YOLO26:** not tested.
- **Key transferable idea:** measure **patch-only false positives** (texture FPR) on any hardened model. AT that "fixes" our universal patch may just teach "patch ⇒ person".
- **Cite it for:** the shortcut / label-leak failure of physical AT; texture FPR as a required metric; the latency comparison showing preprocessing defenses at 70–8,600 ms vs AT at ~0 overhead (Table 3).

## Bad Triangle Plugin Fit
- **Kind:** training (model-hardening). The cheap part is also an **evaluation metric**: patch-only FP rate.
- **Effort:** L for the full method (3D rendering pipeline, garment meshes; code currently 404). M for a 2D-only variant: paste our universal patch on persons, build blank-canvas patch negatives, add a SICA hinge loss on P5 RoI features in an ultralytics custom trainer.
- **CPU ok?** No for training; the texture-FPR metric is CPU-fine.
- **Needs:** the code (unavailable) or a reimplementation, a COCO person subset, Colab. Drop the 3D branch for our 2D patch threat.
- **Comparison:** complements PBCAT. PBCAT changes *what attacks the model sees*; InsCAT changes *what features it may use*. Neither is input-side like our current defenses.

## Open Questions
- How robust is InsCAT under a white-box adaptive patch re-optimized on InsCAT weights? Untested.
- Does SICA help for small 2D patches, which are our threat, rather than full-body textures?
- Clean COCO mAP and full training compute are not reported.
- Will the code be released at a working URL?

## Evidence Confidence
pdf_verified. I read the full arXiv v1 PDF: Secs. 1–6, Alg. 1, Tables 1–9, Figs. 5–8 captions, and the discussion/limitations. Date read: 2026-11-19.

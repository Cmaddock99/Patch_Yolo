# Paper Review: HARP — freeze the detector, add small residual + coordinate-attention adapter modules, and adversarially train only those

## Citation
- Title: HARP: Let Object Detector Undergo Hyperplasia to Counter Adversarial Patches
- Authors: Junzhe Cai, Shuiyan Chen, Heng Li, Beihao Xia, Zimin Mao, Wei Yuan (Huazhong Univ. of Science and Technology)
- Venue/year: ACM Multimedia (MM '23), Ottawa, pp. 2673-2683, 2023. DOI 10.1145/3581783.3612421
- Open copy: the ACM PDF is bronze open access but Cloudflare-blocked for curl. Read from the Wayback snapshot web.archive.org/web/20231029040752/https://dl.acm.org/doi/pdf/10.1145/3581783.3612421 (archived 2023-10-29; it is the published version).
- Code: none found. The paper gives no link, and no repo was found by search.

## Problem
- Threat model: white-box, **image-specific** PGD-20 / MIM-20 patch (eps=1.0, i.e. unconstrained pixel values; step 0.05). One patch per image at a random location, using the detector's own loss. It is a general untargeted attack, not a person-hiding universal patch. The patch is 120 px: stated for the SSD runs as "similar to previous experiments" (App. A.3). The YOLOv3 patch size is not stated explicitly.
- Detectors: YOLOv3 (Darknet53) as the main model; SSD in App. A.3.
- Goal: get adversarial-training-level robustness without AT's clean-mAP loss and with few trainable parameters.

## Method
- Hyperplasia module (Fig. 3): a residual block (1x1 conv-BN-LeakyReLU then 3x3 conv-BN-LeakyReLU, plus identity). The output is re-weighted by Coordinate Attention: X/Y average pools, concat, conv-BN-nonlinearity, then two conv+sigmoid branches. It is a plug-in adapter between backbone blocks.
- Placement (Sec. 4.4, Alg. 2): only backbone positions between conv blocks. Greedy search inserts at each candidate, trains, and keeps the position with the best adversarial mAP until a threshold is met. For YOLOv3 the result is after the first Conv, ResBlock1 and ResBlock2 (App. A.1, Tab. 3). That is 0.222M params (Tab. 3); Tab. 1 reports 0.2M (VOC) and 0.8M (COCO).
- Training (Sec. 4.3, Alg. 1, Eq. 3): **original detector weights frozen**. Minimize L(T+(x)) + L(T+(x_adv)). It is online AT with per-batch PGD patches:
  - Warm-up epochs: patches crafted against the original detector T.
  - After that: patches crafted against T+ (the detector with modules).
- Epochs, learning rate, batch size and GPU: **not reported**.

## Experimental Setup
- Data: PASCAL VOC 07+12 train / VOC07 test, and COCO. Metric: mAP@0.5.
- Baselines: undefended, GT Mask (oracle patch masking), JPEG, FNC, full AT (61.6M params), SAC (patch segmenter, 1.1M).
- Non-adaptive attack: the attacker only knows the base detector. Adaptive (APT): the attacker knows the detector plus the modules.

## Results
| YOLOv3 (Tab. 1, PGD-20) | Clean VOC | Adaptive VOC | Clean COCO | Adaptive COCO | ms/img (VOC) |
|---|---|---|---|---|---|
| Undefended | 82.4 | 31.0 | 52.8 | 23.3 | 14.8 |
| GT Mask (oracle) | 82.4 | 75.0 | 52.8 | 46.2 | – |
| JPEG | 80.2 | 43.7 | 49.0 | 31.8 | 24.8 |
| FNC | 77.6 | 29.4 | 47.5 | 20.8 | 15.3 |
| Full AT | 78.6 | 73.4 | 49.1 | 43.7 | 14.8 |
| SAC | 82.5 | 61.8 | 52.8 | 32.9 | 60.4 |
| **HARP** | **82.5** | **74.3** | **53.3** | **46.1** | 17.3 |

- Attack-strength sweep (Tab. 2, VOC, adaptive). HARP: 76.4 (PGD-1), 74.3 (PGD-20), 73.1 (PGD-30), 67.9 (PGD-50), **48.9 (PGD-100)**. Full AT: 73.4 (PGD-20), 66 (PGD-30), 41.9 (PGD-50), 28 (PGD-100). SAC at PGD-100: 43.4. Undefended at PGD-100: 17.3.
- SSD on VOC (Tab. 4): clean 81.5 vs 81.0 undefended; adaptive 72.4 vs AT 70.9; 2.3M params vs AT 27.19M.
- Clean-gain control (App. A.4): clean-trained YOLOv3 with modules gets 82.6. AT of the full model with modules gets only 79.9 clean. So the clean benefit comes from **freezing the base**, not from extra parameters.
- Honest reading: against the adaptive PGD-20 attack HARP beats full AT by only +0.9 (VOC) and +2.4 (COCO) mAP. Its real gains are (a) about 4 points better clean mAP and (b) slower decay under stronger attacks. **Robustness is not saturated:** it falls from 74 to 49 between PGD-20 and PGD-100. The training attack (PGD-20) is weaker than the attacks that break it.

## Adaptive-Attack Evaluation
- Yes: the APT setting gives the attacker the full weights including the modules, with PGD and MIM, plus an iteration sweep up to PGD-100 (Tab. 2). Good practice.
- Gaps:
  - No EOT/physical transforms; no universal or person-hiding patch.
  - Only one patch location regime (random). No patch-on-object targeting is described.
  - No attack beyond 100 iterations. The trend suggests more iterations or restarts would push it lower.
  - No PBCAT-style or AutoAttack-style evaluation.

## Cost
- Trainable params: 0.2-0.8M on YOLOv3, vs 61.6M for full AT (Tab. 1).
- Training compute: not reported. Each step still needs a full forward/backward through the frozen detector for PGD-20, so attack generation dominates. Freezing saves optimizer memory but not much wall-clock time.
- Inference: +2.5-3 ms/img on YOLOv3 (14.8 -> 17.3 ms VOC; 14.7 -> 17.7 ms COCO).
- Colab estimate (mine): for YOLOv8n with 2-3 small modules in the backbone, online PGD-10/20 patch AT on a COCO person subset is about 10-20x the cost of a clean epoch. A few epochs fit one T4/L4 session. Frozen base weights cut memory, so larger batches are possible.

## Relevance to the Project
- High as an alternative to, or ablation for, PBCAT-style fine-tuning: "adapter AT" (freeze v8n, train small residual+CA blocks after early C2f stages) vs full-weight AT. That is a clean experiment.
- The detector-agnostic part transfers easily. For ultralytics this means inserting modules into the model YAML or wrapping `model.model[i]`. The ultralytics trainer must freeze everything else (the `freeze=` argument plus manual `requires_grad`).
- Key warning for the project: HARP's own Table 2 shows the robustness evaporates under longer adaptive attacks. The adaptive attacker in Bad Triangle should report an iteration sweep (20/50/100/200+), not one PGD-20 number.
- The threat is per-image unconstrained patches on general VOC/COCO objects, not universal person-hiding. Transfer to the project's universal person patch is plausible but untested.

## Bad Triangle Plugin Fit
- Kind: model-hardening (training recipe plus architecture adapter). At runtime it is just a different weights file.
- Effort: M. Write the module, insert it into v8n, freeze the base, and add the online patch-PGD in the training loop. The latter is shared with the PBCAT work.
- CPU ok: no for training; yes for inference and evaluation (only about 3 ms extra on GPU).
- Needs: the online patch-AT loop (same as PBCAT), the adaptive attacker with an iteration sweep, and Colab.

## Open Questions
- What are the training epochs and GPU hours? Not reported.
- Exact patch size for YOLOv3? Only "s=120" for SSD, said to be "similar to previous".
- Is robustness against universal person-hiding patches with EOT better or worse than full AT?
- Do adapters plus frozen weights hold up against a co-adaptive fortify loop (Bayer 2026 style)?
- Is the 74 -> 49 decay at PGD-100 partly gradient obfuscation from the attention gating, or real non-robustness?

## Evidence Confidence
pdf_verified (full published PDF read via the Wayback archive copy dated 2023-10-29. Table 1 column order was reconstructed from the text-extraction order and cross-checked against the in-text numbers: +3.9 vs AT clean, +12.5 and +13.2 vs SAC adaptive, +5.7 vs FNC COCO clean). Read 2026-11-21.

# Paper Review: SSIM Autoencoder (Lee et al. 2024) — purifier autoencoder trained with MSE+SSIM in a min-max loop against a patch generator, on stop signs

## Citation
- Title: SSIM-Based Autoencoder Modeling to Defeat Adversarial Patch Attacks
- Authors: Seungyeol Lee, Seongwoo Hong, Gwangyeol Kim, Jaecheol Ha (Hoseo University; Sinsiway Inc.)
- Venue/year: Sensors 24(19):6461, Oct 2024 (MDPI, open access, CC-BY)
- DOI: 10.3390/s24196461 (PMC11479310)
- Code: none found ("Data are contained within the article"; no repo link).

## Problem
- Threat model (Sec. 3.1-3.2): attacker attaches a patch to traffic signs (stop/speed-limit) so the detector misses them (hiding). Attacks are "original" Adv-Patch (Thys: objectness + TV + NPS) and DPatch, generated against the bare detector. Patch 320x320, scaled to 0.45 of the object, placed with a mask so it does not cover the sign entirely; EOT-ish random scale, noise, brightness/contrast.
- Detectors: YOLOv8 (variant not stated; conclusion says "three versions of YOLOv8") and Faster R-CNN, COCO-pretrained, then trained on each dataset. Input 416x416, conf 0.5, IoU 0.65.

## Method
- Image-to-image convolutional autoencoder in front of a frozen detector. Architecture only shown in Fig. 6 (no layer table in the text).
- Loss (Eq. 6): L_AE(x, g(f(L_patch(x,p)))) + (1 - SSIM(x, g(f(L_patch(x,p))))) — reconstruct the CLEAN image from the patched one; L_AE is not spelled out (likely MSE/pixel loss — not reported).
- "Competitive learning" (Alg. 1): alternate (a) patch generator: K_p=5 updates of patch p per data point to kill the detector's object score — in epoch 1 against the detector alone, in later epochs THROUGH the autoencoder (grad of L_patch(x,p,f,g)); (b) autoencoder: K_AE=5 updates per data point. E=3 outer epochs. So it is adversarial training of the purifier against a single evolving universal patch.
- Reimplementation for us: UNet/conv-AE + pytorch_msssim; inner loop = our existing universal patch trainer pointed at AE->YOLOv8n. Straightforward but GPU-hungry because the patch is re-optimised through AE+detector.

## Experimental Setup
- Data (Table 1): COCO stop signs 674 train / 284 test; LISA 1034 train / 300 test; Roboflow Traffic Sign 729 train / 158 test (speed limit class).
- Baselines: LGS (block 15, overlap 5, tuned thresholds), AE of Yin et al. (MSE, latent dim 26, 100 epochs), SAC (COCO-pretrained UNet, base filter 16, square sizes 25-125).
- Metric: mAP (IoU threshold not stated beyond "IoU 0.65") and recall.

## Results
| Setting | Number | Source |
|---|---|---|
| Clean YOLOv8 mAP COCO/LISA/TS | 98.03 / 96.71 / 98.88% | Table 2 |
| YOLOv8 under attack (Adv-Patch / DPatch), COCO | 73.48 / 65.45% | Table 3 |
| YOLOv8 under attack, LISA | 49.16 / 40.45% | Table 3 |
| YOLOv8 under attack, Traffic Sign | 26.55 / 39.86% | Table 3 |
| YOLOv8 + Ours, Adv-Patch / DPatch, COCO | 94.93 / 94.98% (SAC 78.34 / 64.40; LGS 77.79 / 88.40) | Table 4 |
| YOLOv8 + Ours, Traffic Sign | 91.56 / 91.46% (SAC 38.05 / 35.33) | Table 4 |
| YOLOv8 + Ours, clean COCO | 97.68% (vs 98.03 none) | Table 4 |
| Faster R-CNN + Ours, LISA Adv-Patch / DPatch | 92.75 / 90.79% | Table 4 |
| Inference time / params | not reported | — |

- Reporting caveats: the text pairs 26.55%/39.86% (Traffic Sign, Table 3) with 92.88%/95.19% (LISA, Table 4) as "improved to", mixing datasets. Abstract's "91.46% even when two adversarial attacks are launched" is the DPatch-on-Traffic-Sign number, not a combined attack. SAC is very weak here (e.g., 20.84% on LISA FRCNN Adv-Patch) — probably because SAC was not retrained for these patches/sign domain. Treat comparisons cautiously.

## Adaptive-Attack Evaluation
- No (for evaluation). Test-time patches are the "original" Adv-Patch/DPatch against the bare detector. Training includes a patch generator that later optimises through the AE, which is a form of adversarial training of the purifier, but no evaluation against a fresh attacker optimising through AE+detector (white-box, BPDA not even needed since AE is differentiable) is reported.

## Cost
- Inference: one conv-AE forward at 416x416 (params/latency not reported; likely cheap).
- Training: 3 outer epochs with nested patch/AE loops on ~700-1000 images per dataset; hardware not reported.

## Relevance to the Project
- Uses YOLOv8 — closest detector family to ours — but on stop signs, not people, with large (0.45-scale) patches.
- Main transferable idea: train the purifier jointly against an evolving patch (min-max), plus an SSIM term. This is what our learned purifier (DPC-UNet c_dog) could become: a "PBCAT for the purifier" instead of the detector.
- Main lesson for fair eval: a purifier trained against the attack it's evaluated on, with no fresh adaptive attack, overstates robustness; the high numbers here are exactly that setting.

## Bad Triangle Plugin Fit
- Kind: purifier (learned preprocess), with an adversarial-training recipe.
- Effort: M (AE + SSIM loss easy; the competitive loop reuses our patch trainer; needs Colab).
- CPU ok: yes for inference (small AE at 416-640); training no (Colab).
- Needs: pytorch_msssim, COCO person subset, our universal patch optimiser with AE in the graph. Evaluate with our adaptive attacker straight through the AE.

## Open Questions
- AE architecture, L_AE definition, parameter count, latency — only in figure / unreported.
- Does it hold against a new patch optimised end-to-end through the trained AE? (Almost certainly drops a lot.)
- Generalisation to unseen patch types/positions and to persons.
- Why SAC performs so poorly (setup issue?).

## Evidence Confidence
pdf_verified (full text via Europe PMC JATS XML of the published article; figures not inspected), read 2026-11-21.

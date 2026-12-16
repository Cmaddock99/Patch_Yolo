# Paper Review: OD-Shield — supervised conv autoencoder that maps patched images back to clean ones (L2 + local SSIM + encoder feature-matching loss), in front of YOLOv5

## Citation
- Title: OD-SHIELD: Convolutional Autoencoder-Based Defense Against Adversarial Patch Attacks in Object Detection
- Authors: Byeongchan Kim, Heemin Kim, Minjung Kang, Hyunjee Nam, Sunghwan Park, Jaewoo Lee, Il-Youp Kwak (Chung-Ang University)
- Venue/year: IEEE Access vol. 13, pp. 98242-98252, published 2 June 2025 (open access, CC-BY 4.0)
- DOI: 10.1109/ACCESS.2025.3576264
- Code: none found (no link in the paper).

## Problem
- Threat model (Sec. II-A, IV-A): Thys-style universal patches optimised against YOLOv5 with two losses: L_nat = L_obj + L_nps + L_tv ("naturalistic") and L_noisy = L_obj + L_nps ("noisy"); plus an unseen GAN-based naturalistic patch (Hu et al. ICCV 2021) at test time. Patch size/placement details not reported in text.
- Detector: YOLOv5 (variant not stated) as the single evaluation pipeline. Classes restricted to person, car, truck, bus.
- No attacker who knows the defense.

## Method
- Architecture (Fig. 3): plain encoder-decoder (no skip connections drawn). Input 640x640; Conv2d+BN+ReLU blocks with max-pooling down to 40x40; channels 128 -> 256 -> 512 -> 1024 -> 1324 (bottleneck, per figure); decoder upsamples back to 640x640 with mirrored channels and a 3-channel output. Attention modules tried at early/middle/late decoder positions: SSPCAB, SSMCTB, SSCBAM (masked conv + CBAM); final model = SSCBAM at the late decoder stage.
- Losses (Sec. III-A, III-C): L = L_rec + L_FM, where L_rec = lambda * L_SSIM (local NxN window SSIM, e.g. 8x8/11x11) + L2 to the clean image, and L_FM = mean squared distance between the final-encoder-layer feature maps of the clean image and the patched image (pushes patched features toward clean ones). Lambda value not reported. Table 4 text also mentions a perceptual loss variant.
- Training data: paired (clean, patched) images; patches of both types generated from 1,000 images per dataset over 420 epochs; OD-Shield trained on the remaining 5,000 images per dataset for 700 epochs.
- Inference: patched or clean image -> autoencoder -> YOLOv5.

## Experimental Setup
- Datasets: COCO, VisDrone, Argoverse (4 classes each). 1,000 images for patch generation, 5,000 for defense training; test split size not reported.
- Baselines: Feature squeezing (FQ), JPEG, LGS, SAC.
- Metrics: mAP50, mAP50-95; PSNR/SSIM for reconstruction (whole image and patch region).
- Hardware, runtime, parameter count: not reported.

## Results
| Setting (YOLOv5, COCO) | mAP50 / mAP50-95 | Source |
|---|---|---|
| Clean, no defense | 0.686 / 0.470 | Table 1 |
| Naturalistic patch: none / SAC / OD-Shield | 0.426 / 0.458 / 0.519 (50-95: 0.271 / 0.283 / 0.338) | Table 1 |
| Noisy patch: none / SAC / OD-Shield | 0.422 / 0.448 / 0.542 (50-95: 0.261 / 0.273 / 0.349) | Table 1 |
| GAN patch (unseen): none / SAC / OD-Shield | 0.493 / 0.502 / 0.535 (50-95: 0.317 / 0.321 / 0.332) | Table 1 |
| JPEG / LGS on noisy patch | 0.407 / 0.361 (worse than no defense) | Table 1 |
| VisDrone noisy: none / OD-Shield | 0.187 / 0.294 (clean 0.395) | Table 1 |
| Argoverse noisy: none / OD-Shield | 0.296 / 0.412 (clean 0.530) | Table 1 |
| COCO image PSNR (L_nat): none / OD-Shield | 24.830 / 25.714; patch PSNR 24.852 / 30.896 | Table 2 |
| Loss ablation (Argoverse) SSIM+L2+FM | entire SSIM 0.918, patch PSNR 41.868 (vs 41.111 without FM) | Table 4 |
| Cross-dataset: trained COCO -> VisDrone / Argoverse | 0.237 / 0.396 (attacked 0.187 / 0.296) | Table 5 |
| Clean-image mAP WITH OD-Shield | not reported | — |
| Inference time | not reported | — |

- Note: text says naturalistic COCO mAP50-95 dropped to 0.071; Table 1 says 0.271 — text typo. "13%-47% better" abstract claim is relative to baselines, not absolute.
- Recovery is partial: best COCO result 0.542 vs 0.686 clean (recovers ~36% of the clean-vs-attacked gap for naturalistic, ~45% for noisy, ~22% for GAN; my arithmetic from Table 1).

## Adaptive-Attack Evaluation
- No. Patches are generated against bare YOLOv5 and the defense is trained on those very patch families (only the GAN patch is unseen). No attack optimised through the autoencoder, even though it is fully differentiable. Clean accuracy after the AE is not reported, so the cost of always-on purification is unknown.

## Cost
- Inference: one forward of a 640x640 autoencoder with 1024+-channel convs at 80x80 and 40x40 — heavy; params/latency not reported. My estimate: several GFLOPs to tens of GFLOPs, i.e. likely seconds per image on our 4-core CPU (unverified).
- Training: 700 epochs on 5,000 paired images per dataset plus 420-epoch patch generation; GPU type not reported. Colab-only for us.

## Relevance to the Project
- Same setting as our COCO eval (YOLO family, COCO, person class included, Thys-style patches). Useful reference numbers for "supervised purifier trained on known patches."
- Main idea worth borrowing: the feature-matching loss on the purifier's own encoder (or better, on the detector backbone — not what they did) to pull patched features toward clean ones; local-window SSIM loss.
- Cautionary evidence for eval design: (a) JPEG and LGS can make things WORSE than no defense (Table 1) — we should report no-defense alongside every preprocess; (b) always report clean mAP after the defense (they don't); (c) the unseen-patch gain is much smaller (0.493 -> 0.535) than seen-patch gains, so test our purifiers on patches not used in their training.

## Bad Triangle Plugin Fit
- Kind: purifier (learned preprocess).
- Effort: M-L (architecture from figure only; 700-epoch training on Colab; must generate paired patched data with our YOLOv8n patches).
- CPU ok: partial (inference probably slow at 640 with 1024-ch layers; could shrink widths).
- Needs: paired clean/patched COCO-person set from our patch generator, pytorch_msssim, SSCBAM/CBAM blocks. Largely overlaps with our existing DPC-UNet purifier — better to add L_FM + local SSIM to that than build OD-Shield separately.

## Open Questions
- Clean mAP after OD-Shield; latency; patch size/placement; test-set size; YOLOv5 variant.
- Robustness to an attacker optimising through the AE (expected weak).
- Whether L_FM computed on the detector's backbone (task-aware) would help more than on the AE encoder.

## Evidence Confidence
pdf_verified (full IEEE Access PDF; Tables 1-5 and Fig. 3 read from rendered page images), read 2026-11-21.

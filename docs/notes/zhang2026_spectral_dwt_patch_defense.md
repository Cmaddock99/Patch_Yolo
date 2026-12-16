# Paper Review: ASD (Adversarial Spectrum Defense) — DWT-amplitude masking + blur in front of an adversarially trained detector

## Citation
- Title: Defending against Patch-Based and Texture-Based Adversarial Attacks with Spectral Decomposition
- Authors: Wei Zhang, Xinyu Chang, Xiao Li, Yiming Zhu, Xiaolin Hu (Tsinghua / USTB)
- Venue/year: IEEE journal preprint (page header "© 2026 IEEE"; exact journal not named in the arXiv text), arXiv v1 12 Apr 2026
- arXiv: 2604.10715
- Code: https://github.com/weiz0823/adv-spectral-defense (stated in abstract and Sec. V footnote 1)

## Problem
- Threat: universal physically realizable perturbations that hide persons: rectangular patches (AdvPatch, AdvTshirt) and whole-garment textures (AdvTexture, AdvCaT). Also two imperceptible per-image attacks (NumbOD, LGP) for coverage.
- Attacker: white-box, knows the detector AND the defense (Sec. V-A threat model). Perturbation x~ = x + A(p~) with a fixed transformation A.
- Detectors: Faster R-CNN (main), FCOS, YOLOv8 (AT version re-trained with a ResNet-50 backbone, not CSPDarknet), plus RF-DETR (Sec. V-F8) and ResNet-50 classifier (Table XIII).

## Method
1. Convert RGB to grayscale; pad to a multiple of 2^n.
2. Haar 2D DWT to level n. At each level i stack (D_h, D_v, D_d) into 3 channels; take per-pixel L2 norm -> spectral intensity map F_i.
3. Smooth F_i with a 3x3 mean filter.
4. Threshold: mask M_i = 1[F_i > tau_i], tau_i = tau * 2^(i-1) (Haar low-pass amplifies by 2 per level). tau = 0.17 with images in [0,1].
5. Band fusion: upsample every M_i to full resolution, union (logical OR) -> M.
6. Replace masked pixels by a Gaussian-blurred copy: X~ = X*(1-M) + blur(X)*M.
7. Feed X~ to an l_inf adversarially trained (AT) detector (Li et al. checkpoints, eps = 8/255).
8. Level aggregation: repeat steps 2-7 with n = 0,1,2,3 (n = 0 = no masking), concatenate all boxes, NMS at IoU 0.4.
- Rationale (Sec. IV-C + Appendix proof): an l_inf-bounded perturbation with bound eps has DWT detail amplitude <= 2^i * eps at level i. So an attacker who hides from the DWT mask is forced into low-amplitude perturbations, which AT handles. The two parts cover complementary regions of the amplitude/frequency plane (Fig. 6).
- Training-free for the masking part; it needs an AT detector.

## Experimental Setup
- Inria Person for patch attacks; 3D-rendered persons (Hu et al. pipeline) for texture attacks; images padded square, resized to 416x416.
- Metric: AP50 for person.
- Baselines (official code where available): LGS, SAC, Jedi, NAPGuard, APE, FD-JPEG, IDBD, each stacked on the same AT detector.
- Physical: authors' recorded videos of AdvTexture/AdvCaT (6 videos each, 192 frames), non-adaptive.
- Latency: RTX 3080.

## Results
| Setting (all adaptive unless noted) | Number | Source |
|---|---|---|
| Faster R-CNN AT, clean Inria AP50: AT / ASD+AT | 95.96 / 96.12 | Table II |
| Faster R-CNN AT, AdvPatch: AT / SAC+AT / NAPGuard+AT / ASD+AT | 55.46 / 55.46 / 82.13 / 88.00 | Table II |
| Faster R-CNN AT, AdvTshirt: AT / ASD+AT | 9.59 / 62.04 | Table II |
| Faster R-CNN AT, AdvTexture / AdvCaT with ASD+AT | 70.08 / 54.64 | Table II |
| Average over 6 attacks: best baseline (NAPGuard+AT) vs ASD+AT | 62.64 vs 77.11 | Table II |
| YOLOv8 (ResNet-50 AT), clean: AT / ASD+AT | 66.25 / 64.70 | Table IV |
| YOLOv8 AT, AdvPatch: AT / SAC+AT / ASD+AT | 38.32 / 43.67 / 60.49 | Table IV |
| YOLOv8 AT, average of 4 physical attacks: AT / NAPGuard+AT / ASD+AT | 47.66 / 53.14 / 57.81 | Table IV |
| Standard (non-AT) Faster R-CNN, AdvPatch: none / ASD | 36.99 / 58.78 | Table XII |
| Standard Faster R-CNN, AdvTexture / AdvCaT with ASD only | 15.86 / 4.71 | Table XII |
| COCO mAP50:95 with ASD+AT vs AT | 0.349 vs 0.374 | Sec. V-C |
| Non-adaptive AdvPatch: ASD / ASD+AT | 83.75 / 93.21 | Sec. V-E1 |
| RF-DETR AdvPatch: none / ASD | 72.74 / 89.24 | Sec. V-F8 |
| DWT vs FFT vs DCT as transform (AdvPatch) | 88.00 / 55.50 / 55.39 | Table X |
| tau sweep 0.05..0.30 | 71.21..88.00 (flat for 0.15-0.20) | Table VIII |

## Adaptive-Attack Evaluation
- Yes, and better than most patch-defense papers. Three attacks against ASD (Sec. V-B2, Table I, AdvPatch, Faster R-CNN):
  - Direct: backprop through detector + preprocessor (blur is a convolution, so differentiable). ASD alone 71.68, ASD+AT 90.04.
  - Loss: add L_DWT (weighted sum of detail-coefficient norms, lambda = 1) to suppress the mask. ASD 71.85, ASD+AT 88.00 (worst for ASD+AT).
  - Range: clamp patch pixel range to [0.5 - tau/2, 0.5 + tau/2] so the DWT never fires. ASD alone 58.78 (worst), ASD+AT 92.71.
- Baselines attacked with BPDA identity (FD-JPEG, IDBD, Jedi, SAC) or with an extra loss on the patch detector (NAPGuard).
- Gaps: the hard threshold/mask is non-differentiable; the paper does not say whether the mask was held constant, smoothed, or handled with EOT. No sweep over lambda_DWT, no attack on the level-aggregation NMS, and the adaptive attacks are only reported for AdvPatch in Table I. The ablation itself shows ASD without AT collapses under the range attack (58.78) and against textures (15.86 / 4.71), so the AT detector carries much of the robustness.

## Cost
- Single-level ASD: 23.3 ms vs 22.5 ms per image (+3.6%) on RTX 3080; full 4-level aggregation: 56.8 ms (2.5x) because it runs the detector 4 times (Table XIV).
- Masking is training-free; the AT detector is expensive to train (the authors re-trained YOLOv8 with a ResNet-50 backbone because CSPDarknet AT hurt clean accuracy too much). AT training compute not reported.

## Relevance to the Project
- The only paper in this batch that tests YOLOv8 and a person-hiding universal patch on Inria, with adaptive attacks. Strong match to our threat model.
- Key insight for us: DWT detail magnitude separates unconstrained patches from natural content; FFT/DCT (and so our JPEG baseline) do not (Table X). This points at a cheap blind localizer for our patch-recover plugin, replacing or complementing the current blind mode.
- Warning: their YOLOv8 is an AT ResNet-50 variant with clean AP50 66.25 on Inria, not stock YOLOv8n. Gains on stock YOLOv8n/YOLO11n/YOLO26n are untested.
- Shows SAC+AT gives no gain on Faster R-CNN under BPDA (55.46 = AT alone, Table II): useful prior for our SAC build.
- The "range" attack (low-contrast patch) is a ready-made adaptive test for any amplitude- or entropy-based localizer we build.

## Bad Triangle Plugin Fit
- Kind: preprocess / patch-localizer (masker) plugin, optionally with a multi-pass aggregation wrapper around the detector.
- Effort: S for the masker (Haar DWT is a few lines in PyTorch or pywt; mask + blur), M if we add level aggregation and the three adaptive attacks to our attacker.
- CPU ok: yes for the masker (Haar DWT is cheap); full aggregation runs the detector 4x, about 4x CPU time.
- Needs: tau tuning on our 640 px inputs (paper used 416), a differentiable approximation of the mask for adaptive attacks (sigmoid threshold or BPDA), and ideally an AT YOLO (Colab) since ASD alone is weak.

## Open Questions
- How did the direct attack handle the non-differentiable threshold? Is ASD's robustness partly gradient masking?
- Does tau = 0.17 transfer to 640 px YOLO inputs and to COCO scenes full of high-frequency clutter (false-positive masking)?
- Would ASD + PBCAT-style patch AT (instead of l_inf AT) work better, since our patch is not low-amplitude?
- ASD masks with blur, not inpainting. Would our inpainting recover step do better on the mask?
- No certified guarantee: a texture spread at mid amplitude still beats it (AdvCaT 54.64).

## Evidence Confidence
pdf_verified (full arXiv v1 text read via pdftotext, Tables I-XIV and Appendix), read 2026-11-21.

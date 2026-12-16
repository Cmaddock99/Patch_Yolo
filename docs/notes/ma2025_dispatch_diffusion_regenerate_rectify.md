# Paper Review: DisPatch — regenerate the whole image with a latent-diffusion inpainter, then swap back only the pixels that changed a lot

## Citation
- Title: DISPATCH: Disarming Adversarial Patches in Object Detection with Diffusion Models
- Authors: Jin Ma, Mohammed Aldeen, Christopher Salas, Feng Luo, Mashrur Chowdhury, Mert Pese, Long Cheng (Clemson University)
- Venue/year: arXiv 2509.04597 (v1 2025; v2 23 Mar 2026 read). Venue not stated.
- Code: paper footnote gives https://github.com/MaJinWakeUp/DisPatch — returned HTTP 404 on 2026-11-21 and is not in the author's public repo list (private/renamed). Treat as none available.

## Problem
- Threat model (Sec. III-A): white-box attacker knows detector weights AND the DisPatch defense, may change patch size/shape/location; can't modify detector or defense. Covers hiding (vanishing) and creating (appearing) attacks. Defender has the detector's clean training distribution (COCO) for the diffusion model.
- Detectors: hiding — YOLOv3, Faster R-CNN, DETR (MMDetection, COCO-pretrained). Creating — Faster R-CNN, SSD, RetinaNet (APRICOT).
- Attacks: AdvPatch (Thys), NatPatch (Hu, GAN-naturalistic), AdvTexture (Hu 2022), each retrained on INRIA train per detector; APRICOT physical patches.

## Method
- Stage 1 Regeneration (Sec. IV-A, Eq. 1-2): resize to 512x512. Two complementary checkerboard masks m0/m1 of NxN grid (N=32 default). Run an off-the-shelf latent-diffusion inpainting model (LDM, Rombach 2022) twice (in parallel): I0 = D(I; m0), I1 = D(I; m1); combine Ĩ = I0*m0 + I1*m1 so every pixel is regenerated from context. Sampling steps s=5.
- Stage 2 Rectification (Alg. 1, Eq. 3-5): normalise I and Ĩ to [0,1]; per-pixel RGB L2 distance map D; Gaussian smoothing; KMeans k=2 on flattened D; high-centroid cluster = adversarial mask A; output Î = A*Ĩ + (1-A)*I.
- Intuition: adversarial patches are out-of-distribution, so the in-distribution regeneration changes them much more than benign pixels; KMeans picks the threshold automatically (no tuning).
- No training of custom models claimed ("operates directly on off-the-shelf DMs"), though Sec. III-A says the defender trains the DM on the detector's training data; the LDM used is COCO-trained. Exact checkpoint not named in the paper.
- Reimplementation: diffusers LDM/SD inpainting pipeline + numpy KMeans; ~100 lines.

## Experimental Setup
- Hiding: INRIA-Person (614 train / 288 test); patch on every person; scale 0.2 (patch height / box diagonal) for AdvPatch/NatPatch, 0.25 for AdvTexture. Metrics mAP@0.5 and AR. DisPatch results averaged over 3 runs.
- Creating: APRICOT 873 test images, ASR per APRICOT (box with conf>0.3 and IoU>0.1 with patch).
- Real world: printed 12x12-inch AdvPatch, 600 video frames, indoor / outdoor-light / outdoor-shadow; ASR with conf 0.9 threshold.
- Baselines: ObjectSeeker (certified), SAC, Jedi, PAD, NutNet. Hardware: one NVIDIA A100.

## Results
(Table I extracted from a garbled 2-column PDF layout; YOLOv3/overall numbers cross-checked against Table IV/V and text.)
| Setting | Number | Source |
|---|---|---|
| Overall mAP@0.5 under hiding attacks: none / DisPatch | 0.686 -> 0.893 (AR 0.627 -> 0.667) | Table I, Sec. VI-A |
| Best baseline PAD overall under attack | 0.872 mAP, 0.681 AR | Table I text |
| ObjectSeeker overall under attack (FRCNN+DETR only) | ~0.497 mAP (fails: multiple patches/image) | Table I |
| SAC overall under attack | ~0.70 mAP (only helps AdvPatch) | Table I (garbled, approx) |
| YOLOv3 AdvPatch: none / DisPatch | 0.498 -> 0.903 mAP | Table I, IV |
| YOLOv3 NatPatch: none / DisPatch | 0.707 -> 0.840 mAP | Table I, IV |
| Clean overall mAP: none / DisPatch | 0.939 -> 0.951 (AR 0.718 -> 0.705) | Table I |
| APRICOT untargeted ASR: none / DisPatch | 0.424 -> 0.248 | Table II, abstract |
| APRICOT targeted ASR: none / DisPatch | 0.082 -> 0.013 | Table II |
| Real-world YOLOv3 ASR (indoor/out-L/out-S): none / DisPatch | 0.99/0.80/1.00 -> 0.20/0.17/0.26 | Table III |
| Adaptive AdvPatch, lambda=0/0.5/1/5, YOLOv3 mAP: vanilla / DisPatch | 0.498/0.761/0.802/0.857 vs 0.903/0.908/0.908/0.904 | Table IV |
| Adaptive NatPatch, same lambdas: vanilla / DisPatch | 0.707/0.765/0.808/0.826 vs 0.840/0.845/0.864/0.868 | Table IV |
| Time per image (A100, s=5) | 0.32 s (0.28 regen + 0.04 rectify) | Sec. VI-B, Table VI |
| Sampling steps s=5/10/30/50 time | 0.32/0.67/1.95/3.16 s; no accuracy gain from more steps | Table VI |
| Benign-region MSE: NutNet/PAD/DisPatch | 0.0011 / 0.0066 / 0.0024 | Table VII |
| MAE instead of LDM (YOLOv3, INRIA) | ~1% mAP, ~2% AR drop | Sec. VII |

- Table IV reading confirmed by text: the adaptive term mostly weakens the attack itself (vanilla mAP rises with lambda); DisPatch stays >0.90 (AdvPatch) and >0.84 (NatPatch). I.e. the attacker never found a patch that both survives regeneration and still hides people.
- Patch size sweep (Fig. 11): DisPatch stays >0.6 mAP at scale 0.3 where vanilla <0.1 (plot only).

## Adaptive-Attack Evaluation
- Partial. Attacker adds lambda * L_DisPatch = mean L2 between patch and its regenerated version (Eq. 6-7) to make the patch survive regeneration; lambda in {0,0.5,1,5}, YOLOv3, AdvPatch/NatPatch, 5000 iterations (Fig. 7). Losses conflict (negative gradient inner product) and don't converge.
- Missing: how gradients flow through the stochastic LDM is not described; no BPDA/EOT through the full regenerate+KMeans+composite pipeline on the detection loss itself; no attack on the KMeans mask (e.g., making the whole image change so the threshold moves, or using low-contrast "in-distribution" patches like NatPatch which already does worst). A proper end-to-end adaptive attack would optimise detection loss of Î with EOT over diffusion noise.

## Cost
- 0.32 s/img on A100 at 512x512, 5 steps, 2 inpainting passes. No training if a COCO inpainting LDM is reused. PAD by comparison >60 s/img (Fig. 6).
- CPU feasibility (my estimate, not reported): a 5-step LDM inpaint at 512 on 4 CPU cores is likely several seconds to tens of seconds per pass, x2 passes -> ~10-60 s/img. For a 282-image COCO eval, ~1-5 h: eval-only feasible on the lab CPU; adaptive EOT attacks through it are not — do those on Colab GPU.

## Relevance to the Project
- Directly relevant: person hiding attacks, COCO-pretrained detectors, compares against SAC and ObjectSeeker which Colin plans to build. Their finding that ObjectSeeker collapses with multiple patches per image (one per person) matters: our universal patch is applied to every person, so ObjectSeeker's single-patch certificate won't hold in our COCO eval either.
- "Regenerate and rectify" is a blind version of our patch-recover plugin: replaces the hand-made mask with a diffusion-diff + KMeans mask. Could reuse our existing inpainting backend.
- Clean mAP doesn't drop (slightly rises) — good property to verify on COCO persons with YOLOv8n.
- Not tested on YOLOv8/11/26; YOLOv3 single-stage is closest.

## Bad Triangle Plugin Fit
- Kind: purifier (image -> image), blind patch-recover variant.
- Effort: M (diffusers inpainting pipeline + checkerboard masks + KMeans; GPU preferred). MAE backbone variant could be S-M and CPU-friendlier.
- CPU ok: partial (eval-only on small sets; adaptive attacks need Colab).
- Needs: diffusers, a COCO-or-general inpainting LDM checkpoint (paper's exact one unnamed), scikit-learn KMeans; for adaptive attacker: BPDA (identity) on the composite and EOT over diffusion seeds.

## Open Questions
- Which LDM checkpoint exactly; code currently unavailable.
- Does KMeans thresholding fail on images with no patch (always flags ~half the pixels as "adversarial" cluster)? Clean mAP suggests harmless, but worth checking mask size on clean images.
- End-to-end BPDA+EOT adaptive attack results; naturalistic low-distance patches as the obvious bypass.
- Behaviour for small persons in COCO (grid N=32 at 512 -> 16 px cells).

## Evidence Confidence
pdf_verified (full arXiv v2 text read; Table I/III/IV extraction partly garbled, key numbers cross-checked with text), read 2026-11-21.

# Paper Review: AdvScene — measure a patch's "operational envelope" across views/distances, not one anchor-view ASR

## Citation
Xiaoyong (Brian) Yuan, Lan (Emily) Zhang (Clemson University). "AdvScene: Rethinking Adversarial Patch Evaluation Through Scene Robustness." arXiv:2605.30578v1 [cs.CR], 28 May 2026. ID verified against title on the PDF first page. No code link found in the PDF.

## Problem
Physical patch papers usually report success from one carefully chosen ("anchor") view, or from 2D image-plane EOT overlays (rotate/scale/warp a flat patch and paste it). Real-capture sets (APRICOT, REAP) are realistic but each image is one fixed pose; simulators (CARLA) are controllable but not a real site. Nobody measures how one fixed, deployed patch behaves across the viewpoints/distances a real scene produces ("scene robustness").

## Method / Main Argument
- Evaluation is reframed as measuring an **operational envelope** E = {conditions c | attack succeeds} (Sec 3.2, Eq. 2), where c = camera orientation (yaw/pitch/roll), object-relative position (azimuth/elevation/distance) and intrinsics (focal scale, horizontal/vertical shift) (Eq. 1).
- Pipeline (Sec 3.1, Fig 2): reconstruct a clean 3D Gaussian Splatting scene from multiview photos -> make a patch on one anchor view with any external attack -> embed it into the 3DGS scene with **APSE** -> render hundreds/thousands of views and run the victim model.
- APSE (Sec 4): hybrid Gaussians (reuse surface Gaussians + spawn new patch Gaussians), anchor-view patch/keep losses, auxiliary-view containment losses so the patch doesn't leak, and surface-attachment constraints (plane fit, local-frame clamps) so it doesn't float. Ablation in Table 4 (App. E).
- Key metric choice (Sec 5.1): report per condition bin, not one averaged number. For untargeted/disappearance they report **attack gain AG = ASR_adv − ASR_benign** (Eq. 10), so failures that happen even without the patch (hard views) aren't credited to the attack.
- It is explicitly an evaluation framework, not a stronger attack; threat model is a fixed, printed, surface-attached 2D patch that the attacker does not adapt per view (Sec 2.3).

## Experimental Setup
- Physical validation (Sec 5.2): 7 real scenes (stop/slow/speed-limit signs, laptop, book, envelope, binder), ~305 images/scene; printed patch physically attached; each photo's pose estimated and the 3DGS re-rendered from the same pose. Victim: **ViT classifier only** (targeted).
- Scale study (Sec 5.3): 59 CO3D object scenes (targeted + untargeted classification on ViT-B/16, ResNet-50, ConvNeXt; disappearance on **YOLOv8 and RT-DETR**) and 28 Waymo driving scenes with traffic signs (disappearance only). 9 dimensions × 91 values × 3 noise variants = 2,457 renders per scene.
- Default patch: 20% of target object; EOT + NPS + TV + L2; CW margin loss, 3 restarts, ≤5,000 Adam steps, lr 0.01 (App. C.1).

## Results
| Bin (distance, angle) | Physical ASR | Image-plane baseline ASR / cons | AdvScene ASR / cons |
|---|---|---|---|
| [0,1) m, [0,15)° | 62.57 | 50.02 / 87.45 | 58.55 / 95.98 |
| [0,1) m, ≥45° (close oblique) | 0.19 | 59.85 / 40.34 | 0.00 / 99.81 |
| [3,+) m, [0,15)° | 24.70 | 13.89 / 89.19 | 42.17 / 82.53 |
| all | 45.26 | 51.72 / 93.54 | 45.96 / 99.30 |
Source: Table 3 (consistency = 1 − |ASR_phys − ASR_render|, Eq. 11).
- Image-plane overlays hallucinate risk at close oblique views (60% predicted vs 0.2% real). AdvScene overestimates at long range (cons 82–85%); the authors restrict conclusions to near/mid range.
- Findings 2–8 (Figs 5–15, plots only, no numeric tables): ASR peaks at the anchor condition and drops with yaw/pitch/azimuth/elevation/radius/focal scale/image shift; roll barely matters; Waymo envelopes are directional/asymmetric; YOLOv8 and RT-DETR have different envelopes under identical views (Finding 5); bigger patches raise peak ASR but keep the same distance/angle failure modes (Fig 9–10); no-EOT patches have "almost no scene robustness", geometry EOT is the component that matters, blur/camera-only EOT ≈ zero (Fig 11–12); NPS, TV, L2 barely change the envelope (Figs 13–15).
- Cross-scene (App. F, Fig 41): a targeted patch optimized in one scene drops near the clean baseline in other scenes with the same object class.
- Caveat I noticed: the headline 99.30% "aggregate consistency" compares bin-averaged ASRs, so over- and under-estimates in different bins can cancel; per-bin numbers are the honest view.

## Adaptive-Attack Evaluation
Not applicable/none. No defenses are evaluated; the patch is fixed after deployment by design. It is an attack-evaluation framework.

## Cost
Needs multiview capture + 3DGS reconstruction + APSE optimization per scene (GPU; no timings given), plus thousands of renders per scene. Not CPU-friendly. The *ideas* (binned sweeps, attack gain) are free.

## Relevance to the Project
High for methodology, low for direct tooling. Our universal patch result (90% suppression on 48 custom photos vs AP50 0.736 -> 0.693 on COCO) is exactly the "anchor-view success vs broad envelope" gap this paper formalizes. Its AG metric is the same logic as our occlusion-control sweep (subtract what a benign/occluding patch already does). Finding 5 (YOLOv8 vs RT-DETR differ) argues for testing more than one detector.

## What This Means for Bad Triangle
1. **Report attack gain, not raw drop.** For every defense row: AG = (AP50 or recall drop with adversarial patch) − (drop with grey/noise/shuffled patch of same size and placement). Reuse the occlusion-control sweep as the benign baseline.
2. **Bin results by condition** instead of one mean: patch scale (e.g. 10/15/20/25/30% of person height), placement (chest/center vs offset/edge), person box size (small/medium/large by COCO area), and image-plane location. Publish a heatmap (scale × person size) per defense, plus the worst bin.
3. **Cheap 2D envelope sweep** on COCO persons: apply the fixed patch with a perspective warp of 0/15/30/45/60° (yaw/tilt), 0–45° roll, and several scales; record AG per bin. Flag that 2D warps may overstate risk at steep oblique angles (Table 3) — label these as "digital proxy".
4. **Defense benefit should be measured per bin too**: a defense that only helps in the anchor-like bin (large frontal patch) is weaker than one that helps everywhere; report defense AP50 recovery in the worst bin as well as the mean.
5. **Evaluate two detector families** (YOLOv8n + an RT-DETR or Faster R-CNN) — envelopes are model-dependent.
6. **Attack-side hygiene**: make sure the patch we attack defenses with was trained with geometry EOT (rotation ±20°, scale 0.7–1.25, perspective), otherwise "defense success" may just be the patch failing off-anchor (Fig 11).
7. Optional physical step: for the custom-photo set, shoot the printed patch at 3 distances × 3 angles and report per-bin AG, not one number.

## Open Questions
- Does the 3DGS proxy hold for non-rigid targets (people)? All validation objects are rigid/planar.
- Detection-side physical validation is missing (physical matched study used a ViT classifier only).
- No numeric tables for detection; values only readable from plots.
- How would defenses (purifiers/inpainting) shift the envelope? Not studied.

## Evidence Confidence
pdf_verified — full text read (main body, Tables 1–4, Figs 5–15 captions, Appendices A–F), read 2026-11-21. Table 3 numbers checked with a second (raw) text extraction because the layout extraction scrambled columns. Plot values were not readable as text, so detection results are summarized qualitatively.

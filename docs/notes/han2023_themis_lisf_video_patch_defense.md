# Paper Review: Themis (Han et al., TCAD 2023) — find the patch from clustered first-layer activations, mask candidates, vote; reuse across video frames with optical flow

## Citation
- Title: Real-Time Robust Video Object Detection System Against Physical-World Adversarial Attacks
- Authors: Husheng Han, Xing Hu, Kaidi Xu, Pucheng Dang, Ying Wang, Yongwei Zhao, Zidong Du, Qi Guo, Yanzhi Wang, Xishan Zhang (per OpenAlex), Tianshi Chen (ICT-CAS, Cambricon, Drexel, Northeastern)
- Venue/year: IEEE TCAD 2023, DOI 10.1109/TCAD.2023.3305932. Open copy read: arXiv 2208.09195 v1 (19 Aug 2022) — the published version may differ. Paper says a preliminary version appeared at NeurIPS 2021 (title not given in this text).
- Code: none found (no link in the paper).

## Problem
- Threat model: physical/digital hiding patches on persons (Adv T-shirt videos [Xu et al. ECCV 2020] against YOLOv2; digitally pasted patches in person boxes on FLIC, LSP, COCO; random location on ImageNet). Patch sizes 33x33 to 130x130 px; patches cover ~1.5-3.6% of image pixels (Sec. 6.2.2).
- Goal: detect AND recover in real time for video, with small hardware overhead.
- Detectors: YOLOv2 (video effectiveness), YOLOv2/YOLOv3/RetinaNet/Faster R-CNN (performance/energy). Which detector produced the single-frame detection rates (Fig. 9b) is not clearly stated.

## Method
- Observation (Sec. 3, Fig. 3-4): in the FIRST conv layer's output, top-K "important" (highest-activation) neurons are spatially clustered for patched images (86% have one MeanShift cluster, 97% <=2) but scattered for benign ones (80% have >3 clusters), on 12K FLIC images. Masking that cluster raises patched detection rate 17.9% -> 72.8% while benign drops only to 97.4%.
- LISF candidate search (Sec. 4.3-4.4): threshold first-layer feature map at alpha * max (alpha=0.75) -> binary importance map; slide a window (size = max patch size, stride 1) and mark windows whose important-neuron fraction > beta (0.85) as candidates; merge windows overlapping >30%.
- Occlusion testing + "monopolist-occluded voting": run the detector on the image with each candidate zeroed out individually (L1..Lk vs original L0). If exactly one masked result differs from all others, that candidate is the patch and its masked prediction is the output; if k=1, compare L1 vs L0; otherwise image deemed benign, majority vote.
- Video (Sec. 4.2): full defense only on key frames (10%); for non-key frames warp the detected patch region (AO, image-based) or the clean key-frame features (PO, feature-based) with optical flow (DIS or a slimmed SpyNet).
- Hardware: Eyeriss-like accelerator + search logic + 8 KB masked-neuron buffer to recompute only masked regions (reuse benign features).
- Reimplementation for us: first-layer activation of YOLOv8 (Conv stem) -> threshold -> sliding-window density -> zero-mask candidates -> rerun detector; voting rule needs adapting from labels to detection sets (e.g., person count / matched boxes).

## Experimental Setup
- Single frame: FLIC, LSP, COCO, ImageNet with digital patches; baseline LGS.
- Video: Adv T-shirt indoor/outdoor videos, YOLOv2; AO/PO variants (ND = no defense, Full, Dis, SpyNet).
- Hardware: RTL in Verilog, TSMC 28 nm synthesis, nn-dataflow simulation; FPGA ZCU104 with Vitis-AI DPU; CPU i7-4770K and Titan V comparisons.

## Results
| Setting | Number | Source |
|---|---|---|
| Patch localisation overlap FLIC/LSP/COCO/ImageNet | 72% / 81% / 50% / 88% | Sec. 6.1.1, Fig. 9a |
| Detection rate under attack (FLIC/LSP/COCO/ImageNet) | 11.9 / 6.8 / 22.8 / 14.0% | Sec. 6.1.1 |
| ... with LGS | 71.9 / 23.3 / 70.8 / 59.1% | Sec. 6.1.1 |
| ... with Themis | 96.2 / 91.3 / 91.4 / 85.8% | Sec. 6.1.1, Fig. 9b |
| Video detection rate, no defense AO/PO | 4.4% / 4.8% -> >=93.8% with Themis | Sec. 6.1.2, Fig. 11 |
| Video mAP, no defense -> Themis | ~0.03-0.05 -> 0.53-0.68 (avg mAP range across variants) | Fig. 12, Sec. 6.1.2 |
| Throughput with defense | ~36 fps (AO) / ~59 fps (PO) on accelerator | Sec. 6.2.1 |
| AO-Full latency vs no defense | 3.3x | Sec. 6.2.1 |
| AO-SpyNet / PO-SpyNet overhead | 15.5-25.0% / 14.6-28.6% | Sec. 6.2.1 |
| Hardware area overhead | 0.136 mm^2 = 1.08% | Sec. 6.2.4 |
| FPGA YOLOv2 | 22 fps AO / 35 fps PO (vs 24 fps undefended demo) | Sec. 6.2.5 |
| Adaptive attack (ImageNet, lambda 0->0.01) | adv-region detection 82.1%, recovery 82.0%, attack success falls to 7.9% | Sec. 6.1.1, Fig. 10 |
| Clean (benign) accuracy cost | benign detection rate 97.4% after masking (FLIC analysis) | Sec. 3, Fig. 4 |

## Adaptive-Attack Evaluation
- Partial. Attacker adds lambda * ||w1 * patch|| (penalty on first-layer activation of the patch, Eq. 3) to evade the LISF search. Tested on ImageNet (classification-style), not on the person detectors. As lambda grows, attack success collapses (7.9% at 0.01) while Themis detection stays ~82%. No attack on the voting rule, no multi-patch attack (voting assumes a single monopolist candidate), no attack spreading activation over several clusters, no BPDA on the masking.

## Cost
- Software: AO-Full = 3.3x detector latency (k extra masked inferences); key-frame + optical flow brings it to ~15-29% overhead. Custom hardware for candidate search (745.7x speedup over GPU for search). No training needed.

## Relevance to the Project
- Cheap, training-free, CPU-friendly detector of "high-energy localised" patches using only the stem conv; our YOLOv8n universal patch is likely high-contrast, so it should light up the stem. Good candidate for the attack-detection/patch-localisation slot and as a mask source for our inpainting recover plugin (replace the oracle mask).
- Weakness for us: monopolist voting assumes ONE patch; our COCO eval places a patch on every person, so the voting rule breaks (same failure mode DisPatch reports for ObjectSeeker). Use LISF localisation + mask/inpaint all candidates instead.
- Adaptive attacker idea we can copy: penalise first-layer activation energy (cheap, differentiable) — a natural "stealth" term for our adaptive attack harness.
- Hardware/video parts are irrelevant to our lab.

## Bad Triangle Plugin Fit
- Kind: attack-detection / patch localisation + masking recover (detector-in-loop).
- Effort: S-M (stem activation hook + sliding window + k masked reruns; voting needs redesign for multi-person).
- CPU ok: yes (YOLOv8n reruns on k candidates; k small).
- Needs: forward hook on model.model[0]; alpha/beta tuning on clean COCO; adapt voting to detection outputs; pair with our inpaint backend.

## Open Questions
- Does YOLOv8's stem (stride-2 3x3 conv + SiLU) show the same clustering for our patch? Easy to measure.
- Behaviour with many persons/patches per image, or with low-contrast naturalistic patches.
- Published TCAD version may contain extra experiments not in the arXiv v1.

## Evidence Confidence
pdf_verified (arXiv v1 full text; TCAD published version not accessed), read 2026-11-21.

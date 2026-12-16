# Paper Review: ACAT — tracking the patch's "adversarial channels" in shallow layers for one-pass video defense

## Citation
- Title: Attention-Based Real-Time Defenses for Physical Adversarial Attacks in Vision Applications
- Authors: Giulio Rossolini, Alessandro Biondi, Giorgio Buttazzo (Scuola Superiore Sant'Anna, Pisa)
- Venue/year: ACM/IEEE ICCPS 2024, pp. 23-32
- ID: doi 10.1109/ICCPS61052.2024.00009; arXiv 2311.11191 (v1 read). The authors also host a PDF at retis.santannapisa.it (~giorgio/paps/2024/Rossolini-ICCPS24.pdf).
- Code: none found (no repo in the paper; a search turned up only PDFs)

## Problem
- Threat: physical/real-world adversarial objects (billboards, patches) against **semantic segmentation** for driving, not object detection. Patches are made with over-activation-aware EOT, where beta in [0,1] trades over-activation (detectability) for attack strength (Sec VI-A).
- Models: BiSeNet-X39, DDRNet-Slim23 (pretrained from CARLA-GeAR). No detectors.
- Motivation: earlier over-activation defenses (ZMask, AAAI 2023, same group) need two forward passes per attacked frame. That is too slow for video.

## Method (enough to reimplement)
- Builds on a single-frame "starting mask" from an existing detector of attacks (ZMask, or the GT mask as an oracle) (Alg 1, lines 4-12).
- **Adversarial trace** sigma^k in [0,1]^C: per-channel weights at a shallow layer l (DDRNet: output of the 2nd block; BiSeNet: 1st context layer).
- Heatmap H^k = noise_filter( sum_c (sigma^k)^tau * h^{l,k} ), with tau = 2 (Eq 3). Binary mask by threshold xi^k.
- Trace update (Eq 4): sigma^{k+1} = N( mean activation inside predicted mask - mean activation outside mask ) per channel, where N = ReLU + per-channel min-max. "Att+" is the inside term, "Att-" the outside term.
- Adaptive threshold (Eq 5): xi^{k+1} = max of the heatmap outside a dilated mask + (70th percentile - mean) of the same region as a safety margin.
- Masking happens inside the network at layer l (multiply h^l by the mask), then the forward pass continues. That makes it **one pass per frame** while tracing.
- Reset: if the mask has fewer than lambda_M pixels, stop tracing and go back to the single-frame detector.
- Gaussian filter / dilation kernels: (5, 3) for BiSeNet, (31, 11) for DDRNet.
- Alarm logic: the "attack notified" decision comes from the starting detector (ZMask). ACAT itself tracks and masks.

## Experimental Setup
- CARLA-GeAR: 9 scenes x 50 images with adversarial billboards. These are not sequential, so trace updates are disabled there (Sec VI-B).
- Cityscapes demo videos: 3 sequences at 2048x1024 with a digital patch moving and scaling on sinusoids (Eq 6). Patches with beta = 0.6 and 0.8.
- Metrics: task mIoU (CARLA) and binary Mask-IoU vs the GT patch mask (Cityscapes).
- Baselines: LGS, ZMask. MaskNet in timing only.
- Hardware: 8x A100.

## Results
| Result (source) | Number |
|---|---|
| ACAT_GT Mask-IoU, full config (Att+, Att-, Upd, NF): BiSeNet beta 0.6/0.8 (Tab II) | 92.23 / 92.18 |
| ACAT_GT Mask-IoU, full config: DDRNet beta 0.6/0.8 (Tab II) | 86.12 / 86.42 |
| No attention (noise filter only): BiSeNet / DDRNet (Tab II) | 11.9-16.2 / 0.00-0.01 |
| ZMask Mask-IoU: BiSeNet / DDRNet, beta 0.6, 0.8 (Sec VI-C) | 0.66, 0.75 / 0.70, 0.72 |
| Layer ablation DDRNet: layer 2 / 3 / 5 (Fig 6) | 86.12/86.42, 72.05/61.32, 52.47/49.73 |
| CARLA mIoU (Tab I) | ACAT generally closes more of the drop than ZMask/LGS, with few resets. Per-cell values were not reliably extractable from the PDF layout, so I'm not quoting them. |
| Timing (Fig 7) | Bar chart only. Text: ZMask is about 2x baseline when an attack is detected; ACAT "halving inference times" vs two-pass defenses; LGS similar time to ACAT. |

- Alarm metrics (TPR/FPR/AUC): **not reported**. Evaluation is mask quality and restored task mIoU. ACAT does restore outputs through in-network masking.
- Insight: channel-attention weights are needed. A plain channel sum over shallow features cannot find the patch (Sec IV-A; Tab II rows without attention).

## Adaptive-Attack Evaluation
- Partial only. The beta knob produces patches with *less* over-activation (an attacker trying to stay hidden), tested at beta = 0.6 and 0.8. No attacker optimises against ACAT's trace/threshold or against the ZMask initialiser, and there is no white-box BPDA.
- A trace-aware attacker could spread activation across many channels, or change channels over time (a time-varying patch on a display), to break the "same channels persist" assumption the paper itself notes (Sec VI-C: Cityscapes clips are "rather static").

## Cost
- Once tracing: one forward pass (split at layer l) + a weighted channel sum + a Gaussian filter. No extra network.
- First attacked frame: a ZMask-style detection, two passes.
- No training of a new model. ZMask itself needs a calibration set (from the prior paper).

## Relevance to the Project
- Wrong task (segmentation) and video-only, so it can't be applied directly to Colin's still-image YOLO person benchmarks.
- Transferable insight for YOLO: over-activation of a small set of shallow-layer channels inside the patch region. A YOLOv8 version could compute per-channel mean activation inside vs outside a known patch mask (the oracle masks exist in patch-recover) on the first C2f/backbone stage. Then (a) check whether Colin's universal patch shows the same signature, and (b) mask features at that layer. That's a cheap diagnostic experiment and might also shed light on why YOLO26n resists (different feature statistics) — speculative, my idea.
- Over-activation defenses are known to be breakable by activation-regularised patches; beta here is a weak version of that. Any lab version must be stress-tested by adding an activation-norm penalty to the EOT-PGD attacker.

## Bad Triangle Plugin Fit
- Kind: attack-detection + in-network masking (feature-level patch removal). Needs a forward hook into YOLO's backbone.
- Effort: M (hooks + calibration + a starting detector. ZMask is not part of this paper, so the initialiser has to be ported or replaced with an oracle/NutNet mask).
- CPU ok? Yes: one pass plus cheap ops.
- Needs: video or a still-image variant (trace computed from the oracle mask on a calibration image, then reused across images — the "universal patch" case makes this plausible); an attacker with an activation penalty.

## Open Questions
- Does the shallow-channel signature exist for detector patches on YOLOv8/YOLO26?
- Performance against a patch that is explicitly trace-aware?
- Real wall-clock numbers (only a figure).
- Alarm FPR on clean video (how often ZMask's false alarm starts a trace).

## Evidence Confidence
pdf_verified (full arXiv v1 via pdftotext; Table I cell layout garbled, so only qualitative claims are taken from it), read 2026-11-21.

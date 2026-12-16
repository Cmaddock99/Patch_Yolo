# Paper Review: Universal Defensive Frame (UDF) — a learned border pattern that counters person-hiding patches on frozen detectors

## Citation
- Title: Defending Person Detection Against Adversarial Patch Attack by Using Universal Defensive Frame
- Authors: Youngjoon Yu, Hong Joo Lee, Hakmin Lee, Yong Man Ro (KAIST)
- Venue/year: IEEE Transactions on Image Processing, vol. 31, pp. 6976-6990, 2022 (DOI 10.1109/TIP.2022.3217375). Read from arXiv 2204.13004 v2.
- Code: none found. The paper links only a demo video (youtu.be/hAXZWv95EPE) and the third-party attack code it used (github.com/wangzh0ng/adversarial_yolo2).

## Problem
- Threat model: physical-style universal person-hiding patches placed on people: Adv-Patch (Thys et al.), Adv-T-shirt and Adv-Cloak. They are optimized to suppress objectness. White-box attacker; an adaptive variant is included.
- Detectors: YOLOv2 (416x416) and Faster R-CNN, both COCO-pretrained, with weights kept frozen. Also ALFNet, CSP, LPRNet and ACSP pedestrian detectors (Table III).

## Method
- An input-side defense with no retraining. Learn one image-agnostic pattern d and paint it as a border of width w (80 px) around the outside of every input. The framed image is then resized to the detector input (Sec. V-A1).
- Competitive (min-max) generation, Algorithm 1:
  - Threatening patch t: minimize L_UTP = E[max objectness of framed, patched image] (Eq. 5).
  - Shielding frame s: minimize L_USF = || f(F(P(X,t), s)) - f(X) ||_r (Eq. 4). Here f is the full output vector (cls + obj + box). The goal is to make outputs on patched+framed images match clean outputs.
  - Alternate Kt=10 patch steps and Ks=10 frame steps (Adam) on sub-batches of M=16 images, for E=15 epochs, with error threshold delta=0.4 (Sec. V-A3, ablations in Tables VI-VIII, Fig. 7). Init: Gaussian noise; clip to [0,255].
- Inference: attach the frame and run the frozen detector.
- Conceptually this is adversarial training of a 1-parameter-set "input prompt" (an input border) instead of the model weights.

## Experimental Setup
- Data: INRIA Person (614 train / 288 test) and the authors' own FLIR security-entrance set (630 train / 187 val).
- Metric: person AP at confidence threshold 0.5.
- Attack settings follow each original paper. Patch Adam lr 0.03 with resize, scale, noise and brightness transforms.
- Comparisons: LGS, FNC (Table IV, adaptive) and Grad-Defense / Saha et al. (Table V).
- Hardware: single GTX 1080Ti.

## Results
| Setting (YOLOv2, INRIA) | No defense | UDF | Source |
|---|---|---|---|
| Clean | 89.63 | 88.92 | Tab. I |
| Adv-Patch (non-adaptive) | 18.80 | 51.96 | Tab. I |
| Adv-Cloak (non-adaptive) | 14.81 | 43.55 | Tab. I |
| Adv-T-shirt (non-adaptive) | 24.32 | 47.22 | Tab. I |
| Adv-Patch **adaptive** (patch optimized on framed images) | 18.80 | 44.49 | Tab. II |
| Adv-Cloak adaptive | 14.81 | 41.22 | Tab. II |
| Adv-T-shirt adaptive | 24.32 | 44.71 | Tab. II |
| Collected set, Adv-Patch adaptive | 1.90 | 45.32 | Tab. II |
| Faster R-CNN INRIA, Adv-Patch adaptive | 49.21 | 59.41 | Tab. II |

- Clean cost: -0.71 AP on YOLOv2 INRIA, about -0.3 to -0.7 elsewhere (Tab. I). Pedestrian detectors lose about 2-2.6 AP (Tab. III).
- Frame width: AP rises from w=40 to w=80, then saturates (Fig. 6). With a 1.5x patch: 44.72 with UDF vs 10.82 without (Sec. V-G).
- Combining with patch-augmented training (Faster R-CNN, adaptive attack): INRIA Adv-Patch goes from 54.21 (AT only) to 63.51 (AT + UDF) (Tab. X). UDF stacks on top of model hardening.
- Even the best defended numbers stay far below clean (about 41-45 AP vs 89 on YOLOv2).

## Adaptive-Attack Evaluation
- Yes, partially. Sec. V-C / Table II: a fixed UDF is applied to the test images, and new patches are optimized on the framed images. The attacker knows the frame exactly. This is a real white-box adaptive attack, since the frame is differentiable and simply part of the input.
- Gaps:
  - The frame is never re-optimized after the attacker adapts (single round).
  - No EOT over frame placement is needed (the frame is fixed), so this is fine.
  - Appendix A's gradient-equivalence argument is hand-wavy.
  - **No control with a blank or random border is reported.** Some of the gain could come from the image being shrunk by the 80-px frame plus resize, which makes the patch smaller in input pixels. This matters for interpretation.

## Cost
- Training: about 5 GPU-hours on one GTX 1080Ti to optimize the frame (Sec. V-F). Detector weights are untouched.
- Inference: YOLOv2 23.1 -> 28.3 ms/img and Faster R-CNN 70.0 -> 83.1 ms/img (Tab. IX), mostly from the larger input. Effective resolution of the content drops.

## Relevance to the Project
- High as a cheap baseline and as a stackable layer. It works on frozen YOLOv8n with no change to ultralytics weights. The project's universal patch + EOT-PGD code is already most of the "threatening patch" half.
- A natural foil to PBCAT: weight hardening vs. input prompt, and Table X suggests they stack.
- Caveat: the paper tested YOLOv2 and objectness-based losses. For v8 (no objectness) and YOLO26, the threat loss should be the max person-class score, which the project already uses. Transfer to YOLO26 is untested.

## Bad Triangle Plugin Fit
- Kind: preprocess plugin ("defensive_frame": pad with the learned border, then letterbox) plus an offline generator script.
- Effort: S for the inference plugin, M for the generator (alternating patch/frame optimization reusing the existing patch trainer).
- CPU ok: inference yes (cheap). Generation is slow on 4 CPU cores but feasible on a small person subset. Colab T4 (my estimate): well under one session, since the paper needed 5 h on a 1080Ti for YOLOv2. YOLOv8n is smaller.
- Needs: the frame-aware adaptive attacker (patch optimized on framed images) must be the default eval. Also a blank-border control.

## Open Questions
- How much of the robustness comes from downscaling alone? Needs a gray/zero-frame ablation.
- Does a full co-adaptive attacker (several rounds, or a larger patch) erase the gain?
- Does it work for anchor-free v8/YOLO11 and the NMS-free YOLO26 head?
- What about performance on COCO-scale crowded scenes, beyond INRIA and a 187-image collected set?

## Evidence Confidence
pdf_verified (full arXiv v2 text read via pdftotext. Table I/II columns were reconstructed from the layout and cross-checked against the Sec. V-B text and the ar5iv HTML table row "Adv-Patch 18.80 51.96 49.21 69.32"), read 2026-11-21.

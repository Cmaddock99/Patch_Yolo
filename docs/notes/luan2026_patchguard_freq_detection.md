# Paper Review: PatchGuard-Freq — ResNet-18 + frequency-branch "is this frame attacked?" gate, plus patch fine-tuning of YOLOv8n

## Citation
- Title: PatchGuard-Freq: Zero-Overhead Adversarial Patch Defense via Frequency Detection and Data-Driven Robustness
- Authors: Dejie Luan, Chenghua Li, Chunjie Zhang (corresponding), Peng Li, Huachang Yang (Beijing Jiaotong Univ., Nanjing Forestry Univ., China Academy of Railway Sciences)
- Venue/year: MDPI Computers 2026, 15, 631 (published 19 Sep 2026)
- ID: doi 10.3390/computers15090631
- Code: none found. Data Availability says code and result files are "available from the corresponding author upon reasonable request".

## Problem
- Threat: DPatch-style hiding patches on traffic signs, digital only. Two threat models: non-adaptive, and adaptive (joint loss to attack YOLOv8 and evade the gate) (Sec 3.1).
- Detector: YOLOv8n at 416 px. The only modern-YOLO paper in this batch.
- Goal: a defense cheap enough for latency-constrained ADAS/dashcam hardware.

## Method (enough to reimplement)
Two components that can be deployed independently:
1. **PatchGuard-Freq gate** (Sec 3.3, Fig 3): a binary clean/attacked image classifier.
   - Spatial branch: ImageNet ResNet-18 -> GAP -> 512-d.
   - Frequency branch: one of DWT (1-level Haar, 12 channels), FFT (3 channels) or block DCT 8x8 (64 channels), then a 2-layer conv (32 -> 64, BN, ReLU) -> GAP -> FC 512-d (0.19 M params).
   - The two are concatenated to 1024-d, then a 2-layer MLP head (dropout 0.3) and cross-entropy.
   - Training: balanced sampling, each image patched with DPatch with p = 0.5 (Alg 1), AdamW lr 1e-4, wd 1e-4, batch 32.
2. **Adversarial fine-tuning** (Sec 3.4, Alg 2): fine-tune YOLOv8n on clean + patched copies of every training image, keeping the original GT boxes. Patch placed at the sign bbox. 100 epochs, lr 1e-4 cosine, batch 32.
3. **Defense-aware gate training** (Sec 3.5): generate adaptive patches (max YOLO loss + penalise the gate's "attacked" probability), add them labelled "attacked", retrain the gate. Run as a 4-round arms race.

## Experimental Setup
- Data (Sec 4.1): COCO_stop (674 train / 284 test), LISA_stop (147/63), TrafficSign from GTSRB (2,250 / 12,630, 2,000-image eval subset), LISA_full (9 classes, 629/271).
- Patches: DPatch, PGD/Adam lr 0.03, 300 iterations against YOLOv8n, training images only. Sizes 64/110/320 px (about 10/30/59% of a 200 px sign).
- Gate test placement: a fresh 110x110 patch at a uniformly random position.
- 5 seeds per configuration (Sec 4.1). Latency on an RTX 5090, FP16 (Sec 5.1.1).
- Baselines: 7 pixel preprocessors, SSIM-AE reconstruction (their re-implementation). No SAC, Jedi or NutNet comparison in the experiments.

## Results
| Metric (source) | Value |
|---|---|
| Clean YOLOv8n mAP50 COCO_stop (Tab 3) | 83.88% |
| Attacked, 320 px random patch (Tab 4) | 12.60 +/- 2.76% |
| Gate, spatial-only and all combined variants: AUC / FPR, all 4 datasets (Tab 5) | 1.0 / 0.000 |
| Gate, frequency-only AUC: COCO / LISA / LISA_full / TrafficSign (Tab 5 note) | 0.5895 / 0.5840 / 0.7460 / 0.9997 |
| Gate separation margin, clean vs attacked scores (Sec 4.4) | 0.496-0.881 (disjoint) |
| Adaptive attack vs baseline gate, TPR (Tab 6) | 0% |
| After 1 round of defense-aware training, TPR on fresh adaptive patches, rounds 2-4 (Tab 6) | 100%, FPR 0% |
| Defense-aware gate vs 64x64 adaptive patch (Tab 7) | TPR 38% |
| Best preprocessing (median k=7), attacked mAP (Tab 8) | 24.39% vs 20.08% |
| SSIM-AE reconstruction, attacked mAP (Tab 10) | 32.72%, +7.0 ms |
| Adv. fine-tune, 110 px: attacked mAP / clean mAP (Tab 9) | 19.41 -> 68.44% / 83.18% |
| Adv. fine-tune, 64 px / 320 px attacked (Tab 9) | 37.88 -> 75.86% / 12.75 -> 55.80% |
| Gate cost (Sec 5.1.1, Tab 10) | +1.5 ms GPU FP16, 17.5 ms CPU, 14.40 vs 8.08 GFLOPs detector-only pipeline |

- Detection-style metrics: TPR, FPR, ROC/AUC, Youden threshold, and a separation margin. The gate itself does **not** restore detections. Restoration comes from the separate fine-tuned detector.
- Honest null result (Sec 4.4, Sec 6): the frequency branch adds nothing. The spatial ResNet alone gets AUC 1.0. Frequency-only works only when the patch covers 95-97% of the input. The authors call the task "easy" and the scores "an upper bound".

## Adaptive-Attack Evaluation
- Gate: yes. A white-box joint attack drives TPR to 0%. After retraining on adaptive patches, TPR is 100% on fresh adaptive patches of the same family, but 38% for 64 px patches (Tab 6-7). The arms race only shows the defender catching up on a family it has seen. The attacker is not allowed to re-adapt to the retrained gate with a stronger budget (300 PGD iterations was the fixed budget; round-specific budget not stated beyond "fresh adaptive patch").
- Fine-tuned detector: no clear adaptive evaluation. Patches are "optimized ... against YOLOv8n". The text does not say they were re-optimised against the fine-tuned weights. If not, the 68.44% is a transfer number, not robust accuracy. This is my reading of Sec 4.1/Tab 9, so treat it as a likely gap.
- Gate and fine-tuned detector are never attacked jointly as a system.

## Cost
- Gate: ResNet-18 scale, +1.5 ms on an RTX 5090, **17.5 ms on CPU**. The FLOPs exceed the detector's own (Sec 5.1.2). The authors say "lightweight" means "comparable to the detector".
- Fine-tuning: 100 epochs on a few hundred images, zero inference overhead. Needs bbox annotations.
- GPU: RTX 5090 for all measurements. Embedded hardware not measured.

## Relevance to the Project
- Same detector family (YOLOv8n) and the same evaluation pattern Colin needs. Its adversarial fine-tuning arm is basically a light PBCAT baseline: a fixed DPatch mixed 50/50 into training gives +49 mAP on stop signs. That is a useful sanity target for Colin's planned PBCAT-style fine-tuning on COCO persons, and a warning to re-attack the fine-tuned model (adaptive) rather than reuse the old patch.
- Main lesson for fair alarm evaluation: AUC = 1.0 against a known, fixed patch family is close to meaningless. Colin should report (a) a held-out patch family, (b) an adaptive patch against the gate, and (c) a small-patch generalisation (Tab 7's 38%). Also report the score-margin and overlap analysis (Sec 4.4), a nice, cheap rigor touch.
- The 7-preprocessor null result (median/Gaussian/DWT give only +2-4 mAP) matches the lab's jpeg/bit-depth/median baselines and supports the plan to treat them only as weak baselines.

## Bad Triangle Plugin Fit
- Kind: attack-detection (image-level binary gate). Restores nothing on its own.
- Effort: S for the gate (ResNet-18 classifier on patched vs clean images, train on Colab or even CPU for a few hundred images). The fine-tune arm overlaps with the planned PBCAT plugin.
- CPU ok? Yes for inference (17.5 ms). Training is better on Colab.
- Needs: patched/clean training pairs from the existing patch generator, a held-out patch family for test, and an adaptive gate-evasion loss term in the adaptive attacker.

## Open Questions
- Was the fine-tuned detector evaluated against patches re-optimised on it?
- Gate performance on unseen patch families (e.g. naturalistic, low-contrast) is not reported.
- How would a gate trained on stop signs transfer to persons? Not evaluated.
- No physical tests. Brightness/contrast sweep only (Sec 6).

## Evidence Confidence
pdf_verified (full local PDF via pdftotext), read 2026-11-21.

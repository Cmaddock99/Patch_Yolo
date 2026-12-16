# Paper Review: Higher-Order Adversarial Patches — repeated patch / adversarial-training cycles on ultralytics YOLOv10

## Citation
- Title: Higher-Order Adversarial Patches for Real-Time Object Detectors
- Authors: Jens Bayer, Stefan Becker, David Münch, Michael Arens, Jürgen Beyerer (Fraunhofer IOSB / KIT)
- Venue/year: arXiv preprint 2601.04991 v1, 8 Jan 2026
- Code: https://github.com/JensBayer/HigherOrder. It contains `adv_ultralytics.patch`, a diff against ultralytics touching data/augment.py, detect/train.py, nn/modules/head.py and utils/torch_utils.py, plus `scripts/train` and `scripts/evaluate`. The README links hardened models at huggingface.co/jenso/HigherOrder. Checked via the GitHub API on 2026-11-21; the code itself was not run.

## Problem
- Threat model: white-box universal person-evasion patch (suppress person confidence). Transfer to other YOLOs is treated as gray-box (Sec. 3.1).
- Question: if you alternate "optimize patch on model n" and "adversarially train model n+1 on those patches" (a cat-and-mouse game, Fig. 1), does it converge to a robust model? How strong do the higher-order patches get?
- Detector: ultralytics YOLOv10b. Transfer targets: 21 COCO-pretrained YOLOv9/10/11/12 models (Sec. 5.3).

## Method
- Patch loss (Eq. 1): L = l_obj*L_obj + l_smt*L_smooth + l_val*L_validity. YOLOv10 has no objectness, so they use **pre-sigmoid person confidences from BOTH heads (one-to-one and one-to-many)** (Sec. 4.3).
- Patch training (Sec. 4.4): 256x256 patch, random init, AdamW lr 0.01 (x0.1 every 50 epochs), 150 epochs. Augmentations: color jitter, rotation ±30°, perspective, and resize to 0.3-0.6 of the bbox shorter side. Trained on the INRIA Person train positives.
- Adversarial training (Sec. 4.5): the ultralytics training script with an extra augmentation. Before mosaic, each GT person box gets a random patch from the current patch pool with probability 0.25. Patches are not augmented, only resized to 0.75-0.9 of the box shorter side. AdamW, **100 epochs on full COCO train**, ultralytics default hyperparameters.
- **This is "static patch augmentation", not online attack-in-the-loop AT.** Patches are fixed during each model's training. That differs from PBCAT, which crafts adversarial patches per batch.
- Four regimes (Sec. 4.1):
  - k=1 or k=3 new patches per order.
  - Non-successive: train only on the latest order's patches.
  - Successive: train on all previous orders' patches.
  - Orders run to model 5 / patch 6.

## Experimental Setup
- Evaluation on COCO val2017, person AP@[.5:.95].
- Patch pasted at the box center with p_box=0.5. The same patch is also "hallucinated" at random positions with p_hal=0.5.
- Patch size is 50% of the box shorter side. An appendix with 25% and 75% is mentioned but **not present in the arXiv v1 PDF I read**.
- Metric is ΔAP = AP_grayscale − AP_patch, averaged over 4 held-out validation patches per order. A grayscale patch is the occlusion baseline (11 gray levels).

## Results
| Item | Value | Source |
|---|---|---|
| Clean AP, order-0 YOLOv10b | 0.59 | Tab. 1 |
| Clean AP, all hardened models | 0.58-0.59 | Tab. 1 |
| Grayscale-occlusion AP | 0.52 (order 0) -> 0.52-0.54 (hardened) | Tab. 1 |
| ΔAP, order-0 model vs its own 1st-order patch | 0.04 | Fig. 2 |
| ΔAP, order-0 model vs 2nd-order patch (made on hardened model) | 0.16 / 0.06 / 0.19 / 0.08 (NS1 / S1 / NS3 / S3) | Fig. 2 |
| Adaptive diagonal, model n vs fresh patch n+1, Successive k=1 | 0.07, 0.17, 0.17, 0.05, 0.18 (n=1..5) | Fig. 2 |
| Same, Successive k=3 | 0.09, 0.11, 0.13, 0.05, 0.10 | Fig. 2 |
| Worst cell overall | ΔAP 0.21 (S1, model 1 vs patch 6) | Fig. 2 |
| NS k=1 grid mean | 0.10 ± 0.06 | Sec. 5.2 |
| Patch optimization cost | about 3.5 h per patch (RTX 4090 + i9-7980XE) | Sec. 5.4 |

- Takeaways:
  1. Hardened models resist old patches: ΔAP is about 0 for 1st-order patches on every hardened model.
  2. A fresh patch made against the hardened model still costs 0.05-0.18 AP@[.5:.95]. That is often **more** than the 1st-order patch cost the undefended model.
  3. Higher-order patches transfer better to 21 unhardened YOLOv9-12 models (Fig. 3).
  4. Successive training with k=3 gives the lowest drops, but there is no convergence in 5 rounds.
- Authors' conclusion: "solely adversarial training is not sufficient" (Abstract, Sec. 6).
- Caveat: the absolute attack is weak. The order-0 drop from a 1st-order patch is only 0.04 AP, likely because of the INRIA -> COCO shift and 50% patch size, as they acknowledge in Sec. 5.4.

## Adaptive-Attack Evaluation
- Yes, by construction: each patch order n+1 is a white-box patch optimized against the hardened model n. These are the diagonal cells in Fig. 2. This is the right protocol for testing a fortify loop.
- Limits:
  - Only universal patches. No per-image or online PGD.
  - Patch-train distribution (INRIA) differs from AT/eval (COCO).
  - AT resize range (0.75-0.9) differs from eval (0.5).
  - Only 4 validation patches per cell; standard deviations shown only in Fig. 3.

## Cost
- Training: 100-epoch full-COCO YOLOv10b training **per order per regime** (up to 5 orders x 4 regimes). GPU hours for AT are not reported. Patch generation takes about 3.5 h each on an RTX 4090 (k=3 means 3 per order, plus 4 validation patches).
- Inference overhead: none (same architecture).
- Clean-accuracy cost: about -0.01 AP@[.5:.95] (0.59 -> 0.58, Tab. 1). Very small.
- Colab estimate (mine): 100 COCO epochs per order is not feasible on a T4/L4 session, even for v8n (many hours per epoch-set; days in total). Fine-tuning YOLOv8n from pretrained weights for about 5-15 epochs on the COCO person subset per round, plus one v8n patch (likely 1-3 h on an L4), makes one round about 1 session. A 3-round loop is a multi-session project.

## Relevance to the Project
- Very high for the planned fortify loop. It is the closest existing evidence, done in ultralytics, with a public ultralytics patch file.
- Lessons:
  1. Static patch augmentation buys robustness only to seen patches. Expect the adaptive attacker to recover most of the drop.
  2. Keep a growing patch pool (successive) and use more than 1 patch per round.
  3. Evaluate the diagonal (fresh patch vs current model) as the headline number.
- YOLO26 link: they attack both v10 heads (one2one + one2many). A YOLO26 attack that uses only the one2one head output may be gradient-weak. Attacking both heads at train time (the one2many head is still present in training mode) is a concrete hypothesis for the project's 16% YOLO26 result.
- Contrast with PBCAT: PBCAT generates attacks online every batch (closer to Madry-style AT). This paper shows why the offline/static version is not enough.

## Bad Triangle Plugin Fit
- Kind: evaluation-method / model-hardening orchestration: a "fortify loop" runner (patch -> AT -> fresh patch) plus a heatmap report (model order x patch order).
- Effort: M. Reuse the existing patch trainer. Port `adv_ultralytics.patch` (patch-applier augmentation before mosaic, 0.25 prob) to the current ultralytics version.
- CPU ok: no for AT and patch training; yes for the heatmap evaluation on small subsets.
- Needs: Colab sessions per round, a patch pool on Drive, and fixed-seed evaluation (p_box, p_hal, grayscale baseline).

## Open Questions
- Does online per-batch patch AT (PBCAT-style) close the diagonal gap where static augmentation could not?
- Does the game converge with more rounds? (Authors' future work.)
- What are the 25% and 75% patch-size results? The appendix was missing from v1.
- What is the AT GPU cost per order?
- How much did the domain shift (INRIA patches vs COCO evaluation) weaken all patches?

## Evidence Confidence
pdf_verified. Full arXiv v1 text read via pdftotext. Fig. 2 numbers were read from a rendered page image, since the text layer was scrambled. The repo contents were checked via the GitHub API. Read 2026-11-21.

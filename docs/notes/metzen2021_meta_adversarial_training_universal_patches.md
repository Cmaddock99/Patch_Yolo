# Paper Review: MAT (Metzen et al. 2021) — adversarial training against UNIVERSAL patches using a meta-learned pool of patches

## Citation
- Title: Meta Adversarial Training against Universal Patches
- Authors: Jan Hendrik Metzen, Nicole Finnie, Robin Hutmacher (Bosch Center for AI)
- Venue/year: ICML 2021 Workshop "A Blessing in Disguise: The Prospects and Perils of Adversarial ML" (arXiv v2, 22 Jun 2021)
- arXiv: 2101.11453 (checked: title matches)
- Code: https://github.com/boschresearch/meta-adversarial-training (footnote 1 of the paper)

## Problem
- Threat model: a digital universal patch (one patch for all inputs), white-box, at a random position.
- Classification: a 24x24 patch on 64x64 Tiny ImageNet (about 14% of the image), translated up to 26 px.
- Detection: a 64x64 patch on 1280x704 images (0.45% of the image), translated up to (512, 282) px. The patch is placed so it does NOT overlap any ground-truth object (off-object / contextual patch, Sec C.4).
- Goals: blindness (missing true objects, measured by recall) and false positives (measured by mAP).
- Detector: YOLOv3 trained from scratch for traffic lights, with GroupNorm + weight standardization instead of BatchNorm.

## Method
- Problem with standard adversarial training: the best universal patch depends on the current weights, and recomputing it every step is too expensive.
- MAT keeps a pool P of "meta-patches". Each one has a fixed random target class (assigned round-robin) and a fixed I-FGSM step size (log-uniform in [1e-4, 0.1]). Init is uniform random, or "data init" (a training image of the target class resized to patch size, like CutMix).
- Per training sample (Algorithm 1):
  1. SELECT: draw F random (meta-patch, position) candidates and keep the one with the highest loss. F=1 means pure random choice (Alg 3).
  2. Inner maximization: K steps of targeted I-FGSM, starting from that meta-patch, on the same sample.
  3. Outer step: train the model (SGD/Adam) on the image with the patch applied.
  4. REPTILE update: meta_patch <- (1-beta)*meta_patch + beta*patch_K, with beta = 0.25. With a batch, average the patches that came from the same meta-patch.
- UAT is the special case K=1, beta=1, P=1.
- Settings used:
  - Tiny ImageNet "full": P=1000, data init, targeted, F=5, K=5.
  - Detection default: P=10, F=1, K=3, random init. The "+data" variant uses data init.
- The evaluation attack never reuses the meta-patches:
  - S-PGD universal attack: 2500 steps (cls) / 4000 steps (det).
  - Grid over step size, momentum, low-pass cutoff (25-250), and random vs data init.
  - Three attacker losses for detection: standard; minus objectness; ignore false positives (the blindness attack).
  - A "transfer" attack that reuses patches from earlier epochs.
  - The reported number is the worst case over the grid.

## Experimental Setup
- Tiny ImageNet:
  - Model: ResNet (4 stacks, GN+WS), from scratch.
  - Training: 75 epochs, SGD lr 0.033 cosine, batch 128, 5 seeds.
  - Baselines: Standard, CutMix, PatchUniform, AT, SAT, UAT.
- Bosch Small Traffic Lights:
  - Model: YOLOv3 from scratch.
  - Training: Adam lr 1e-4 cosine, 15 epochs, batch 1.
  - Thresholds: confidence 0.3, NMS IoU 0.1. Metrics: mR and mAP at IoU 0.1.

## Results
| Setting (source) | Clean | Worst-case universal patch |
|---|---|---|
| TinyImageNet Standard acc (Table 1) | 0.55 | 0.02 |
| TinyImageNet AT / SAT / UAT acc (Table 1) | 0.57 / 0.58 / 0.49 | 0.06 / 0.06 / 0.09 |
| TinyImageNet MAT full acc (Table 1) | 0.59 | 0.53 |
| TinyImageNet Patch-RS (gradient-free) acc, Std/AT/SAT/UAT/MAT (Table 7) | — | 0.048/0.229/0.255/0.267/0.569 |
| Traffic lights YOLOv3 Standard mR / mAP (Tables 2, 10) | 0.47 / 0.41 | 0.37 / 0.09 |
| Traffic lights UAT mR / mAP (Table 10) | 0.47 / 0.41 | 0.45 / 0.26 |
| Traffic lights MAT default mR / mAP (Table 10) | 0.45 / 0.41 | 0.43 / 0.35 |
| Traffic lights MAT +data init mR / mAP (Table 10) | 0.45 / 0.41 | 0.42 / 0.38 |

- Ablations (Table 10): K=1 gives mAP 0.27; K=1 with P=1 gives 0.17. Every MAT component matters.
- Clean accuracy is NOT reduced on Tiny ImageNet (+4 pts over standard). For universal L-inf perturbations (Table 9), MAT does reduce clean accuracy (0.48 vs 0.55).
- Low-frequency patches were the strongest at causing false positives (Sec D.2).

## Adaptive-Attack Evaluation
- Yes, fairly strong for a 2021 paper:
  - White-box universal patch attacks are recomputed on the final defended model with a wide hyperparameter grid and the worst case reported.
  - Data-init and low-frequency variants, plus a transfer attack from earlier checkpoints.
  - Gradient-free Patch-RS (Sparse-RS) to rule out gradient masking.
- Limitations:
  - Universal patches only. Per-image patches and EOT/physical patches are not evaluated.
  - Detection patches never overlap objects, so on-object (worn) patches like ours are untested.

## Cost
- Training cost is about the same as K-step PGD adversarial training: (K+1)(fwd+bwd) per step plus F extra forward passes (Sec A.2).
- Tiny ImageNet: about 2 days on one V100, about 1 h more than AT, versus about 11 h for standard training.
- Detection training time is not reported.
- Inference overhead: none (plain model, no test-time component).

## Relevance to the Project
- This is the closest published recipe to our threat model: a universal patch against a YOLO detector. MAT's universal-patch pool is a natural upgrade to the planned PBCAT fine-tune, which uses per-image patches.
- Key idea to borrow: keep a pool of ~10-50 meta-patches (data-initialized, e.g. from crops of COCO persons) that persist across batches. Refine each for K=3 steps per batch and REPTILE-update it. Our universal patch is built over many images, so it is exactly the "slowly found strong patch" that per-batch PGD from scratch fails to simulate.
- Differences to account for:
  - The paper used YOLOv3 from scratch with GroupNorm. Our case is fine-tuning a pretrained YOLOv8n with BatchNorm.
  - Our patch is on the person (25% of person height), not off-object.
  - Our target is single-class person suppression (blindness), so random target classes add little. Diversity would have to come from step size, init and placement.
- Evaluation lesson for the Bad Triangle adaptive attacker: report the worst case over a grid (random vs data init, low-pass filter, several step sizes) and add a gradient-free attack. This is directly relevant to whether YOLO26's 16% suppression is real robustness or a weak or poorly tuned attack.

## Bad Triangle Plugin Fit
- Plugin kinds:
  - model-hardening: a MAT training callback for ultralytics.
  - attack/eval: an S-PGD universal patch with a hyperparameter grid, a low-pass option and data init.
- Effort: M for the eval attack grid (we already have EOT-PGD). M-L for training: a custom ultralytics trainer hook that applies the patch to the batch inside on-person boxes and keeps the meta-patch pool state.
- CPU ok? The eval attack yes (slow). Training no.
- Needs: the official repo as reference, and a COCO person subset. The repo is TensorFlow, archived, and covers Tiny ImageNet only per its GitHub description; there is no detection code. So port the algorithm (Alg 1-3) to PyTorch/ultralytics rather than reuse the code.
- Colab feasibility (my estimate): YOLOv8n fine-tune at 640, K=3 gives about 4x the step cost. Roughly 30 epochs on ~20k COCO-person images in about 4-8 h on an L4, or longer on a T4 (split across sessions with checkpoints). Feasible.

## Open Questions
- Does MAT transfer to on-object patches and to pretrained BN models fine-tuned briefly?
- How does it interact with EOT and physical patches?
- Clean mAP cost on COCO persons is unknown.
- A workshop paper with a small detection dataset and 4 classes. No large-scale detection benchmark.

## Evidence Confidence
pdf_verified (full arXiv PDF incl. appendix read), read 2026-11-21.

# Paper Review: Using Feature Alignment Can Improve Clean Average Precision and Adversarial Robustness in Object Detection

## Citation
- Title: Using Feature Alignment Can Improve Clean Average Precision and Adversarial Robustness in Object Detection
- Authors: Weipeng Xu, Hongcheng Huang, Shaoyou Pan
- Venue/year: NOT STATED (arXiv preprint, 2020)
- arXiv: 2012.04382v2
- Code: https://github.com/grispeut/Feature-Alignment.git

## Problem
- Threat model: Attacker generates adversarial perturbations with a fixed budget ε = 0.03 (evaluation) or ε = 0.01 (training) using PGD attacks; the paper does not explicitly describe what the attacker knows beyond the standard adversarial training formulation.
- Attacks used: PGD-1, PGD-2, PGD-3 (training); PGD-1, PGD-3, PGD-5, PGD-10 (evaluation)
- Models: YOLO-V3 (one-stage), FASTER-RCNN-FPN with ResNet-50 backbone (two-stage)
- Datasets: PASCAL VOC (2007+2012 trainval for training, 2007 test for evaluation), MS-COCO (train+val minus minival 2014 for training, minival 2014 for evaluation)

## Method
- Proposes feature alignment on the middle layer (last layer of backbone) to stabilize the network before that layer, reducing the Lipschitz product and thus the probability of adversarial examples.
- Introduces two modules: KDFA (Knowledge-Distilled Feature Alignment), which uses a clean-trained teacher network's middle-layer features as a prior, and SSFA (Self-Supervised Feature Alignment), which maximizes cosine similarity between clean and adversarial middle-layer features of the student network.
- High-dimensional middle-layer features are projected to a C-dimensional manifold via average pooling before alignment; a stop-gradient is applied when computing the clean-image feature in the student network (inspired by SimSiam).
- A base model is first trained on clean data, then used as the teacher for KDFA and as initialization for adversarial training, to accelerate convergence and reduce clean AP drop.
- Training objective combines standard adversarial training loss with two cosine-similarity alignment terms weighted by β and γ.
- Training needed: Yes — adversarial training with PGD-1/2/3 (step size 0.01, ε = 0.01, α = 0.5), plus a prior clean-data training pass for the base/teacher model.

## Experimental Setup
- Adversarial budget ε = 0.03 for evaluation; ε = 0.01 for adversarial training.
- Metric: COCO-style AP at IoU threshold 0.5; advAP is the average AP under PGD-1, 3, 5, 10; acAP is the mean of advAP and clean AP.
- Hyperparameters: β = 10, γ = 10 for YOLO-V3; β = 1, γ = 1 for FASTER-RCNN-FPN.
- Image size, patch size, number of test images, hardware: NOT STATED.

## Results
| Setting | Number | Source |
|---|---|---|
| FPN, PGD-1 training, FA, clean AP (VOC) | 0.834 | Table 1 |
| FPN, PGD-1 training, FA, advAP (VOC) | 0.166 | Table 1 |
| FPN, PGD-1 training, FA, acAP (VOC) | 0.500 | Table 1 |
| FPN, PGD-3 training, FA, acAP (VOC) | 0.543 | Table 1 |
| YOLO, PGD-1 training, FA, clean AP (VOC) | 0.745 | Table 1 |
| YOLO, PGD-1 training, FA, advAP (VOC) | 0.217 | Table 1 |
| YOLO, PGD-1 training, FA, acAP (VOC) | 0.481 | Table 1 |
| YOLO, PGD-3 training, FA, acAP (VOC) | 0.459 | Table 1 |
| YOLO-V3, standard (clean) training, clean AP (COCO) | 0.545 | Table 2 |
| YOLO-V3, PGD-1 vanilla AT, clean AP (COCO) | 0.49 | Table 2 (row added by Hermes) |
| YOLO-V3, standard (clean) training, advAP (COCO) | 0.065 | Table 2 |
| YOLO-V3, standard (clean) training, acAP (COCO) | 0.305 | Table 2 |
| YOLO-V3, PGD-1 training, FA, clean AP (COCO) | 0.510 | Table 2 |
| YOLO-V3, PGD-1 training, FA, advAP (COCO) | 0.120 | Table 2 |
| YOLO-V3, PGD-1 training, FA, acAP (COCO) | 0.315 | Table 2 |

## Adaptive-Attack Evaluation
- Adaptive attack run: NO
- What was done: NOT STATED. The paper evaluates robustness against PGD attacks at various steps but does not run an attack specifically designed to defeat the feature alignment defense.

## Cost
- Training cost: NOT STATED (a base model is trained on clean data first, then adversarial training is performed, but no explicit cost is reported).
- Inference cost / speed: NOT STATED.
- Clean accuracy change: VOC YOLOv3 clean AP, trained with PGD-1/2/3: vanilla AT 0.724 / 0.665 / 0.604, FA 0.745 / 0.712 / 0.677 (Table 1). COCO YOLOv3 (PGD-1): standard (clean) training 0.545, vanilla AT 0.49, FA 0.510 (Table 2), so FA cuts AT's clean loss from 5.5 to 3.5 points. *(Line rewritten by Hermes: Qwen's version mixed VOC and COCO numbers and left out the COCO AT row.)*

## Quotes (copied by Qwen, verified against the source text)
1. "In this paper, we propose that using feature alignment of intermediate layer can improve clean AP and robustness in object detection."
2. "Feature alignment can reduce the unstability of network before M th layer, thereby reducing the probability of adversarial examples."
3. "When using PGD-3 in adversarial training, YOLO-V3 and FASTER-RCNN-FPN both achieve a higher acAP score at least 5 points than vanilla adversarial training, and a higher acAP score at least 4 points than using task oriented domain."
4. "We use the detector trained on the clean dataset as the teacher network, of which feature representation outputted by the middle layer on the clean data can be a good prior knowledge."

## Relevance to the Project (Hermes)
- The direct ancestor of UDFA (same first author), which `kd_v1` already copied. Its KDFA module is the same idea as `kd_v1`'s clean-teacher feature loss: a frozen clean-trained detector's middle-layer features as the target during adversarial training.
- Supports the `kd_v1` finding that a clean teacher protects clean accuracy: on VOC YOLOv3, vanilla AT clean AP falls 0.724 / 0.665 / 0.604 (PGD-1/2/3 training) while KDFA keeps 0.739 / 0.702 / 0.672 (Table 1). The gap grows with attack strength.
- Weak evidence for patches: L-inf PGD only (eps 0.03), no patch attack, no adaptive attack, YOLOv3/Faster R-CNN only. Doesn't answer the re-attack question.

## Bad Triangle Plugin Fit
- Kind: fortify training recipe (loss terms during adversarial fine-tuning).
- Effort: S. KDFA is already in YBT `lab.fortify.distill` as `kd_v1`'s feature loss (UDFA-style); SSFA (cosine between the student's clean and patched middle-layer features, stop-grad on clean) would be one more off-by-default term.
- CPU ok? no for training (Colab), yes for tests.

## Open Questions
- Does feature alignment still help when the adversary is a universal patch rather than per-image PGD?
- No adaptive attack: would a patch trained against the FA model get through like `kd_attack_v1` tested?

## Evidence Confidence
pdf_verified (arXiv HTML v2). Facts pulled by Qwen4-35B-A3B, then checked by Hermes: 4/4 quotes and 14/14 result numbers found in the source text. Hermes fixes: rewrote the "Clean accuracy change" line, relabelled "standard" as clean training (Fig. 3 caption), added the missing COCO AT row; Table 1 column groups (trained with PGD-1/2/3) confirmed. Read 2026-12-18.

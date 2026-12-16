# Paper Review: Objectness-Aware AT for YOLOv4 — L-inf adversarial training that adds an objectness-loss attack (not a patch defense)

## Citation
- Title: Adversarial Attack and Defense of YOLO Detectors in Autonomous Driving Scenarios
- Authors: Jung Im Choi, Qing Tian (Bowling Green State University)
- Venue/year: arXiv 2202.04781 v2 (3 Jul 2022). The PDF gives no venue.
- Code: none found (the paper links no code)

## Problem
- Threat model: white-box, **full-image L-inf perturbations** (FGSM / PGD-10, eps in {2,4,6,8}, presumably on a 0-255 scale). **There are no adversarial patches anywhere in the paper.**
- Detector: YOLOv4 with a CSPDarkNet53 backbone pretrained on COCO2017 (Sec. IV-A).
- Claim: attacks built on YOLO's objectness loss do much more damage than classification or localization attacks, so adversarial training should include objectness-loss adversaries.

## Method
- YOLOv4 loss = L_OBJ + L_LOC (CIoU) + L_CLS (Eq. 1-6). L_OBJ is BCE on objectness, split into obj and lambda_noobj * no-obj terms.
- Attack (Eq. 8): sign-gradient PGD/FGSM on one task loss at a time, giving x_obj, x_loc and x_cls.
- Defense (Algorithm 1, Eq. 9): for each batch, build all three FGSM adversaries (random init, "fast is better than free" style, eps=4). Keep the one with the highest total loss, then take one step on L(clean) + L(adv). This is a max-max scheme borrowed from Zhang & Wang 2019 (MTD), with objectness added.
- Variants compared: M_STD (clean only), M_ALL (adv from total loss), M_MTD (Zhang & Wang), M_LOC, M_CLS, M_OBJ (objectness-only adv) and M_OA (Algorithm 1).
- Reimplementation in ultralytics: v8 is anchor-free and has **no objectness branch** (cls + DFL/CIoU only). The "objectness" idea would map to the max class score / cls loss. The paper's core argument therefore does not carry over directly to YOLOv8.

## Experimental Setup
- Datasets: KITTI (car, cyclist, pedestrian; the 7,481 train images split in half for train/val) and "COCO traffic" (8 classes including person; 71,536 train / 3,028 test images).
- Training: 50 epochs, Adam, lr 1e-3, batch size 8 (Sec. IV-A). Metric: VOC mAP@0.5.
- Attacks for evaluation: PGD-10, step 1, eps in {2,4,6,8}. Table III uses eps=4 only.

## Results
| Item | KITTI | COCO traffic | Source |
|---|---|---|---|
| Clean mAP, standard model | 80.10 | 66.10 | Tab. I/II captions |
| Drop under PGD-10 A_obj, eps=8 | -55.83 | -47.08 | Tab. I/II |
| Drop under PGD-10 A_loc, eps=8 | -10.66 | -3.24 | Tab. I/II |
| M_STD mAP under A_obj (eps=4) | 28.43 | 22.17 | Tab. III |
| M_MTD (Zhang & Wang) under A_obj | 36.13 | 33.26 | Tab. III |
| M_OBJ under A_obj | **49.43** | 33.30 | Tab. III |
| M_OA under A_obj | 42.26 | **34.77** | Tab. III |
| Clean mAP of adversarially trained models | not reported | not reported | — |

- Headline claims: up to +21% mAP (KITTI) and +12.6% (COCO traffic) over the standard model under objectness PGD (Sec. IV-D).
- Even the best robust model keeps only about 35-49 mAP under eps=4 PGD, against 66-80 clean.

## Adaptive-Attack Evaluation
- Partial. The trained models are attacked with white-box PGD-10 computed on the defended model itself, which is standard AT evaluation (the attacker knows the weights). There is no expectation over transformations (EOT) and no stronger or longer attacks; only eps=4 is used in Table III. **No patch attacks were tested.**

## Cost
- Training: 50 epochs of YOLOv4 per variant. Each step costs about three extra forward/backward passes (three FGSM candidates) plus the clean and adversarial loss. GPU type and hours: not reported (they thank the Ohio Supercomputer Center).
- Inference overhead: none (same model).
- Clean-accuracy cost: **not reported**, a major gap.

## Relevance to the Project
- Low. This is L-inf AT, not patch AT, and the target is YOLOv4, whose objectness head was removed in YOLOv8, YOLO11 and YOLO26. The useful takeaway: when crafting adversaries for AT, pick the worst of several loss targets, e.g. "suppress max person-class score" vs. box loss. That matches the project's patch loss, which already targets the max class score.
- PBCAT already covers the patch case and is a stronger baseline.

## Bad Triangle Plugin Fit
- Kind: model-hardening (training recipe), not a runtime plugin. A possible tiny add-on: a "multi-loss worst-of-K" adversary option for the EOT-PGD attack plugin.
- Effort: M (custom ultralytics trainer hook that perturbs batches before the loss).
- CPU ok: no for training; yes for evaluating the resulting weights.
- Colab feasibility (my estimate): FGSM-AT costs about 3-4x clean training per epoch. YOLOv8n fine-tuning on a COCO person subset for ~10-20 epochs should fit a T4/L4 session (several hours). Full 50-epoch COCO-traffic training at 71k images is probably too long for one free session.

## Open Questions
- How much clean mAP does M_OA or M_OBJ lose? Not stated.
- Does L-inf AT transfer any robustness to patch attacks? Not tested.
- What is the analog for anchor-free, objectness-free v8/YOLO26 heads?
- How robust are the models to stronger attacks (more PGD steps, larger eps, AutoAttack-style)?

## Evidence Confidence
pdf_verified (full arXiv v2 text read via pdftotext), read 2026-11-21.

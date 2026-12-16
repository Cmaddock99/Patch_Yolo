# Paper Review: Zhang & Wang 2019 (MTD adversarial training) — the first adversarial-training recipe for one-stage detectors, built on per-task (cls vs loc) attacks

## Citation
- Title: Towards Adversarially Robust Object Detection
- Authors: Haichao Zhang, Jianyu Wang (Baidu Research)
- Venue/year: ICCV 2019 (arXiv v1 24 Jul 2019)
- arXiv: 1907.10310 (checked: title on the PDF matches)
- Code: none found (the paper gives no code link)

## Problem
- Threat model: white-box, image-wide L-infinity perturbation, budget eps = 8 (on a 0-255 scale, about PSNR 30). Untargeted attacks that use the classification loss, the localization loss, DAG or RAP.
- No patches. This is a whole-image, imperceptible-noise threat model. That is a different threat from our universal patch.
- Detectors: SSD-VGG16 (main), plus RFB-ResNet50, FSSD-DarkNet53, YOLOv3-DarkNet53 (416x416), and SSD with ResNet50/DarkNet53 backbones.

## Method
- Treat detection as multi-task learning: a shared base-net with a classification head and a localization head. NMS couples the two only at test time.
- Analysis (Sec 4.1, Fig 3-4):
  - (a) "Cross-task transfer": an attack built only on loss_cls also hurts localization, and the reverse is true too.
  - (b) The input gradients of the two task losses differ in magnitude and are only partly aligned, so they conflict.
- Formulation (Eq 4-5): min over theta of max over x' in (S_cls ∪ S_loc) of L. Here S_cls is the set of images that maximize loss_cls inside the eps-ball, and S_loc is the same for loss_loc.
- Algorithm 1, one training step per batch:
  1. Start from a random point x~ in the eps-ball.
  2. Take one FGSM step on loss_cls to get x_cls, and one FGSM step on loss_loc to get x_loc. Each step is projected back into the ball.
  3. For each sample, keep whichever of x_cls and x_loc gives the higher total loss L (a per-sample mask m).
  4. Train on the kept adversarial images only (no clean images in the batch).
- Baselines they compare:
  - CON: standard Madry-style adversarial training on the total loss.
  - CLS-only or LOC-only domains.
  - MTD: their method.
- Reimplementation for ultralytics: in v8DetectionLoss, take the box/DFL loss as "loc" and BCE cls as "cls". Do one FGSM per term, pick per image, train. It is cheap, about 3 forward/backward passes per step.

## Experimental Setup
- VOC 07+12 trainval (16k images), tested on VOC2007 test (4952 images).
- COCO train+valminusminival 2014, tested on minival (5k images).
- Metric: mAP@0.5.
- Training: all models trained FROM SCRATCH with SGD. lr 1e-2, momentum 0.9, wd 5e-4, batch 32, 300x300 input. LR steps at 40k/60k/80k iterations (VOC) and 180k/220k/260k (COCO).
- Attacks: PGD steps 1 to 20, eps 2 to 10. DAG and RAP are used only at test time (not used in training).

## Results
| Setting (source) | Clean | Attack |
|---|---|---|
| VOC SSD-VGG16 standard, loss_cls / loss_loc / DAG / RAP (Table 2) | 72.1 | 1.5 / 0.0 / 0.3 / 6.6 |
| VOC CON (plain adv. training) (Table 2) | 38.7 | 18.3 / 27.2 / 26.4 / 40.8 |
| VOC MTD (ours) (Table 2) | 48.0 | 29.1 / 31.9 / 28.5 / 44.9 |
| VOC YOLOv3-DarkNet53, DAG / RAP, STD vs ours (Table 4) | n/r | 0.1->27.6 / 8.1->44.3 |
| COCO SSD-VGG16 standard, RAP eps 8, 20 steps (Table 6) | 39.8 | 2.8 |
| COCO SSD-VGG16 MTD (Table 6) | 27.8 | 16.5 |
| COCO YOLOv3-DarkNet53 MTD (Table 6) | 24.0 | 21.5 |
| Transfer attacks from other backbones/archs onto the robust SSD-VGG16 (Table 5) | — | about 49.2-49.5 |

- Big clean-accuracy cost: VOC 72.1 -> 48.0, COCO 39.8 -> 27.8.
- Backbone (Table 3, VOC, DAG/RAP): VGG16 28.5/44.9, ResNet50 22.9/39.1, DarkNet53 26.2/46.6 after MTD. Backbone choice changes robust mAP by a few points only.

## Adaptive-Attack Evaluation
- Partial. All attacks are white-box and recomputed on the robust model: PGD up to 20 steps, with DAG and RAP held out from training.
- Not done: AutoAttack, gradient-masking checks, or patch attacks. The one-step FGSM training raises some risk of overfitting to single-step attacks (catastrophic overfitting), but the curves out to 20 PGD steps stay flat (Fig 5).

## Cost
- Training: about 3x the cost of a clean step (2 FGSM gradient passes + 1 update). Training is from scratch for 120k (VOC) / 260k (COCO) iterations. GPU type and hours are not reported.
- Inference overhead: none (same model).

## Relevance to the Project
- First paper to show that adversarial training works for detectors, including a YOLOv3 variant.
- Lesson for our PBCAT plan: use both cls and box losses as attack sources rather than only the objectness/cls score. Patch attacks on YOLOv8 usually maximize the class-score loss only.
- The robustness/accuracy trade-off is severe for L-inf noise trained from scratch. Fine-tuning a pretrained YOLOv8n with patch AT (PBCAT-style) should hurt clean AP much less, but expect some loss.
- Says nothing about YOLO26 or NMS-free heads. Note that it measures cls/loc performance BEFORE NMS (Sec 4.1) so that NMS effects do not hide the result. This is relevant to the YOLO26 "measurement artifact" question: compare pre-NMS/raw-head scores between v8 and 26.

## Bad Triangle Plugin Fit
- Plugin kind: model-hardening (training recipe), plus an attack (per-task FGSM/PGD on loss_cls vs loss_loc) usable as an evaluation attack.
- Effort: M (custom training loop hooking the ultralytics loss terms).
- CPU ok? The attack/eval part yes (slowly). Training no.
- Needs: access to the separate v8DetectionLoss components, and a COCO person subset.
- Colab feasibility (my estimate): fine-tuning (not from scratch) YOLOv8n on a COCO-person subset at 3x step cost is about 3-6 h on a T4 for ~30-50 epochs of 20k images. Feasible. Full from-scratch reproduction is not.

## Open Questions
- Does the cls/loc task-domain trick help against patches, or only L-inf noise?
- What happens with DFL (distribution focal loss) box heads like YOLOv8's, which differ from SSD's smooth-L1?
- Would mixing clean images into training reduce the large clean-mAP drop?

## Evidence Confidence
pdf_verified (full arXiv PDF text read), read 2026-11-21.

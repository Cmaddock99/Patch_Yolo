# Paper Review: Li, Chen & Hu 2025 (Backbone matters) — adversarially pre-trained backbones, not detection heads, drive detector robustness; earlier detector defenses were overestimated

## Citation
- Title: On the Importance of Backbone to the Adversarial Robustness of Object Detectors
- Authors: Xiao Li, Hang Chen, Xiaolin Hu (Tsinghua University)
- Venue/year: IEEE Transactions on Information Forensics and Security (TIFS) 2025, doi 10.1109/tifs.2025.3542964 (arXiv v2 13 Feb 2025; v1 2023)
- arXiv: 2305.17438 (checked: title on the PDF matches)
- Code + checkpoints: https://github.com/thu-ml/oddefense (stated in the abstract)

## Problem
- Threat model: white-box, adaptive, whole-image L-infinity perturbation.
  - eps = 8/255 on VOC, eps = 4/255 on COCO.
  - PGD with 20 steps and step size eps/4 (stronger than the step = eps used in earlier papers).
- Three attack losses:
  - A_cls: classification loss only.
  - A_reg: regression loss only.
  - A_cwa: class-weighted cls+reg (CWAT).
- No patches. Same noise threat model as MTD/CWAT/AARD.
- Detectors:
  - SSD and Faster R-CNN-FPN-R50 (VOC re-evaluation).
  - Faster R-CNN, FCOS (anchor-free one-stage), and DN-DETR (NMS-free set prediction), each with ResNet-50 and ConvNeXt-T backbones (COCO).
  - PanopticFPN for segmentation.

## Method
- Step 1, re-evaluation (Sec III):
  - Re-attacked MTD (Zhang & Wang 2019), CWAT and AARD with the stronger PGD.
  - AARD claimed 41.5 AP50 under A_cls but got 0.7 (worse than the undefended model). Its adversarial discriminator only catches large steps, and small PGD steps get past it.
  - MTD and CWAT were no better than vanilla adversarial training on the detection loss ("VANAT").
- Step 2, recipe (Sec IV-A):
  - (1) Initialize the detector with a backbone adversarially pre-trained on ImageNet: Salman et al. R-50; Liu et al. ConvNeXt-T.
  - (2) Fine-tune the whole detector with adversarial training on the detection dataset, using FreeAT with replay m = 4 (Appendix C, Alg 1: reuse the input gradient of each backward pass to update the perturbation, replaying each minibatch m times).
  - (3) AdamW, lr 1e-4, with the backbone LR scaled by 0.1.
  - (4) No architectural changes. VANAT loss (attack the full detection loss).
- Step 3, analysis (Sec V-VI):
  - Swap heads (two-stage / one-stage / DETR) with the backbone held fixed.
  - Swap backbones (R-50 vs ConvNeXt-T) with the heads held fixed.
  - Transfer-attack matrix.
  - Move compute from the head to the backbone: ConvNeXt-T stage-3 depth 9 -> 12, and head channels 256 -> 192 or DETR encoder layers 6 -> 3.

## Experimental Setup
- VOC 07+12 (16,551 train images) / VOC07 test (4,952), AP50, eps = 8.
  - SSD 300x300, 240 epochs.
  - Faster R-CNN 1000x600, 24 epochs (2x schedule).
- COCO 2017 (118,287 train / 5,000 test), eps = 4. AP, AP50, AP75 and S/M/L reported.
- MMDetection on 8x RTX 3090, batch 16, AdamW lr 1e-4, wd 0.1, LR drop after epoch 20. Images up to 1333x800 (Appendix E-A).

## Results
| Setting (source) | Benign AP50 | A_cls AP50 | A_cwa AP50 |
|---|---|---|---|
| VOC SSD STD (Table I) | 76.2 | 1.3 | 1.4 |
| VOC SSD AARD, released checkpoint (Table I) | 75.4 | 0.7 | 1.0 |
| VOC SSD MTD (Table I) | 55.3 | 19.6 | 19.6 |
| VOC SSD CWAT -> CWAT w/ recipe (Table I) | 54.2 -> 57.4 | 21.0 -> 27.7 | 20.4 -> 26.1 |
| VOC FRCNN VANAT benign-backbone -> w/ recipe (Table I) | 58.5 -> 69.7 | 19.0 -> 32.2 | 21.8 -> 34.4 |
| COCO FRCNN-R50 STD / Beni-AT / Our-AT (Table III) | 62.2 / 41.2 / 49.3 | 0.1 / 18.6 / 25.5 | n/a / 22.1 / 29.3 (S4) |
| COCO FCOS-R50 STD / Beni-AT / Our-AT (Table III, S4) | 60.9 / 35.6 / 46.6 | 1.4 / 17.7 / 25.2 | 1.4 / 16.6 / 24.0 |
| COCO DN-DETR-R50 STD / Beni-AT / Our-AT (Table III, S4) | 61.9 / 44.8 / 49.1 | 0.2 / 18.4 / 27.7 | 0.5 / 17.5 / 27.4 |
| COCO Our-AT, R-50 -> ConvNeXt-T: FRCNN / FCOS / DN-DETR (Table V) | 49.3->55.4 / 46.6->53.8 / 49.1->52.0 | 25.5->32.4 / 25.2->31.7 / 27.7->32.0 | 29.3->35.9 / 24.0->30.4 / 27.4->30.9 |

- Main findings:
  - With the same robust R-50 backbone, the three very different heads (anchor-based two-stage, anchor-free one-stage, NMS-free DETR) land within about 2.5 AP50 under A_cls (25.2-27.7).
  - Swapping the backbone R-50 -> ConvNeXt-T adds about 4-7 AP50 for every head.
- Transfer (Fig 5): attacks transfer more easily between detectors that share a backbone than between detectors that share a head.
- Adversarial pre-training quality matters (Table S5): ConvNeXt-T from Liu et al. (48.8% ImageNet AA) beats Debenedetti et al. (44.4%) for every detector.
- Ablations:
  - Backbone LR 0.1x is best (Table S1: 1.0x gives 21.2 A_cls vs 32.2).
  - FreeAT m=4 matches 10-step PGD-AT (32.2 vs 32.4 A_cls) at about 1/5 the cost (Table S2).
- Robustifying the shallow half of R-50 gives 38.56% PGD accuracy vs 9.88% for the deep half (Table S6). Their explanation: errors grow with depth ("error amplification").
- Attacks mostly cause false negatives and background false positives (Fig 4). Small objects reach only about 5-7 AP under A_cls.

## Adaptive-Attack Evaluation
- Yes, for L-inf noise:
  - Full white-box gradients through backbone + head with tuned step size eps/4.
  - Three loss variants.
  - Released checkpoints of earlier defenses re-attacked (this is how the AARD break was shown).
- Not done: AutoAttack (too slow, per the authors), patch attacks, or gradient-free attacks.

## Cost
- Downstream: FreeAT m=4 over a 2x schedule (24 epochs) costs about the same as standard training. Full PGD-10 adversarial training would be about 20x (Sec IV-C, Appendix D-B). Hardware: 8x RTX 3090.
- Upstream adversarial ImageNet pre-training costs about 3-4x benign pre-training (Appendix B). The authors call it "almost free" because public robust checkpoints exist.
- Inference: none for the recipe. Their redesigned detectors are slightly faster: e.g. FRCNN 25.4 -> 25.6 FPS, FCOS 24.5 -> 25.3 FPS on a 3090 (Table VII).

## Relevance to the Project
- YOLO26 question. This is the most relevant evidence among the five papers:
  - Robustness here tracked the backbone, not the head design. Anchor-based vs anchor-free vs NMS-free/DETR made only a few AP50 points of difference once backbones matched.
  - Transfer is easier between shared backbones than between shared heads.
  - So if YOLO26n resists our v8n-style patch, the first suspect should be (a) backbone/feature differences (and transfer, if the patch was not optimized on YOLO26 directly), or (b) a measurement/attack artifact. The NMS-free one2one head on its own is less likely to be the cause.
- Caveats:
  - Their result is for adversarially TRAINED models under L-inf noise. It does not directly cover undefended models under patches.
  - Test it ourselves: optimize the patch directly on YOLO26 (white-box), and run a cross-model transfer matrix (v8n/11n/26n as source and target), following their Fig 5.
- Hardening:
  - No adversarially pre-trained CSPDarknet/YOLO backbones are mentioned in the paper. I know of no public robust YOLOv8 backbone (my knowledge, not from the paper), so the "almost free" part of the recipe does not carry over to ultralytics.
  - Transferable pieces for the PBCAT fine-tune: FreeAT-style perturbation reuse to cut cost, backbone LR x0.1, AdamW.
- Evaluation lesson for the adaptive attacker: tune step size (eps/4 beat eps), attack cls-only, reg-only and combined losses, and re-attack released checkpoints. Weak attacks caused the false robustness they found.

## Bad Triangle Plugin Fit
- Plugin kinds:
  - evaluation-method: transfer matrix + loss-variant attack suite.
  - model-hardening: FreeAT + backbone-LR recipe as a training option.
- Effort:
  - S-M for the eval suite (we have the PGD machinery; add A_cls/A_reg/combined loss modes and a transfer matrix runner).
  - M for FreeAT in an ultralytics trainer.
- CPU ok? The eval yes, on small subsets (YOLO n-models are cheap). Training no.
- Needs: the oddefense repo is MMDetection-based, so the recipe has to be reimplemented for ultralytics.
- Colab feasibility (my estimate): FreeAT m=4 fine-tuning of YOLOv8n on COCO-person (about 64k images), roughly 10-20 epochs, costs about the same as standard fine-tuning: about 3-6 h on an L4. Adversarial ImageNet pre-training of a YOLO backbone is NOT Colab-feasible (days on multi-GPU).

## Open Questions
- Do the backbone-over-head conclusions hold for patch attacks and for undefended models?
- Does a robust backbone help against localized patches, which act through local receptive fields rather than a global L-inf budget?
- Is there any robust ImageNet checkpoint compatible with YOLOv8/11/26 backbones? (Not addressed.)

## Evidence Confidence
pdf_verified (full arXiv v2 PDF incl. appendices read; Table I columns reconstructed from garbled text-layer layout and cross-checked against Sec IV-B text and Table S1/S2), read 2026-11-21.
- Note: the text says CWAT w/ recipe reaches "27.2% A_cls" on SSD, but Table I gives 27.7. The reported +6.7 gain matches 27.7.

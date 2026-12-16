# Paper Review: AFOG — learnable-attention-weighted L∞ perturbation that breaks 12 detection transformers (not a patch)

## Citation
- Yahn, Tekin, Ilhan, Hu, Huang, Xu, Loper, Liu (Georgia Tech / GTRI). "Adversarial Attention Perturbations for Large Object Detection Transformers." ICCV 2025, pp. 3184-3193; arXiv 2508.02987.
- Code: https://github.com/zacharyyahn/AFOG (per the ICCV open-access abstract; the arXiv version says only "Link").

## Problem
Existing detection attacks either target CNN detectors (TOG, DAG, UEA, RAP) or are weak against detection transformers (DETR, DINO, Swin…). Transformer-specific attacks such as AttentionFool target self-attention and don't apply to YOLO-style CNNs. The authors want one architecture-agnostic, fast attack that works on both.

## Method (Sec. 3)
- x_adv = Π_ε(x + A ⊙ P) (Eq. 1). P is a perturbation map (sign-gradient/PGD step). A is a per-pixel **learnable "attention" map** (initialised to 1, updated with a normalised gradient, lr 0.1, Supp. 2.2). A amplifies or damps P where the loss is most sensitive.
- Loss (Eqs. 3-5): L = L_bbox + L_cls, computed against the model's **own benign predictions** (no GT needed). It pushes boxes and classes away from the benign outputs.
- Variants (Sec. 3.4):
  - **AFOG-V (vanishing):** target set = ∅, i.e. push towards "no objects" (Eq. 8).
  - **AFOG-F (fabrication):** all low-confidence benign predictions are set to confidence 1.0 and optimised towards them (Eq. 9).
- The loss is computed on detector outputs (boxes/classes), so it is architecture-agnostic: it never touches internal attention. "Attention" here is the attacker's own pixel-weighting mask, not the model's attention.
- Budget: L∞ ε = 0.031 (≈8/255), 10 iterations (Table 2, Sec. 4.1).

## Experimental Setup
- COCO 2017 test-dev (5,000 images; mAP). VOC 2007 for the CNN comparison. One A100 (Sec. 4.1).
- 12 transformers, mostly Detrex/DINO-based (Table 1):
  - DETR-R50/R101, Deformable-DETR, DINO-R50, AlignDETR;
  - DINO + backbone: ViTDet, ConvNeXt, Swin-L, InternImage, FocalNet, EVA (1B params);
  - DETA (NMS-based). DETA = "NMS strikes back", **one-to-many assignment + NMS**.
- CNNs: YOLOv3, SSD300 (TensorFlow), Faster R-CNN (Table 4).
- Baselines: 11 published attacks. Their numbers are copied from the original papers or surveys, not re-run (Table 2 caption).

## Results
Table 1 (COCO mAP, benign → AFOG / AFOG-V / AFOG-F):

| Model | Benign | AFOG | AFOG-V | AFOG-F |
|---|---|---|---|---|
| DETR-R50 | 42.1 | 4.1 | 4.5 | 9.8 |
| Deform.-DETR | 44.5 | 4.8 | 1.5 | 7.1 |
| DINO-R50 | 49.2 | 5.3 | 1.5 | 6.3 |
| AlignDETR | 51.4 | 18.1 | 1.6 | 1.4 |
| Swin-L (DINO) | 56.8 | 7.3 | 2.4 | 8.6 |
| EVA (DINO) | 62.1 | 12.2 | 4.1 | 8.7 |
| DETA | 62.9 | 25.6 | 3.7 | 4.3 |

- **Vanishing (AFOG-V) beats generic AFOG on 11/12 models** (all except DETR-R50) (Sec. 4.2).
- Generic AFOG is weakest on AlignDETR (18.1) and DETA (25.6). Both are models with IoU-aware scoring or one-to-many assignment + NMS.
- vs prior attacks (Table 2): DETR-R50 adv. mAP 4.1 vs next best GARSDC 6.0 (3000+ iterations); Swin 7.3 vs GHFD 42.3, the "82.7% improvement". Baseline numbers are as reported by others.
- CNNs (Table 4, VOC): YOLOv3 83.43 → AFOG 2.28 (TOG 0.56, i.e. TOG is better); SSD 76.11 → 0.50 (TOG 0.86); FRCNN 67.37 → 2.38 (TOG 2.64).
- Learnable attention adds +15.1% on average, up to +30.6% (InternImage) over no attention (Fig. 5).
- Cost (Table 3): 1.5-2.7 s/image for DETR/DINO-R50 for 10 iterations on an A100; ~54 s for EVA. L0 ≈ 0.97, i.e. almost every pixel perturbed. SSIM ≈0.80-0.87.
- Failure analysis (Sec. 4.5, Fig. 7): the attack fails when it cannot break the encoder's self-attention links on the **central subject, often a person**. Successful attacks make DETR's encoder self-attention lose object structure (Fig. 6).

## Adaptive-Attack / Defense Evaluation
- No defenses were tested (no adversarial training, input transforms or detectors). No transfer / black-box results. Every result is per-image, white-box, on the victim.

## Cost
- White-box per-image, 10 PGD-style iterations. CPU is feasible for small models (YOLO-n/DETR-R50) at a few images. On GPU it is ~1-3 s/img for R50-class models.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- **This is a full-image, imperceptible L∞ attack, not a patch.** Its numbers don't say how hard patches are on end-to-end detectors.
- Still useful as a **diagnostic for YOLO26's patch resistance:**
  - (a) Run AFOG-V-style vanishing (target = ∅ on the model's own outputs) on v8n vs v26n at ε=8/255.
  - (b) If v26n collapses under full-image attacks but resists patches, its robustness is about *locality / receptive field*, not about the one2one head being intrinsically robust.
  - (c) If v26n also resists here, gradient masking or loss mismatch in Colin's patch objective becomes more likely.
- **Loss-design lessons for one-to-one heads:**
  1. Attack against the model's own predictions (pseudo-labels), not GT.
  2. A vanishing target (∅ set) works better than "perturb the matched predictions" on 11/12 DETR-family models.
  3. An IoU-aware / one-to-many + NMS model (DETA, AlignDETR) resisted the generic loss more but fell to the V/F variants. Worth trying both objectives on YOLO26: does its one2one head score like AlignDETR's IoU-aware BCE?
- The learnable pixel-weight mask A is a cheap add-on for patch optimisation (a learnable per-pixel step-size mask inside the patch). It is untested for patches.

## What This Means for Bad Triangle
- **Attack plugin (S-M, CPU ok for n-size models):**
  - "AFOG-V full-image L∞ (ε=8/255, 10 steps)" as a strong digital upper-bound attack for defense evaluation.
  - Show that defenses aimed at patches (LGS, masking, patch detectors) don't claim robustness they can't have against non-local perturbations.
  - Also use it to separate "YOLO26 resists patches" from "YOLO26 resists everything".
- The code is detectron2/Detrex-based. Ultralytics would need its own loss adapter (pull boxes/scores from the one2one head). Effort M.
- Not a test set.

## Open Questions
- Would AFOG transfer from v8n to v26n? Not studied.
- Does attention-weighting help a *bounded-area* patch?
- Why is DETA (one-to-many + NMS) the most resistant to generic AFOG, and does YOLO26's dual-head training (one2many + one2one) inherit some of that?
- Baseline comparisons are copied numbers with different budgets and iteration counts, so the "83% better" claim is loosely controlled.

## Evidence Confidence
pdf_verified (full arXiv v1 incl. supplementary read via pdftotext; code URL from the ICCV open-access page). Read 2026-11-21.

# Paper Review: LQA — on-object patch that hijacks local encoder attention and cross-attention, transferred across DETR variants on persons

## Citation
Wang, Li, Yang, Liu (Academy of Military Sciences, Beijing). "Localized Query Attack Toward Transformer-Based Visible Object Detectors." Sensors 26(6):1987, 2026. doi:10.3390/s26061987 (open access, CC BY; PMC13030284).
Code: none. Data "available on request". Real-world demo video linked (bilibili BV1vUhVeiE18).

## Problem
Attention-based patch attacks (Patch-Fool, Attention-Fool) try to make *all* tokens attend to the patch. The authors argue this conflicts with the very different object vs background features, ignores decoder cross-attention, and transfers poorly across DETR variants with different encoders. Goal: a person-hiding patch, trained on DETR, that transfers to other transformer detectors.

## Method (loss, targets, budget)
- Surrogate: original DETR (white-box). Patch is unrestricted in pixel value; trained 300×300, **pasted centered on each person at 0.13 × box height** at test (Sec. 3.3); random placement inside the box during training (Eq. 6).
- **Encoder loss (Eq. 5):** maximize self-attention scores a(x_adv, x_obj) between patch tokens and tokens *inside the same detection box* only ("localized"), not all tokens.
- **Decoder loss (Eqs. 7-10):** build a "joint attention matrix" (JAM) decomposing each cross-attention output into contributions from encoder tokens plus the residual (object-query) path, L1-normalized; minimize log of the residual column, so the encoder side (where the patch lives) dominates. Motivation: Fig. 4a shows output-residual cosine similarity grows with decoder depth, i.e., deep layers mostly echo the query.
- **Classification loss (Eq. 11):** push target-class score toward background, L_cls = s_adv − 1 (score defined pre-softmax, Sec. 3.1). Plus total-variation loss (Eq. 12).
- **Adaptive loss weighting (Eqs. 13-15):** Dynamic-Weight-Averaging style; weight ∝ softmax of each loss's ratio between consecutive iterations, α = 10.
- Note: the paper swaps the names L_En/L_De between Sec. 3.2 intro and the subsections; I follow the subsection equations.
- Training: Adam lr 0.03 with decay 0.97, batch 32, 500 epochs, 416×416, RTX 3090. Train on INRIA Person train.

## Experimental Setup
- Black-box victims (Table 1): Anchor-DETR, DAB-DETR, Conditional-DETR, Deformable-DETR (all R50), DINO (Swin). Clean person mAP@0.5 75-85 (INRIA), 51-66 (COCO Person).
- Test sets: INRIA Person test (288) and COCO Person (1,695 val images with a person).
- Metric: drop in person AP@0.5. Baselines re-implemented on DETR surrogate: AdvPatch, T-SEA, Patch-Fool, GNS, PNA.
- **No white-box DETR result is reported**, and no CNN/YOLO victims.

## Results
| Person AP@0.5 drop, black-box avg (source) | AdvPatch | T-SEA | Patch-Fool | GNS | LQA |
|---|---|---|---|---|---|
| INRIA (Table 3) | 30.11 | 37.27 | 35.76 | 39.29 | 57.67 |
| COCO Person (Table 4) | 23.48 | 26.75 | 27.02 | 28.85 | 33.82* |

- *Table 4 LQA per-model values (47.95, 43.35, 36.08, 37.93, 30.81) average to 39.2, not the printed 33.82 — internal inconsistency.
- DINO is hardest target: LQA 38.45 (INRIA) vs AdvPatch 16.68.
- Ablation (Table 5, INRIA avg): AdvPatch 30.11 → +JAM decoder loss 34.41 → +localized encoder loss 51.98 → both 57.67. **The localized self-attention term does most of the work.**
- Weighting (Table 6): single cls loss 30.11, equal weights 38.41, adaptive 57.67 — loss balancing matters a lot.
- Localization check (Sec. 3.4): Average Response Ratio (foreground/background attention gain) 4.8 for LQA vs 1.3 Patch-Fool.
- Physical: patch on a tablet screen, phone video, Anchor-DETR and Deformable-DETR, conf 0.7 (Fig. 7) — qualitative only.

## Defense Evaluation
None.

## Cost
Universal patch training, 500 epochs on INRIA (614 images) on one RTX 3090; needs hooks into attention weights. Inference: none (static patch).

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Closest setup to ours: **universal person-hiding patch on INRIA, AP@0.5 eval**, transfer focus. Victims are DETR-family only.
- Robustness differences: DINO (strongest, query-selection + denoising) is consistently the hardest to transfer to (Tables 3-4), loosely echoing our YOLO26 difficulty, but no CNN vs DETR comparison is made.
- Two transferable ideas:
  1. **Localized interaction loss.** Make the patch's features dominate the person's own tokens/cells, not the whole image. For YOLO26 (no encoder), the analogue is a feature-level loss restricted to grid cells inside the person box on the P3-P5 maps feeding the head (or the C2PSA attention in the backbone, if present).
  2. **Adaptive loss weighting.** Equal-weight multi-term losses lost ~19 AP points vs adaptive weighting. If we combine one2one + one2many + feature/TV terms on YOLO26, imbalanced gradients could explain poor results.
- Their "residual dominance" finding (deep decoder outputs mostly echo the query) is a reason end-to-end detectors can be harder to move from the input; the YOLO26 one2one head has no queries, so this is only a loose analogy.
- Patch is small (0.13 × box height) yet hits 57.67 AP drop — but black-box numbers only; our white-box 16.3% on YOLO26 is worse than their black-box transfer to DINO.

## Ideas to Try on YOLO26
1. **In-box feature-dominance loss (CPU check):** hook P3/P4/P5 outputs; for cells inside each person box, maximize cosine similarity between each cell's feature and the patch-region feature (analogue of Eq. 5). Run 200-step single-image patch optimization on 5 images; compare person-score drop vs our current loss.
2. **C2PSA attention hijack:** if yolo26n contains C2PSA, add −Σ attention(patch tokens ↔ in-box tokens) on its attention map; check that ARR (fg/bg gain, Eq. 16) rises.
3. **DWA loss weighting (Colab):** implement Eqs. 13-14 (α=10) over {L_one2one, L_one2many, L_feature}; compare against equal and hand-tuned weights in universal-patch training on INRIA.
4. **Match their eval:** report person AP@0.5 drop on INRIA test and COCO Person (1,695 imgs) with patch at 0.13×h centered, so our YOLO26 numbers are comparable to Tables 3-4. Also report patch-scale sweep (0.13, 0.2, 0.3).
5. **Random on-box placement during training (Eq. 6)** if we currently fix patch position.

## Open Questions
- No white-box surrogate number; no YOLO/CNN victims; "precision reduction" units unclear (absolute AP points presumed).
- Table 4 average mismatch; loss-name swap; a "differentiable proxy Â" is mentioned in Sec. 3.4 but never defined.
- Physical test is qualitative, screen-displayed, two models.
- No code; reproducing JAM requires reimplementing DETR internals.

## Evidence Confidence
pdf_verified (full text via Europe PMC XML of the published article, PMC13030284; Tables 1-6, Eqs. 1-16, Secs. 3.1-3.7). MDPI PDF blocked by WAF; PMC text is the same published version. Read 2026-11-21.

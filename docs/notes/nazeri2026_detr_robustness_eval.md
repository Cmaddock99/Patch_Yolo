# Paper Review: Evaluating DETR Robustness — classic FGSM/PGD/C&W break DETR; transfer to Faster R-CNN is weak

## Citation
Nazeri, Zhao, Pisu (Clemson University). "Evaluating the Adversarial Robustness of Detection Transformers." Applied Intelligence 56(6):223, 2026; preprint arXiv:2412.18718 (only v1, 25 Dec 2024, exists on arXiv).
Code: "will be made available upon publication" (Sec. I); no URL in the preprint.
Note: I read arXiv v1. The published journal version may contain changes I have not seen.

## Problem
No systematic white-box + black-box robustness study of DETR existed. The authors ask whether DETR's global self-attention gives any extra adversarial protection compared with CNN detectors, how attacks transfer among DETR variants and to a CNN detector, and propose a DETR-specific attack using intermediate decoder losses.

## Method (loss, targets, budget)
- Victims output softmax class probabilities and sigmoid boxes from FFN heads on decoder hidden states (Eqs. 1-2).
- Classic attacks adapted using **ground-truth classes only** (no box term), untargeted, by ascending cross-entropy (Sec. IV-A, Eqs. 4-6):
  - FGSM ε ∈ {0.03, 0.05, 0.1}.
  - PGD, step α ∈ {0.03, 0.1}, 10 iterations, L-inf bound ±10/255 (Table I footnote; the α/bound combination is odd as reported).
  - C&W, c ∈ {1, 3, 5}, 200 iterations, κ = 0.
- Proposed attack (Algorithm 1, Eqs. 8-13): (1) one-step FGSM-like init using CE summed over the final output **and every intermediate decoder layer's** auxiliary head; (2) 200-step C&W with total loss = λ1·L2 distance + λ2·C&W class margin + λ3·(−L1 box loss) + λ4·(−GIoU loss), each box term summed over final and all intermediate decoder layers. Weights by grid search. ε=0.3 init, c=0.8.
- Transfer metric TR (Eq. 7): AP drop on victim / AP drop on source.

## Experimental Setup
- COCO val2017 (5,000 images) and a KITTI split (1,871 val images; models retrained 25 epochs, 3:1 split).
- Victims: DETR-R50, DETR-R50-DC5, DETR-R101, DETR-R101-DC5. Only original DETR (no Deformable DETR/DINO in white-box).
- Cross-network: one Faster R-CNN-R50-FPN as transfer target only. **No white-box attack on a CNN detector** is run, so there is no direct same-attack robustness comparison.

## Results
| COCO AP (Table I) | DETR-R50 | R50-DC5 | R101 | R101-DC5 |
|---|---|---|---|---|
| Clean | 0.420 | 0.433 | 0.435 | 0.449 |
| FGSM ε=0.05 | 0.293 | 0.309 | 0.300 | 0.322 |
| PGD α=0.1 (10 it) | 0.070 | 0.073 | 0.060 | 0.063 |
| C&W c=5 | 0.087 | 0.081 | 0.088 | 0.087 |
| Ours c=0.8 | 0.084 | 0.047 | 0.063 | 0.034 |

- KITTI (Table I): PGD α=0.1 drops DETR-R50 0.378 → 0.034; proposed attack 0.075 (comparable to C&W, weaker than PGD).
- Transfer (Table II, COCO): intra-DETR TR mostly 79-109%; to Faster R-CNN 51-71% (PGD lowest, ~51-55%). KITTI to Faster R-CNN 72-106%.
- Proposed attack transfer (Table III): R50→R50-DC5 99.5%, R101 95.8%, R101-DC5 87.1%, Faster R-CNN 43.5%.
- Qualitative (Fig. 3): last-encoder-layer attention maps shrink under PGD/C&W, most under the proposed attack.
- Authors' conclusion: attention gives no extra protection; DETRs are vulnerable "similar to CNN-based detectors" — but this claim leans on prior literature, not an in-paper CNN white-box run.

## Defense Evaluation
None tested. Authors suggest (untested) that the weak DETR→Faster R-CNN transfer implies an ensemble of architecturally diverse detectors as a defense.

## Cost
Per-image white-box; PGD 10 steps, C&W and proposed 200 steps. No training except KITTI fine-tuning of victims.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- **Robustness question:** this paper finds the end-to-end DETR is *not* intrinsically robust to white-box attacks (PGD AP 0.42 → 0.07 in 10 steps). It does find **architecture-specific perturbations transfer poorly across families** (DETR → Faster R-CNN). That mirrors our v8n → v26n transfer of 14%: low transfer is expected and is not evidence that YOLO26 is robust. The real test of YOLO26 is a strong white-box attack, which we have (16.3% / 11.6%), so the question becomes loss design.
- **Deep-supervision lesson:** their DETR-specific gain came from summing losses over every auxiliary decoder output, not just the final one. YOLO26's analogue is attacking **both** heads (one2many + one2one) jointly — the one2many head is what the backbone/neck were trained to serve, so its gradients may be better-conditioned, while the one2one head is what is actually evaluated.
- **Box/IoU terms:** they add negative L1 and GIoU losses to push boxes off targets. For an NMS-free detector, a person can "disappear" from mAP at IoU≥0.5 if the single surviving box drifts — but our metric is person suppression (score below threshold), so box terms only help if we measure recall at IoU, not raw confidence.
- Caveat: digital ε-ball attacks, not patches; original DETR only.

## Ideas to Try on YOLO26
1. **Joint-head loss (CPU check):** loss = w1·L_one2one + w2·L_one2many on person scores, sweep w ∈ {(1,0), (0,1), (1,1), (1,0.5)}; 10-step PGD ε=8/255 on 20 person images; record one2one-evaluated suppression. Then train the best weighting as a universal patch on Colab.
2. **Report the eval that matters:** measure person recall at IoU 0.5 (end-to-end output, conf 0.25) in addition to "max person score < thr". Add a −GIoU term vs GT person boxes and check if recall drops more than suppression does (box-drift success).
3. **Upper bound first:** run unconstrained full-image PGD on YOLO26n with our loss. If even full-image PGD at ε=8/255 can't push person AP near 0 (DETR went 0.42→0.07), the loss is wrong; if it can, the patch constraint/universality is the bottleneck, not the architecture.
4. **Transfer matrix:** compute TR (their Eq. 7) for v8n↔v11n↔v26n patches to put the 14% number in the same frame as their 51-71% DETR→Faster R-CNN.
5. **Ensemble patch:** train one patch on v8n+v11n+v26n jointly; their weak cross-family transfer suggests ensemble training is needed for cross-family success.

## Open Questions
- No white-box CNN baseline under identical settings, so "as vulnerable as CNNs" is asserted, not measured here.
- PGD α (0.03/0.1) vs 10/255 bound is unclear in the text.
- No per-class (person) results; no patch or physical attacks; no Deformable DETR/DINO white-box.
- Journal version not read; numbers could differ.

## Evidence Confidence
pdf_verified (arXiv v1 full text, Tables I-III, Algorithm 1, Secs. IV-V). Published Applied Intelligence version not seen. Read 2026-11-21.

# Paper Review: Seasoning Model Soups (Croce et al. 2023) — weight-space interpolation of nominal and Lp-robust classifiers gives a smooth, trainless dial between clean accuracy and several kinds of robustness

## Citation
- Title: Seasoning Model Soups for Robustness to Adversarial and Natural Distribution Shifts
- Authors: Francesco Croce (Univ. of Tübingen; work done at DeepMind), Sylvestre-Alvise Rebuffi, Evan Shelhamer, Sven Gowal (DeepMind)
- Venue/year: The text I read (arXiv v1, 20 Feb 2023) states no venue; the project brief says CVPR 2023, which I could not confirm from the paper itself.
- arXiv: 2302.10164
- Code: none stated in the text I read.

## Problem
Adversarial training (AT) buys robustness to one Lp threat model and leaves a model weak to other threats, to natural shifts and to clean accuracy. Multi-threat training needs every attack at train time, and tuning the trade-off needs a new training run per setting. The paper asks whether linear combinations of weights of one pre-trained robust model and its quickly fine-tuned variants can give a dial for this.

## Method
- Pre-train one Linf-robust model. Fine-tune it briefly (CIFAR-10: 10 epochs; ImageNet: 1/3, 1 or 3 epochs) with AT to other threats (L2, L1) or nominally, so all models share an initialization.
- Soup = sum_i w_i * theta_i (Eq. 3). Weights are affine (sum 1); convex soups and extrapolation (negative weights) are both studied.
- Weights are chosen by grid search: CIFAR-10 three-model soups use w_i in {0,0.2,...,1}; the ImageNet-variant soups use w in [-0.4, 1.4] in steps of 0.2 (460 soups over four models: Linf-robust, L2, L1, nominal).
- One global weight per ingredient model; no per-layer weights. The text I read does not mention BatchNorm or how normalisation statistics are combined.

## Experimental Setup
- Classifiers only (no detectors). CIFAR-10 WideResNet-28-10 (full test set); ImageNet ResNet-50 and ViT-B16 (5,000 val images for attacks).
- Threat models: CIFAR-10 Linf 8/255, L2 128/255, L1 12; ImageNet Linf 4/255, L2 4, L1 255.
- Comparisons: MAX and SAT multi-norm adversarial training; for ImageNet variants, nominal, AT, fine-tuned MAE-B16, AdvProp, Pyramid-AT, and output-space ensembles.
- Distribution shifts: ImageNet-Real, V2, C, A, R, Sketch, Conflict Stimuli.

## Results
| Finding | Number / observation | Source |
|---|---|---|
| Soups of two Lp-robust models trade off the two robust accuracies smoothly; for similar norms some intermediate soups beat both endpoints | qualitative (curves only) | Fig. 1, Sec. 4.1 |
| ImageNet ViT-B16: nominal<->Linf-robust soup moves smoothly between clean and robust accuracy | curve only; numeric values not in text | Fig. 2 (4th plot), Sec. 4.1 |
| CIFAR-10 union robustness (all three norms at once): best soup vs MAX | 42.0% vs 47.2% | Sec. 4.2 |
| Best Linf soup of Linf and L2 models is not the original Linf model | best w = 0.9 on CIFAR-10; w > 1 (extrapolation) on ImageNet | Fig. 5, Sec. 4.3 |
| ImageNet clean: nominal / AT / single soup / dataset-specific soup | 82.64% / 76.88% / 82.49% / 82.29% | Table 1 |
| ImageNet-A: nominal / AT / single soup / dataset-specific | 28.03% / 12.35% / 34.31% / 38.27% | Table 1 |
| ImageNet-R: nominal / AT / single soup / dataset-specific | 47.94% / 55.76% / 53.84% / 56.39% | Table 1 |
| Mean over the 8 datasets: single soup | 59.46%; dataset-specific soups (64.24%) (given in brackets in the table) | Table 1 |
| Soup selection needs few labelled images | >100 images gives high held-out accuracy with small variance (50 random trials per k) | Fig. 8, Sec. 5.1 |

Table 1 text extraction is column-scrambled for some rows, so I quote only entries I could place with confidence.

## Adaptive-Attack Evaluation
- Attacks: AutoPGD, 40 steps, DLR loss for Linf/L2 and cross-entropy for L1, run on the soup itself (white-box on the final weights). For the three-model CIFAR-10 soups (Fig. 3 and 10) they raised this to 100 steps and 5 random restarts with targeted DLR on 1,000 test points (App. A.2).
- Not run: full AutoAttack (APGD-CE + APGD-T + FAB + Square), any gradient-free/black-box attack, or any attack designed around the interpolation (for example attacks on the ingredient models transferred to the soup). The paper does not discuss gradient masking.
- Strength of evidence: moderate for the claim that these soups are robust to Lp attacks on CIFAR-10. The attack is white-box on the exact soup, which is the right target. It is a single strong attack family, not an ensemble with a gradient-free check. Soups here are ordinary differentiable networks, so there is no obvious route by which interpolation hides gradients, but the paper does not test this. That last point is my reading, not a result.
- The robust ingredients were produced by AT against the same Lp threat that is later evaluated, so the soup's robustness is partly inherited from training against that threat. This differs from our setting, where the attack is a patch, not an Lp ball.

## Cost
No extra inference cost (one set of weights). Ingredient fine-tuning is short (1/3 to 3 ImageNet epochs; 10 CIFAR epochs). Grid search costs one evaluation per grid point (21 soups for 3 models at step 0.2; 460 for the 4-model ImageNet-variant grid on 1,000 images per dataset).

## Relevance to the Project
Our numbers for reference: blend a=0.4 of YOLO26n and fortify_v3_lo gives clean AP50 +2.4 (INRIA) / -0.5 (COCO, 95% CI -1.0 to +0.2) and a 20.2-point cut of r3_20k damage; a=1 gives +4.3 / -3.7 and a 30.8-point cut. Everything below is tied to those numbers.
- Real robustness under adaptive white-box attack? Partly answered. They attack the soup itself with AutoPGD (100 steps, 5 restarts for the key CIFAR-10 plots), and the interpolated models keep intermediate robustness. That is direct evidence that interpolation does not obviously hide gradients for Lp attacks on classifiers. It is not evidence about universal patches on a detector. Nothing in the paper predicts that a patch trained against our a=0.4 blend would fail or succeed.
- Curve shape: their trade-off curves are smooth and monotone in w, with intermediate soups sometimes above the endpoints for similar threats (Fig. 1, Fig. 5). Our concave robustness-vs-a (+11.6, +20.2, +25.3, +28.6, +30.8) and near-linear clean cost are the same qualitative picture: a mid-way soup keeps most of the robustness. I could not extract numeric curves from their figures.
- Picking a: they pick weights on a small held-out labelled set from each target distribution (1,000 images) and report on the full test set; they show ~100 images suffice. This supports choosing a=0.4 on our practice sets and reporting on separate held-out sets. We should report all five blends we tried and say a was picked among five on practice data, rather than quoting the pick alone.
- BatchNorm: not discussed. Their WRN-28-10 and ResNet-50 contain BN and were interpolated through Eq. 3 with nothing said about running statistics. So the paper neither supports nor contradicts our finding that re-measuring BN statistics made clean COCO worse (a=0.4: -1.2 instead of -0.5).
- Re-attack design: they attacked the exact soup with a strong white-box attack and added restarts for the headline results. By analogy our re-attack should target the exact a=0.4 blend (including blended BN buffers), use several random starts, and use the blend, not the ingredients, as the attacked model. The gradient-free check is our addition (from Tramer 2020 / Athalye 2018), not something this paper does.

## Bad Triangle Plugin Fit
A small `blend` plugin: load two checkpoints with the same state_dict keys, compute (1-a)*A + a*B for every float tensor, write a new checkpoint, and sweep a on a grid. Add a report that lists every a tried and marks the pick with the data split it was chosen on. Extrapolation (a<0 or a>1) is a cheap extra grid point but outside our plan.

## Open Questions
- Does a patch trained against the a=0.4 blend recover the damage that non-adaptive r3_20k loses (20.2 points)? Their evidence cannot answer this; it needs our Colab re-attack.
- Their ingredients were AT'd against the same family of threat as the evaluation attack; ours were hardened against a pool of 64 patches. Would a patch of a different shape or size escape both?
- BN handling: they are silent, so whether blending running stats is the right choice for a YOLO with BN everywhere is untested here.
- Extrapolation beyond a=1 helped them in a few cases (w>1 on ImageNet); not tested by us.

## Evidence Confidence
pdf_verified. I read the full text of the arXiv v1 PDF (main text and Appendix A, B) via pdftotext. I did not read the figure values (curves) beyond what the text states, did not read the later appendix tables (Tables 2-3, Fig. 10-11) in detail, and did not check the CVPR venue or code.

# Paper Review: Model Soups (Wortsman et al. 2022) — averaging many fine-tuned models from one start, chosen greedily on held-out data, beats the best single model at no inference cost

## Citation
- Title: Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time
- Authors: Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, Ludwig Schmidt
- Venue: Proceedings of the 39th ICML, Baltimore, PMLR 162, 2022 (printed on the paper's first page)
- arXiv 2203.05482 (v3, 1 Jul 2022)
- Code: https://github.com/mlfoundations/model-soups

## Problem
After a hyperparameter sweep of fine-tuned models, the usual recipe keeps the model with the best held-out accuracy and discards the rest. The paper asks whether averaging the weights of the sweep models gives a better model, with no extra inference cost (unlike a logit ensemble).

## Method
- Soup = (1/|S|) * sum of fine-tuned parameter vectors theta_i, all fine-tuned from the same pre-trained initialization theta_0 with different hyperparameters (optimizer, augmentation, iterations, seed).
- Uniform soup: average all models.
- Greedy soup (the central method, Recipe 1): sort ingredients by decreasing held-out validation accuracy; add a model to the soup only if the soup's held-out accuracy does not drop (>= current). Result can be no worse than the best single model on the held-out set. The held-out set is disjoint from train and test (about 2% of ImageNet train).
- Learned soup (Appendix I): gradient-based minibatch optimization of per-model (and per-layer variant) mixing coefficients. Needs all models in memory at once.
- Intuition (Sec 3.2): fine-tuned models from one init lie in one low-error basin; the best point is often between the endpoints (Fig 2). The accuracy gain of a pair average correlates with the angle between (theta_1 - theta_0) and (theta_2 - theta_0) (Fig 3); varying learning rate, augmentation, or seed gives larger angles.
- Analysis (Sec 4, Eq. 1): for two models, loss(soup) - loss(logit ensemble) is approximately (alpha(1-alpha)/2) * [d^2 L_soup / d alpha^2 term + a term proportional to the variance of the logit difference under the soup's softmax]. The soup tracks the ensemble when the loss is flat (convex) along the line between the models, and when the soup's predictions are confident or the endpoints are similar. Stated regime: logits not too far from linear.

## Experimental Setup
- Models: CLIP ViT-B/32 (72 random-search fine-tunes), ALIGN EfficientNet-L2 (12 grid fine-tunes), ViT-G/14 pretrained on JFT-3B (58 fine-tunes), BASIC (Appendix C), BERT-base and T5-base on four GLUE tasks (32 fine-tunes each).
- Data: ImageNet fine-tuning; evaluation also on ImageNet-V2, -R, -Sketch, ObjectNet, -A (reported as "avg shifts"); WILDS FMoW/iWildCam and CIFAR-10 in Appendix G.
- Baselines: best individual model, logit ensemble, greedy ensemble; Appendix L compares distillation, EMA, SWA, SAM.
- All parameters are fine-tuned end to end.

## Results
| Setting | Number | Source |
|---|---|---|
| CLIP ViT-B/32, best individual, ImageNet / shifts | 80.38 / 47.83 | Table 3 |
| CLIP uniform soup | 79.97 / 51.45 | Table 3 |
| CLIP greedy soup | 81.03 / 50.75 | Table 3 |
| CLIP greedy soup, random order (3 orders, mean (sd)) | 80.79 (0.05) / 51.30 (0.16) | Table 3 |
| CLIP learned soup / learned soup by layer | 80.89 / 81.37 (ImageNet); 51.07 / 50.87 (shifts) | Table 3 |
| CLIP logit ensemble / greedy ensemble | 81.19 / 81.90 (ImageNet); 50.77 / 49.44 (shifts) | Table 3 |
| Greedy soup picks 5 models for CLIP and for ALIGN; gains over best single model +0.7 and +0.5 points | text | Sec 3.3.1 |
| ViT-G/14: best on held-out 90.72, greedy soup 90.94, greedy ensemble 90.93 ImageNet top-1; avg shifts 84.38 vs 85.02 (greedy soup picks 14 of 58) | Table 4 |
| ViT-G/14 re-evaluated starting point | 90.47 | Table 4 |
| GLUE (best single -> greedy soup): RTE T5 78.3 -> 79.1, MRPC T5 91.8 -> 92.4; BERT MRPC 88.3 -> 88.3, CoLA 59.1 -> 59.1 | Table 5 |
- Uniform soup beat the best single model only when all ingredients were good (ALIGN, Fig 1); with high learning rates there can be an error barrier between fine-tuned models (Appendix J.1, Fig J.1); those models are rejected by the greedy soup.
- Ensembles beat soups on ImageNet slightly; soups beat ensembles on distribution shifts (Fig 4, Sec 3.3).
- Soups do not improve calibration the way ensembles do (Sec 5, Fig B.2).
- Gains are smaller for an ImageNet-22k-pretrained ViT-B (Sec 5, Appendix G); I did not read the number.
- Approximation (Eq. 1) correlates strongly with true loss and error difference, except at learning rate 1e-4 (Fig K.1, footnote 3).

## Adaptive-Attack Evaluation
None. The paper has no adversarial threat model. Its "robustness" is natural distribution shift.

## Cost
- Training: the same as the sweep (all k models must be trained); souping itself needs no training.
- Greedy soup: up to k held-out evaluations, one per candidate.
- Inference: identical to a single model (O(1)); an ensemble is O(k).
- Learned soup: all k models in memory.

## Relevance to the Project
- Our situation differs: we have two endpoints (YOLO26n and fortify_v3_lo), not a sweep of fine-tunes, and one of them is the initialization itself. A blend (1-a)*theta_0 + a*theta_h is a one-direction interpolation toward a fine-tune, which is the WiSE-FT setup that the soups paper discusses in Appendix D (interpolating between theta_1 and theta_0), not a soup of several fine-tunes. I read only the Fig D.1 caption and part of the appendix D text; the soups paper reports that soups lie beyond the WiSE-FT curves, i.e. several ingredients can beat that single line.
- The paper's conditions for interpolation to help are met: same start, small movement (our 1.35% relative L2) means the same basin, which the paper treats as the precondition. The angle result (Fig 3) says gains come from diverse ingredients. We have only one hardened direction, so we are on the low-angle side where the paper expects small gains over the endpoints. Our data agree: INRIA clean AP50 at a=0.4 is +2.4 (above YOLO26n) and COCO is -0.5, so no point beats both endpoints on COCO.
- Eq. 1 says the soup-versus-ensemble gap depends on flatness along the line and on prediction confidence. Our measured picture, robustness concave and clean cost roughly linear in a, fits a loss that is flatter near a=0 for the adversarial objective than for clean. The paper does not test that claim for adversarial loss; this is our inference.
- Choosing a: the paper's method is selection on held-out data, not a formula. We did that already on practice sets (a=0.4). The softer lesson is to hold out a set that was not used to pick a. The paper keeps validation (2% of train) separate from test.
- Ingredient diversity: if we want a real soup, train several hardened models with different learning rates, seeds, or patch pools from YOLO26n and run greedy selection with a held-out score that mixes clean AP50 and patch AP50. Greedy requires a scalar. Our needed score is a two-term trade-off; the paper only used accuracy, so the scalarization is ours to define.
- BatchNorm: the soups text I read never discusses BN statistics. ALIGN is EfficientNet-L2 (a convnet), but the paper says nothing about re-estimating BN stats for it, and I found no mention. Weights including whatever buffers exist were averaged. So the paper gives no evidence for or against our finding that re-measuring BN made blends worse. It only shows that plain averaging with no re-estimation works for same-start fine-tunes.
- Per-layer a: the learned-soup-by-layer variant got 81.37 vs 80.89 ImageNet but 50.87 vs 51.07 shifts (Table 3), a mixed result and not a large win for per-layer weights. It needs gradients over all models.
- Re-attack design: the paper has nothing on attacks. The blend must be attacked directly; its robustness numbers from non-adaptive patches should not be trusted as worst-case.

## Bad Triangle Plugin Fit
- A "blend sweep + greedy selection" helper: given YOLO26n and one or more hardened checkpoints, build blends, score each on a held-out set for clean AP50 and for a fixed patch, and keep ingredients by the greedy rule using a stated scalar (e.g. robust AP50 gain minus a clean-AP50 penalty).
- A held-out split separate from the practice sets used to pick a.
- CPU-capable for evaluation; training extra ingredients needs Colab.

## Open Questions
- With only two endpoints and one direction, is there any gain from a "soup" at all, or only a Pareto choice of a? Would several hardened checkpoints (different lr, seed, pool) give an angle large enough to beat both endpoints on COCO clean?
- Does the Eq. 1 flatness argument hold for the adversarial-patch loss, i.e. is the concave robustness curve explained by the loss being flat along the line? Not tested in the paper.
- What does greedy selection do when the objective is two-dimensional (clean and robust)? The paper does not say.
- What is the effect of BN running statistics in a soup? The paper is silent; our own result (re-measure made blends slightly worse) stands on its own evidence.
- Adaptive attackers: a fixed-weight soup is a normal network, so a patch can be trained against it directly; the paper gives no estimate of how much robustness remains.

## Evidence Confidence
pdf_verified. Read the main text (Sections 1 to 7), Tables 1 to 5, and the grep-located appendix passages on WiSE-FT, ALIGN fine-tuning, and BN. Did NOT read in full: Appendices C, E to L details, K derivation, J hyperparameter lists. No numbers from the appendices beyond those cited here.

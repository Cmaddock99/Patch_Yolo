# Paper Review: Adversarial Learned Soups (Huang 2023) — grid-searched and learned weight averages of adversarially fine-tuned checkpoints trade clean for robust accuracy, but the robust loss landscape between them is not convex

## Citation
- Title: Adversarial Learned Soups: neural network averaging for joint clean and robust performance
- Author: Brian Huang (MIT; single author)
- Venue/year: 2023. The PDF text I read states no conference or journal. A DSpace@MIT record of the same title exists (the file name there says an EECS 2023 thesis), which I did not open. Treat it as an unreviewed manuscript/thesis.
- arXiv ID: none found by web search (not exhaustively verified). Source PDF: https://briteroses.github.io/assets/pdf/Adversarial_Learned_Soups.pdf
- Code: none stated in the text.

## Problem
Adversarially trained models lose clean accuracy. Can averaging several adversarially fine-tuned checkpoints (a model soup) give a better joint clean/robust point than any single checkpoint, and can the averaging weights be learned instead of grid-searched?

## Method
- Ingredients: fine-tune one AT-pretrained network with different threat models/epsilons (Linf 2, 4, 8, 16/255; L2 0.5; L1 12; clean fine-tuning; or intermediate checkpoints of one AT run).
- Grid soups: for two or three ingredients, all weights alpha_i in {0, 0.2, ..., 1} summing to 1 (6 soups for 2, 21 for 3).
- Learned soup: a wrapper holding all ingredients frozen, with a softmax per layer giving per-layer interpolation weights; only those weights are trained (hundreds to thousands of parameters), with adversarial training (AutoPGD Linf, eps in {0, 2, 4, 8, 16}/255, or TRADES). Changes from Wortsman et al.'s version: Xavier init, SGD with cosine schedule and lr 10, and "detach dropout" (probability 0.8) to avoid vanishing gradients through stacked softmaxes.
- BatchNorm: the text does not mention it (zero occurrences of the word). Ingredient networks are ResNet-9/50 and WideResNets, which contain BN.

## Experimental Setup
CIFAR-10 only. ResNet-9, ResNet-50 (AT pretrained 150 epochs, AutoPGD Linf 8/255), RobustBench WideResNet-28-10 checkpoints (Gowal et al. and Wang et al., the latter trained with diffusion-generated synthetic data). Fine-tuning 10 epochs per ingredient, lr 0.001 cosine. Soup types: threat-model soups, eps soups, continuous (epoch-checkpoint) soups. Learned soups trained 30 epochs (50 for continuous soups).

## Results
| Finding | Observation | Source |
|---|---|---|
| ResNet grid soups | smooth trade-off between clean and robust accuracy; best accuracy usually at an endpoint, so averaging does not beat the best ingredient | Fig. 2, Sec. 4.1 |
| WideResNet grid soups | clean and/or robust accuracy often improves over ingredients, best usually near the grid midpoint; "accuracy landscape" strongly non-convex | Fig. 3, Sec. 4.1 |
| Robust loss landscape between checkpoints | many local optima/saddles inside the soup region even for ResNet-9; coarse 0.2 grids can hide this | Fig. 7, Sec. 4.3 |
| Learned soups vs grid | learned eps soups reach better joint clean-robust accuracy than the line between the two best grid points; in some cases beat the best grid robust accuracy; underperform grid for the Gowal et al. threat-model soup | Fig. 5, Sec. 4.2 |
| Single global alpha trained instead of per-layer | converged to weaker clean and robust accuracy than the best grid point (overfitting) | Sec. 4.4 |
| TRADES instead of AT | similar behaviour, much weaker control of the trade-off | Fig. 6 |

The text I read has no results table; results are in figures whose numeric values I did not extract. I give no accuracy numbers.

## Adaptive-Attack Evaluation
- Robust accuracy is measured with an Linf 8/255 AutoPGD attack, 100 iterations, on the full CIFAR-10 test set (L2 0.5 AutoPGD for the L2 axis) run on the final soup (Fig. 2 caption). No AutoAttack suite, no restarts mentioned, no gradient-free attack, and no attack designed around the soup.
- Learned soups are trained with an adversary inside the loop, so the soup is trained against attacks on itself, which is closer to what we would call adaptive than a blend whose weights are never adversarially optimised.
- Evidence strength: weak to moderate. Single author, single dataset, no stated random seeds or confidence intervals, and the headline results are in figures. Their data shows the soup is attackable by a normal gradient attack; it does not show robustness beyond that attack.

## Cost
Grid search: quadratic growth in grid points with ingredient count. Learned soup: trains only the coefficients, but all ingredients must be in GPU memory at once. At inference a soup is a single network.

## Relevance to the Project
Our numbers for reference: blend a=0.4 of YOLO26n and fortify_v3_lo gives clean AP50 +2.4 (INRIA) / -0.5 (COCO, 95% CI -1.0 to +0.2) and a 20.2-point cut of r3_20k damage; a=1 gives +4.3 / -3.7 and a 30.8-point cut. Everything below is tied to those numbers.
- Real robustness vs hidden gradients: no result here addresses gradient hiding; attacks are run on the soup itself and find intermediate robustness. The paper's own warning is the useful part: robust loss between checkpoints is not smoothly convex, and a coarse 0.2 grid can miss structure. Our five values (0.2, 0.4, 0.6, 0.8, 1) are on that same coarse grid, so the smooth concave curve we see on non-adaptive damage could hide a bump on a fresh attack; this is an inference from their warning, not something they tested on patches.
- Curve shape: ResNets: smooth trade-off with the best accuracy at endpoints; WideResNets: improvement near the midpoint and a non-convex landscape. Our concave robustness-vs-a resembles their smooth ResNet curves qualitatively; I cannot compare numbers.
- Picking a: they could not split a validation set without contaminating the pretraining data, so they report on the test set and say early stopping is hard to do cleanly. This is a caution for us: pick a on practice sets and evaluate on held-out sets, and say how many blends were tried. Their learned per-layer weights suggest per-layer blending is possible but they found a single learned alpha overfit, and a per-layer search on 2 practice sets would invite overfitting of the choice.
- BatchNorm: not discussed, so no guidance on our BN-statistics result.
- Re-attack design: nothing here predicts failure of a patch attack on the blend. The paper's evidence that the loss between checkpoints is irregular argues for using several random starts (as the project's MAT grid already does) on the exact blend and for trying more than one a.

## Bad Triangle Plugin Fit
Low priority. A learned-soup option would need adversarial patch training inside the loop (a patch-pool AT loop over per-layer softmax weights), which is a new training job on Colab. The grid blend from the Croce note is enough for now. A cheap piece to borrow: log robustness on a finer grid (steps of 0.1) around the pick to look for non-monotone behaviour.

## Open Questions
- Does a finer a grid near 0.4 show a non-convex bump in patch damage after a fresh attack?
- Would per-layer weights (for example blending backbone and head separately) change the clean/robust trade-off for YOLO26n? Not tested here, and per-layer search risks overfitting.
- Which attack (APGD only?) was used for all reported plots beyond Fig. 2? I did not find it stated.

## Evidence Confidence
pdf_verified for what the text states (full text from the author PDF read by pdftotext); but the results are in figures and I read no numeric values, so the quantitative claims are not checked. I did not open the MIT DSpace thesis version, did not look at the figure images, and did not find an arXiv ID or code repository.

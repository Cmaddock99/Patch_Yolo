# Paper Review: AutoAttack — a fixed, tuning-free ensemble (APGD-CE, APGD-DLR, FAB, Square) as the minimum robustness test

## Citation
Francesco Croce, Matthias Hein (University of Tübingen). "Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks." ICML 2020, PMLR 119. arXiv:2003.01690v2 (ID verified against title). Code: https://github.com/fra31/auto-attack.

## Problem
Defense papers keep over-reporting robustness because their PGD evaluation is mis-tuned (fixed step size, too few iterations), uses a loss with vanishing gradients (cross-entropy on over-confident/rescaled logits), or relies on one attack family. Every new defense gets a hand-tuned evaluation, so results depend on the evaluator.

## Method / Main Argument
- **APGD (Auto-PGD)** (Sec 3, Alg. 1): PGD with momentum (α = 0.75) and a budget-aware step-size schedule. Start at step 2ε; at checkpoints (at 22% of the budget, then progressively shorter intervals, min 6%) halve the step if (1) fewer than 75% of the recent steps increased the loss, or (2) the step wasn't cut last time and the best loss didn't improve. After halving, **restart from the best point found so far**. Only free parameter: number of iterations. Exploration (large steps) → exploitation (small steps).
- **DLR loss** (Sec 4.1, Eq. 6–7): −(z_y − max_{i≠y} z_i)/(z_π1 − z_π3). Shift- and scale-invariant, so logit rescaling can't cause gradient masking. Sec 4 / Fig 2 shows CE-PGD fails just from dividing logits by a constant (gradients become exactly zero in float32).
- **Ensemble** (Sec 5): APGD-CE (no restarts), targeted APGD-DLR (9 targets), targeted FAB (minimum-norm attack, works under some masking), Square Attack (5,000-query score-based black-box random search, no gradients). 100 iterations per white-box run. Robust accuracy = **worst case per point** across all attacks.
- Diversity matters: some attacks fail badly on some models but at least one works; and different attacks succeed on different points (Sec 5).
- Randomized defenses (Sec 6): APGD averages 20 gradient samples per step (EOT), Square accepts an update only if it lowers the loss averaged over 20 forward passes; report mean ± std over 5 runs; FAB dropped because boundary points flip under randomness.

## Experimental Setup
Over 50 models from 35 defense papers (ICML/NeurIPS/ICLR/ICCV/CVPR), L∞ and L2, MNIST, CIFAR-10/100, ImageNet (1,000 val points); original or author-retrained weights. Fixed hyperparameters across everything (App. B). PGD comparison: three step sizes (ε/10, ε/4, 2ε) with/without momentum, 100 iterations × 5 restarts (App. C.1).

## Results
| Finding | Number | Source |
|---|---|---|
| AA lower than reported robust accuracy | 48/49 deterministic models; >10 pts in 13, >30 pts in 8 | Sec 6, Table 2 |
| Only case not lower | Qin et al. 52.84 vs 52.81 reported (that eval used 180 restarts × 200 iters) | Table 2 row 5 |
| Example broken defense | Wang & Zhang 2019: reported 66.9% → AA 26.93% | Table 2 row 22 |
| Discontinuous defense (Xiao 2020) | reported 52.4% → AA 18.50%; Square with 10k queries ×10 restarts → 8.0% | Table 2, App. D |
| Randomized defenses | AA lower in 9/9, >10 pts in 7/9 (e.g. JEM-10 47.6 → 9.92) | Table 3 |
| APGD vs best of 6 PGD variants | wins 32/43 (CE), 37/43 (CW), 35/43 (DLR) | Sec 4.2 |
| Most reliable single attack | APGD-T-DLR, max gap to best attack <12% (CE 89%, FAB 59%, Square 70%) | Sec 6 |

## Adaptive-Attack Evaluation
AutoAttack is deliberately *not* adaptive — it is a standardized minimum test. Authors say it should be "the minimal test for any new defense", not the ultimate attack (Sec 1). Where PGD with huge step 2ε beats APGD, they read it as loss-landscape manipulation / masking (App. C.1).

## Cost
APGD = one forward + one backward per iteration; total budget similar to what defense papers already used (Sec 5). No wall-clock table.

## Relevance to the Project
Classifier- and Lp-only, so the package can't be run on YOLO patch defenses. The *ideas* transfer directly to Bad Triangle's adaptive attacker and benchmark: step-size-free optimizer with restart-from-best, scale-invariant loss, per-image worst-case over a diverse attack ensemble (gradient + gradient-free), and EOT/5-run reporting for stochastic defenses (DPC-UNet).

## What This Means for Bad Triangle
1. **APGD schedule for patch optimization**: replace fixed-lr sign-PGD/Adam on patch pixels with: initial step 2×(pixel range fraction, e.g. 2·(16/255) or larger since patches are unbounded within the mask), momentum 0.75, checkpoints at 22%, then shrinking intervals; halve step when <75% of steps improved; restart from best patch. Track best-loss-so-far, not last iterate.
2. **Scale-invariant detector loss**: maximum person objectness/confidence is sigmoid-saturated; use logit-space or margin-style losses (e.g. person logit minus a threshold logit, or DLR-like ratio over top person scores) to avoid vanishing gradients; check the fraction of zero gradients as in Fig 2.
3. **Fixed attack ensemble per defense ("Bad-Triangle-AutoAttack")**: (a) APGD on objectness loss, (b) APGD on a different loss (class-score margin or a total-box-count proxy), (c) gradient-free random search on the patch (Square-style: perturb random square sub-blocks, accept if person score drops), (d) BPDA/EOT variant for non-differentiable or random defenses. Per image, take the worst case; report each component and the ensemble.
4. **Fixed hyperparameters across all defenses**: same iterations/restarts/EOT samples for every plugin row, so no defense gets an easier evaluation; publish the config.
5. **Worst-case per image AP**: compute person AP50 on the per-image worst-case patched images (the image version where the person is missed by the defended pipeline under any attack).
6. **Randomized defenses**: 20-sample gradient averaging, evaluate 5 runs, report mean ± std of defended AP50.
7. **Gradient-masking flag**: if the gradient-free attack beats APGD on a defense, or a huge-step attack beats small steps, flag that defense for obfuscated gradients (ties into Athalye 2018 checks already adopted).

## Open Questions
- How to define "success" per image for detection inside a worst-case ensemble (any person missed? recall drop? per-image AP?) — not addressed by a classifier paper.
- Patch threat model is L0-like/unbounded in a region; APGD's ε-dependent initial step needs a patch-specific default.
- FAB (minimum-norm) has no obvious patch analogue.

## Evidence Confidence
pdf_verified — full text read (Sections 1–6, Appendices A–D, Tables 1–5; Tables 6–14 skimmed headers only), read 2026-11-21.

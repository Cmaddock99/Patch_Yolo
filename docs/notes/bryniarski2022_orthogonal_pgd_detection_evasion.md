# Paper Review: Orthogonal PGD — attack "fool the model AND evade the detector" by alternating/orthogonalized gradient steps

## Citation
Oliver Bryniarski, Nabeel Hingun, Pedro Pachuca, Vincent Wang (UC Berkeley), Nicholas Carlini (Google). "Evading Adversarial Example Detection Defenses with Orthogonal Projected Gradient Descent." ICLR 2022. arXiv:2106.15023 (ID verified against title). **I read arXiv v1 (28 Jun 2021, "Preprint. Under review")**; the ICLR camera-ready may contain extra experiments not covered here. Code: https://github.com/v-wangg/OrthogonalPGD.

## Problem
Evading a detect-and-reject defense needs two non-linear constraints at once: misclassified by f and not flagged by detector g. The standard fix is a weighted sum L(f) + λ·g, which needs λ tuned, and the right λ may change during optimization. Detection defenses evaluated this way looked robust when they weren't.

## Method / Main Argument
- **Perturbation waste** (Sec 3.1): with a summed loss the attack often over-optimizes one constraint (e.g. pushes g far below threshold) while the other is still unsatisfied, wasting the perturbation budget.
- **Selective PGD** (Sec 4.1, Eq. 4–5): each step, if the input is not yet misclassified as the target, step on the classifier loss; otherwise step on the detector loss. Never spend budget on an already-satisfied constraint. Related to the margin-decomposition fix for imbalanced gradients.
- **Orthogonal PGD** (Sec 4.2, Eq. 6): same switching, but project out the component of the chosen gradient that lies along the other objective's gradient, so a step on f doesn't undo progress on g (the gradients are often near-opposite).
- Change is "a few lines" on top of standard L∞ PGD with projection.
- **Metric SR@N** (Sec 5): attack success rate when the defender sets its threshold for N% false-positive rate on clean data; they report SR@5 and SR@50 plus a full ROC curve.
- Non-differentiable detector parts get a differentiable approximation (SPAM histogram counting, Sec 5.4) — i.e. BPDA-style surrogate gradients.

## Experimental Setup
Four "previously unbroken" detectors, mostly with the authors' own code/models: Honeypot/Trapdoor (CCS'20, CIFAR-10), Dense Layer Analysis (EuroS&P'20, CIFAR-10), Sensitivity Inconsistency Detector SID (AAAI'21, CIFAR-10), SPAM steganalysis (CVPR'19, ImageNet, reimplemented with a 3-layer MLP on differentiable SPAM features). Targeted attacks with random wrong target; L∞ ε = 0.01 and 0.031 (8/255). Single GPU; minutes on CIFAR, hours on ImageNet (Sec 2.2). Results confirmed with defense authors for Honeypot and DLA.

## Results
| Defense | Original paper's attack | Orthogonal SR@5 (ε=.01 / .031) | Selective SR@5 (ε=.01 / .031) |
|---|---|---|---|
| Honeypot | 0.02 | 1.0 / 1.0 | 0.998 / 0.996 |
| DLA | 0.13 (at 20% FPR) | 0.374 / 1.0 | 0.83 / 1.0 |
| SID | 0.09 (PGD on authors' code) | 0.931 / 1.0 | 0.911 / 1.0 |
| SPAM steganalysis | 0.03 | 0.988 / 1.0 | not run |
Sources: tables in Figures 1–4. Neither variant wins everywhere: Selective beats Orthogonal on DLA at ε=0.01 (0.83 vs 0.374); Orthogonal is better at SR@50 on Honeypot (0.93 vs 0.505). The conclusion (Sec 6) explicitly warns against blindly applying the trick: adapt the attack to each defense.

## Adaptive-Attack Evaluation
Paper is itself an adaptive attack. Perfect-knowledge white-box (Sec 2.3). Sanity baseline included: FGSM drops Honeypot classifier accuracy to 0.06 but detector AUC is 0.994 — weak attacks make detectors look great.

## Cost
PGD-level cost plus a second backward pass per step for the detector and one projection; reported as minutes (CIFAR) to hours (ImageNet, SPAM detector at 1 img/s) on one GPU.

## Relevance to the Project
Directly applicable to the adaptive attacker under construction. Blind patch-recover = patch localizer (detector g) + inpainter; the attacker needs "person still suppressed after inpainting" AND "localizer doesn't fire". Summed losses with a fixed λ are exactly the failure mode this paper describes. SR@N is the right reporting format for any defense with a tunable threshold.

## What This Means for Bad Triangle
1. **Implement selective and orthogonal updates in the adaptive attacker** for every two-objective defense (patch-recover localizer; any "reject if anomalous" plugin): per step, compute ∇(person-suppression loss) and ∇(localizer score − τ); step on whichever constraint is unmet, with the other's gradient projected out. Patch pixels are the only variables (mask), so projection is cheap.
2. **Always run three variants** — summed loss (λ sweep: e.g. 0.1, 1, 10), selective, orthogonal — and report the *best* per image/defense (per-sample worst case), because neither variant dominated (Figs 1–4).
3. **Report SR@N**: fix the localizer threshold at 1% and 5% FPR on clean COCO persons (no patch), then report attack success = person missed AND not flagged (or flagged-but-inpainting-failed). Add ROC under attack; an adaptive attack should push AUC toward ≤0.5.
4. **Detection ≠ recovery for us**: in patch-recover the detector flags then inpaints, so "flagged" doesn't automatically mean "defended". Score final person AP50/recall after the full pipeline, and separately the localizer's TPR, so we can see whether the attack beats the localizer or the inpainter.
5. **Surrogate gradients for non-differentiable steps** (thresholded masks, morphological ops, connected components in the localizer, JPEG): use a soft mask / straight-through or a trained differentiable proxy (as SPAM did), and verify by checking final success on the real, non-differentiable pipeline.
6. **Include a weak-attack baseline row** (non-adaptive patch) to show the gap, as with FGSM on Honeypot.

## Open Questions
- All experiments are L∞ classifiers on CIFAR/ImageNet; unbounded-in-region patch attacks on detectors with many outputs (thousands of anchors) are untested — the "is constraint satisfied" switch must be defined via a threshold on max person confidence or AP-proxy.
- Which variant suits a three-way objective (detector, localizer, purifier)? Not studied.
- ICLR version not checked for additional results.

## Evidence Confidence
pdf_verified — full text of arXiv v1 read (Sections 1–6, all four case-study tables), read 2026-11-21. ICLR 2022 camera-ready not read.

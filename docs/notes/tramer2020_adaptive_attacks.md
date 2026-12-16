# Paper Review: Tramer 2020 Adaptive Attacks — how to build an adaptive attack that actually tests a defense

## Citation
Florian Tramèr, Nicholas Carlini, Wieland Brendel, Aleksander Madry. "On Adaptive Attacks to Adversarial Example Defenses." NeurIPS 2020. arXiv:2002.08347 (v2, 2020-10-23). Code: https://github.com/wielandbrendel/adaptive_attacks_paper

## Problem
By 2020 nearly every defense paper ran an "adaptive attack", yet the authors break all 13 defenses they studied (from ICLR/ICML/NeurIPS). The paper argues the problem is **methodological, not technical**: authors reuse adaptive attacks written for earlier defenses instead of designing one for the new defense. Key message: "adaptive attacks cannot be automated and always require careful and appropriate tuning to a given defense."

## Method / Main Argument
For each defense they walk through: how it works, initial hypotheses (from the paper *and the source code*), the final attack, and lessons learned. The recurring themes (Sec. 4) are the actual guidelines:
- **T0 Strive for simplicity (meta-theme).** Start from plain gradient descent with a suitable loss; add complexity only when simple attacks fail. Simple attacks are easier to debug.
- **T1 Attack (a function close to) the full defense.** If the defense is end-to-end differentiable, attack all of it; include pre-processing "if at all possible"; avoid extra loss terms unless needed.
- **T2 Identify and target the important defense parts.** Complex defenses often hinge on one or two parts.
- **T3 Adapt the objective.** Targeted / multi-targeted losses and feature adversaries (match an inner representation of another input) are often easier.
- **T4 Ensure the loss is consistent.** A loss is consistent if higher loss means a strictly stronger attack; an inconsistent loss can fail even with a perfect optimizer.
- **T5 Optimize with different methods.** Enough iterations, restarts, correct step size; try score-based/decision-based (black-box) attacks when gradients are poor.
- **T6 Use a strong adaptive attack for adversarial training.** Defenses combined with adversarial training often end up *less* robust than adversarial training alone when training used a weak attack.
Background tools restated: BPDA (forward through the non-differentiable part, backward through a differentiable approximation, often identity for denoisers) and EOT (average gradients over the defense's randomness).

## Experimental Setup
13 defenses: k-WTA, Odds are Odd, Generative classifiers, Robust Sparse Fourier Transform, MMC loss, Error-Correcting Codes, Ensemble Diversity, EMPIR, Temporal Dependency (audio), Mixup Inference, ME-Net, Asymmetrical Adversarial Training, "Turning a Weakness into a Strength". Mostly CIFAR-10 (also MNIST, ImageNet, audio), L-inf eps = 8/255 or 0.031 in most cases, threat model as claimed by each paper. Image classifiers only; **no object detectors**.

## Results (selected, as read)
- k-WTA: gradient-free estimate (M = 20,000 Gaussian samples, 100 steps) → 0% (vanilla) and 0.16% (adv-trained) accuracy.
- Odds are Odd: logit-matching feature attack + EOT → 0% detection rate (paper claimed 71.4% detection).
- Error-correcting codes: removing a numerically unstable sigmoid→log→softmax chain plus multi-target, 5 restarts, best-iterate → <5% vs reported 57% at eps 0.031. The paper's ~40% accuracy at eps 0.5 is called "a tell-tale sign of gradient masking".
- Ensemble Diversity: just 3× step size 48%→26%; 250 iterations → 10%; restarts → 7%; B&B attack → 0%.
- Sparse Fourier Transform: simply implementing the pre-processor differentiably and running C&W L0 → median 14.8 pixels, same as undefended.
- Mixup Inference: backprop through the whole mixing step, fresh random mixes each step → 43.9%, close to the 42.5% base model.
- ME-Net (randomized pre-processing + reconstruction): BPDA alone 35%/50%; BPDA + EOT (40 masks) → 15%/32%. They also found the "≈ identity" assumption behind BPDA was false for USVT on CIFAR-10.
- Asymmetrical Adversarial Training: better (consistent, multi-targeted) loss 30%→11% and 55%→37%.
- Turning a Weakness into a Strength: authors' PGD lacked the sign step; binary-search interpolation attack → 0% at 0% detection.

## Adaptive-Attack Evaluation (the checklist)
Concrete checks drawn from the text:
1. Read the source code, not just the paper (several breaks came from code bugs: missing sign in PGD, log/softmax instability).
2. Attack the full pipeline f(p(x)); implement pre-processing in an autodiff library where possible (Sec. 8 lesson).
3. Non-differentiable step → BPDA; but "BPDA should not be treated as a general-purpose method"; check that the approximation (e.g., identity) actually holds.
4. Randomness → EOT on the gradient at every step ("average the gradient in each step", not average n failed attacks); attacks must account for *all* randomness.
5. Check convergence: plot success vs. iterations; use enough steps (they criticize 10–40 step evaluations), several random restarts, step size tuning; keep any successful intermediate iterate.
6. Accuracy vs. distortion curve; unbounded attack must reach 100%; non-zero accuracy at huge eps = masking.
7. Adaptive results should be clearly better than oblivious ones; oblivious ≈ adaptive is a red flag.
8. Use diverse attack families (gradient, score-based, decision-based, B&B), not BIM/PGD/MIM variants of the same thing.
9. Evaluate on random noise; it can reveal variance-driven failures.
10. Ablate components to find where robustness comes from.
11. Report non-adaptive results only as a sanity check (appendix); AutoAttack and other automated tools are insufficient alone.

## Cost
Not reported as a general figure. Selected: k-WTA attack used 20,000 samples per gradient estimate × 100 steps; nuclear-norm ME-Net ~1 s per input (CPU), its adversarial training "on the order of 10 CPU years". Generative-classifier and Mixup defenses called expensive to attack.

## Relevance to the Project (YOLOv8 / YOLO11 / YOLO26)
- Direct match for the YOLO26 puzzle: T4 (loss consistency) and the "read the code" rule. Our YOLO26 run reached a *lower* training loss than YOLOv8n (final_det_loss 0.108) but only 16.3% suppression. A low loss with weak suppression is the inconsistent-loss symptom T4 describes (the training proxy does not match the eval criterion).
- Classification-only paper; detector-specific losses (per-anchor scores, top-k, NMS-free one2one head) need T3-style redesign; nothing here is tested on YOLO.

## What This Means for Bad Triangle
General: each defense gets (a) the existing oblivious attack (sanity, appendix), (b) a defense-aware attack through the full pipeline, (c) a convergence/restart sweep, (d) a mAP50-vs-budget curve plus an unbounded sanity point.
Note: `eot_pgd` (src/lab/plugins/core/attacks/eot_pgd_adapter.py, read 2026-11-19) defaults to steps=20, restarts=1, eot_samples=4, epsilon=0.016. Its `apply()` receives only `model`; EOT is over scale/translate/brightness/contrast/blur jitter, not over a defense. A grep of the repo found no BPDA/straight-through code. Under Tramer's criteria this is an oblivious attack with too few steps.
- **jpeg_preprocess / bit_depth**: BPDA with identity backward (or straight-through rounding); attack f(jpeg(x)). Also try a differentiable JPEG approximation. Check that BPDA-identity is valid (JPEG at low quality may not be ≈ identity).
- **median**: median is piecewise differentiable; attack through it directly in torch AND with BPDA-identity; report the stronger of the two.
- **c_dog**: if it is a convolution/difference-of-Gaussians, implement in torch and attack directly (Sec. 8 lesson: some pre-processors only need autodiff).
- **DPC-UNet purifier**: differentiable → attack end-to-end through UNet + YOLO (T1). If gradients through it look vanishing, use BPDA-identity as a second attack. For `dpc_unet_adversarial_finetuned.pt`, T6 applies: record which attack it was fine-tuned on; if weak, expect it to fall to a stronger one.
- **blind_patch_recover**: target the weakest part (T2), the patch localizer/mask step. Use BPDA through the hard mask, plus an objective that keeps the patch below the localizer's threshold while suppressing persons (feature-adversary idea, T3). **oracle_patch_recover**: an upper bound only, not an adaptive-robustness result.
- Report per-image worst case over all attacks (see Athalye 2018 §6.3).

## Open Questions
- How to define a consistent loss for "no person box above conf 0.25 after the one2one head" (hinge on raw logits vs. sigmoid top-k)?
- Is BPDA-identity valid for the inpainting recover step, which changes pixels a lot inside the mask?
- How many steps/restarts are enough for patch attacks on CPU (4 cores)? This needs a convergence plot.

## Evidence Confidence
pdf_verified. Full arXiv v2 PDF text read (pdftotext, 44 pp). One paragraph of Sec. 7.2 was truncated in extraction (not used). Date read: 2026-11-19.

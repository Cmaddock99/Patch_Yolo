# Paper Review: Athalye 2018 Obfuscated Gradients — warning signs of gradient masking and the BPDA / EOT / reparameterization fixes

## Citation
Anish Athalye, Nicholas Carlini, David Wagner. "Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples." ICML 2018 (PMLR 80). arXiv:1802.00420 (v4, 2018-07-31). Code: https://github.com/anishathalye/obfuscated-gradients

## Problem
Many defenses seem robust to iterative gradient attacks only because the attacker's gradient is useless, not because the model is robust. The authors call this **obfuscated gradients**, a special case of gradient masking, and show 7 of 9 non-certified ICLR 2018 white-box defenses rely on it.

## Method / Main Argument
Three types of obfuscated gradients, each with a fix:
- **Shattered gradients**: non-differentiable ops, numerical instability, or gradients that exist but point the wrong way. Fix: **BPDA**. Run the real (non-differentiable) layer forward and a differentiable approximation g ≈ f_i backward. Special case: if a preprocessor satisfies g(x) ≈ x, use identity on the backward pass, i.e. evaluate ∇f at g(x̂). Replacing the layer on both passes is "completely ineffective" or "many times less effective". BPDA needs more iterations.
- **Stochastic gradients**: randomized model or input transforms. Fix: **EOT**. Optimize E_t[f(t(x))] by averaging gradients over sampled transforms at every step.
- **Vanishing/exploding gradients**: iterative/unrolled defenses (e.g., purifiers that run an optimization loop). Fix: **reparameterization**. Choose x = h(z) with g(h(z)) = h(z) and differentiable h, then optimize z.

## Experimental Setup
Defenses evaluated in their own threat models: Madry adv. training and Cascade adv. training (not obfuscated), thermometer encoding, Guo et al. input transformations (crop-rescale, bit-depth, JPEG, TV minimization, quilting), LID, SAP, Xie et al. randomization, PixelDefend, Defense-GAN. Datasets: CIFAR-10 (wide ResNet, 95%), ImageNet (InceptionV3, 78.0% top-1; 1,000 images, targeted), MNIST (5-layer CNN 99.3%). PGD for L-inf, C&W Lagrangian for L2, "between 100 and 10,000 iterations". Classifiers only, **no detectors**.

## Results (Table 1, defended accuracy after their attack)
Thermometer 0% (eps 0.031); Guo et al. 0% (L2 0.005); SAP 0%; Xie et al. 0%; PixelDefend 9%; Defense-GAN 55% (MNIST, L2 0.005; BPDA ~45% success); LID 5%. Madry 47% and Cascade 15% were not reduced below their claims.
- Guo et al. (most relevant to us): **bit-depth reduction and JPEG broken with BPDA using an identity backward pass**; crop/rescale with EOT; TV-min and quilting with EOT + BPDA. Result: 100% targeted success, 0% accuracy at the smallest budget in the original paper.
- SAP: EOT with k = 10 samples, plus a fix for division-by-near-zero explosions → 9% at eps 0.015, 0% at 0.031.
- Xie et al.: EOT over the discrete transform distribution → 32.8% → 0.0%.
- PixelDefend: BPDA instead of unrolling → 95% → 9%.

## Adaptive-Attack Evaluation (the checklist, Sec. 3.1, quoted closely)
Signs that gradients are masked:
1. **One-step attacks perform better than iterative attacks.**
2. **Black-box attacks are better than white-box attacks.**
3. **Unbounded attacks do not reach 100% success.**
4. **Random sampling finds adversarial examples** that gradient attacks miss (they suggest ≥10^5 samples in the eps-ball).
5. **Increasing the distortion bound does not increase success** (success should rise monotonically and substantially).
Plus Sec. 6 evaluation rules: define a realistic threat model (give the attacker architecture, training algorithm and query access); don't cap attacker compute ("fewer than several thousand attack iterations" is not meaningful); make specific testable claims; evaluate adaptive attacks; report **mean over images of the best attack per image** (mean_x min_a), not the best single attack; re-run the adaptive attack after any defense change.

## Checklist Applied to Our YOLO26 Result (16.3% vs YOLOv8n 90%)
Numbers below come from ~/Adversarial_Patch/outputs/*/results.json on the lab machine (read 2026-11-19). All runs used 43 clean person detections, so one detection ≈ 2.3 points.
1. *One-step > iterative?* **Not tested.** No FGSM/single-step patch baseline exists. → Run one.
2. *Black-box (transfer) ≥ white-box?* **Warning sign present (weak).** White-box one2one run `yolo26n_patch_v3_one2one` = 11.6%; transfer v8n→v26n (v2) = 14.0%; joint v8n+v26n→v26n = 18.6%; warm-start from v8n = 14.0%; headline `yolo26n_patch_v2` (loss_source one2many_scores) = 16.3%. Transfer and white-box are equal or inverted. The expected strict "white-box > transfer" order does not hold, though the gaps are 1–3 detections.
3. *Unbounded reaches 100%?* **Not tested.** Only patch_size = 100 px was used. → Sweep patch area up to very large patches (Varela 2026 reports a 25%-area per-image patch blanks every image on YOLO26n, and the unbounded sign-gradient attack blanks 1.000).
4. *Random sampling beats gradient?* **Not tested.** No random/grey patch control is recorded in results.json. → Add noise and grey patch controls.
5. *More distortion doesn't help?* **Not tested.** No budget sweep. → Plot suppression vs. patch area.
Extra symptom: training loss converged *lower* than v8n's (README: final_det_loss 0.108) yet suppression stayed low. Either the optimized quantity is not what the evaluator measures (a train/eval mismatch, or an inconsistent loss in Tramer's T4 sense) or the gradient is masked.
Verdict: the 16.3% result **does not yet pass the checklist**. Three of five checks were never run, and the one that was run (transfer vs white-box) is a weak red flag. See the Varela note for the code-level gradient check.

## Cost
Not reported per attack in general. 100–10,000 iterations as needed; Defense-GAN reparameterized attack used 50k iterations, "under one minute per instance"; SAP EOT used k = 10 samples per step.

## Relevance to the Project (YOLOv8 / YOLO11 / YOLO26)
- Supplies the exact tests to decide whether YOLO26's apparent robustness is real or a gradient artifact.
- Its Guo et al. case is effectively our preprocessing set (JPEG, bit-depth, plus randomized transforms), broken with BPDA/EOT. So Bad Triangle's preprocessing defenses should be expected to fall to adaptive attacks unless shown otherwise.

## What This Means for Bad Triangle
- **jpeg_preprocess, bit_depth**: BPDA-identity backward (Athalye's exact recipe for Guo et al.). Report oblivious vs BPDA mAP50 side by side.
- **median**: attack through torch median (sub-gradient) and with BPDA-identity; take the per-image worst case.
- **c_dog**: implement differentiably, then attack directly. If it uses hard thresholds, use BPDA.
- **DPC-UNet purifier**: a single forward UNet → direct end-to-end gradient. If it is iterative or recursive (multiple passes), watch for vanishing gradients and add BPDA-identity or reparameterization. Log the gradient norm reaching the input as a masking diagnostic.
- **blind/oracle_patch_recover (inpainting)**: the mask step is shattered (hard threshold) → BPDA through the mask. If any randomness exists (random fill, random crops), use EOT. Inpainting is far from identity inside the mask, so BPDA-identity may be poor; a soft-mask surrogate is a better g.
- For every defense, run the five checks: single-step vs iterative, transfer vs white-box, unbounded patch (→ mAP50 ≈ 0 expected), random-patch control, budget sweep. Report mean over images of the per-image worst attack.

## Open Questions
- What is the "unbounded" analogue for patch attacks on detectors? Patch area → 100%? Per-image patches as the reference?
- How to estimate the random-sampling check affordably on 4 CPU cores (10^5 samples is not feasible per image)?

## Evidence Confidence
pdf_verified. Full arXiv v4 text read (pdftotext), including Appendices A and B. YOLO26 checklist numbers come from the lab machine's results.json files, read-only, 2026-11-19. Date read: 2026-11-19.

# Paper Review: Carlini & Wagner 2017 — all ten adversarial-example detectors fall to defense-aware loss functions

## Citation
Nicholas Carlini, David Wagner (UC Berkeley). "Adversarial Examples Are Not Easily Detected: Bypassing Ten Detection Methods." AISec '17 (ACM Workshop on AI and Security), Dallas, Nov 2017. doi:10.1145/3128572.3140444. arXiv:1705.07263v2 (ID verified against title). Code: http://nicholas.carlini.com/code/nn_breaking_detection.

## Problem
In 2017 many defenses stopped trying to classify adversarial inputs correctly and instead tried to *detect and reject* them. These detectors were evaluated with weak attacks (FGSM, JSMA) and attackers who did not know a detector existed. Do adversarial examples really have intrinsic, detectable properties?

## Method / Main Argument
- Three threat models (Sec 2.3): zero-knowledge (attacker unaware of detector), perfect-knowledge white-box (knows detector + weights), limited-knowledge (knows the scheme and training recipe, not the weights; uses transfer from a substitute trained on a disjoint data half).
- Base attack: C&W L2 with logit margin loss, binary-searched constant c (Sec 2.6). Robustness measured as mean L2 distance to the nearest adversarial example.
- Core recipe for breaking a detector (Sec 3.1, 7.2): build one differentiable function that is minimized only when the input fools the classifier **and** the detector says "natural". Example: an N+1-class wrapper G(x) where the extra "adversarial" logit is (Z_D(x)+1)·max_j Z_F(x)_j, so the loss stays roughly linear and well-scaled.
- Loss scaling matters: when the detector score is computed from probabilities (softmax) instead of logits, no good c exists and the attack fails (dropout case, Sec 6.1). Fix: change the loss, e.g. average the C&W loss over K fixed dropout masks (an early EOT).
- Preprocessing (3×3 mean blur, Sec 6.2) is just an extra conv layer: attack F(blur(x)) directly.
- Always ask *why* a detector works: Hendrycks PCA "works" on MNIST only because border pixels of real digits are exactly zero (Sec 4.1, Fig 2), a dataset artifact.

## Experimental Setup
MNIST (CNN, 99.4% acc) and CIFAR-10 (ResNet from Metzen et al., 91.5% acc). Ten detectors from seven papers: adversarial retraining (Grosse, Gong), conv-layer detector (Metzen), input PCA (Hendrycks), dimensionality reduction (Bhagoji), hidden-layer PCA cascade (Li), MMD test (Grosse), kernel density (Feinman), dropout uncertainty (Feinman), mean blur (Li). Seven of the ten had no released code and were reimplemented (Sec 7.2).

## Results
| Detector | Zero-knowledge result | White-box result |
|---|---|---|
| Grosse retraining (MNIST) | detects 98.5% | 100% evasion; L2 2.05 -> 2.26 (+10%) |
| Metzen conv detector (CIFAR) | 81% TPR at 28% FPR (vs 99% on FGSM/JSMA) | broken; L2 0.169 -> 0.227 |
| Li hidden PCA cascade | 62% TPR @ 37% FPR on MNIST; cascade FPR 92%/98% | n/a (already fails) |
| MMD test | fails even with 10,000 CIFAR images | n/a |
| Feinman KDE (MNIST) | detects; CIFAR fails (80% adv higher density) | evaded; L2 2.05 -> 3.81 |
| Dropout uncertainty | detects 75% MNIST / 95% CIFAR | naive G fails (60% detected); averaged-loss attack 98% success; CIFAR L2 ×5 to 1.1 |
| 3×3 mean blur | removes 80% of low-confidence C&W | no increase in distortion |
Sources: Sections 3.1–6.2. Only the dropout-randomization defense was "not completely broken" (Sec 6.1, 7.1): it made white-box attacks about as hard as transfer attacks.

Guidelines (Sec 7.2): use strong iterative attacks, show a white-box adaptive attack fails, report TPR and FPR (at least TPR at 1% FPR, ideally ROC), test beyond MNIST, release code.

## Adaptive-Attack Evaluation
This *is* the adaptive evaluation: every detector gets a defense-specific loss; limited-knowledge transfer attacks also succeed (e.g. Grosse 98% transfer success at L2 5.3 vs 5.1 baseline).

## Cost
Attack cost is standard C&W optimization (binary search over c); KDE attack sub-samples 100 training points to stay tractable. No timing tables. Cheap compared to detection benchmarks.

## Relevance to the Project
Bad Triangle's blind patch-recover is a detection-style defense (localize the patch, then inpaint), and median/JPEG/bit-depth are input transforms. Exactly the categories broken here. The "N+1 class" trick maps to "make the patch suppress person detections AND keep the patch localizer below its threshold". The dropout result maps to DPC-UNet/diffusion randomness: attack the expectation, not one sample.

## What This Means for Bad Triangle
1. **Three-tier threat model per defense row**: (a) non-adaptive (patch trained on bare YOLO), (b) white-box adaptive (defense in the loop), (c) limited-knowledge transfer (attacker trains a substitute localizer/purifier on a disjoint data half). Report all three; (b) is the headline.
2. **Combined loss for patch-recover**: L = person-objectness loss on the inpainted image + λ·max(localizer_score(patch region) − τ, 0) computed on logits, not sigmoid probabilities. Check that λ is well-scaled (sweep or binary search, like C&W's c) — a badly scaled loss will make the defense look robust.
3. **Detector-quality metrics**: for the blind localizer, report patch-detection TPR at 1% and 5% false-positive rate on clean COCO persons, plus an ROC; a localizer that flags many clean images also hurts clean AP via needless inpainting — report clean AP with the defense on.
4. **Preprocessors are layers**: put median/JPEG/bit-depth in the forward pass (differentiable surrogate or BPDA for non-differentiable parts) and confirm attack success doesn't just come back to baseline. Blur here gave zero extra robustness once attacked through.
5. **Randomized defenses** (DPC-UNet noise, random resize, EOT-PGD defenses): average the loss over K fixed random seeds per step (K≥20–30 as in Sec 6.1) and report white-box vs transfer gap.
6. **Sanity "why does it work" check**: inspect whether the localizer keys on an artifact of our patch (e.g. saturated colours, sharp square border) rather than adversarialness; test with a TV-smoothed or naturalistic patch and with a non-square shape.
7. **Use strong attacks only**: no FGSM-only numbers in the benchmark table.

## Open Questions
- Results are classifier-only on tiny images (MNIST/CIFAR); patch (L0-like, unbounded-in-region) attacks on detectors are a different budget, so L2 distortion numbers don't transfer — use attack success / AP drop instead.
- How to scale the combined loss when the detector output is many boxes (sum vs max over anchors)? Not covered.

## Evidence Confidence
pdf_verified — full text read (Sections 1–8), read 2026-11-21.

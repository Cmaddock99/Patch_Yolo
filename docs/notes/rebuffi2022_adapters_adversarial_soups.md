# Paper Review: Revisiting Adapters with Adversarial Training

## Citation
- Title: Revisiting Adapters with Adversarial Training
- Authors: Sylvestre-Alvise Rebuffi, Francesco Croce, Sven Gowal
- Venue/year: NOT STATED (arXiv preprint, October 2022)
- arXiv: 2210.04886
- Code: NOT STATED

## Problem
- Threat model: Untargeted ℓ∞-bounded adversarial perturbations of radius ε=4/255; adversarial training used as a regularizer to improve clean accuracy while maintaining robustness.
- Attacks used: PGD (2 steps for training, 40 steps for evaluation), AutoAttack+MultiTargeted (AA+MT), Fast-AT, N-FGSM, ℓ₂-bounded attacks, targeted ℓ∞ attacks, Pyramid attack
- Models: ViT-B16 (primary), ResNet-50 (for ablation in Section 3.2)
- Datasets: ImageNet, ImageNet-C, ImageNet-A, ImageNet-R, ImageNet-Sketch, Conflict Stimuli, MNIST, CIFAR-10, CIFAR-100, SVHN, SUN-397, RESISC-45, DMLab

## Method
- Co-trains a single backbone on clean and adversarial images using a weighted loss (Eq. 1/2), with domain-specific adapter parameters (φ_clean and φ_adv) while sharing the rest of the network.
- Shows that separate batch statistics are unnecessary; domain-specific scale/offset parameters (or a small adapter like a dual classification token) suffice to match AdvProp's dual BatchNorm performance.
- Uses the classification token of a ViT as the adapter (only 768 extra parameters out of 86M), enabling a clean mode and a robust mode by swapping tokens.
- Introduces adversarial model soups: linear interpolation of clean and adversarial classification tokens (controlled by β) to trade off clean vs. robust accuracy without extra inference cost.
- Demonstrates that model soups from independently trained nominal and adversarial models fail, but soups from co-trained adapters work smoothly.
- Training needed: Yes — supervised training from scratch on ImageNet (following He et al., 2022) with the co-training loss; PGD-2 adversarial examples generated on-the-fly.

## Experimental Setup
- Image size: 224×224 resolution for both training and testing.
- Attack steps: PGD-2 at training time, PGD-40 for evaluation; also tested PGD-5, Fast-AT (1 step), N-FGSM (1 step).
- Evaluation: Clean and robust accuracy on the whole ImageNet validation set; distribution shift robustness on ImageNet variants (C, A, R, Sketch, Conflict Stimuli).
- Hardware: NOT STATED

## Results
| Setting | Number | Source |
|---|---|---|
| Nominal training (ViT-B16) clean accuracy | 82.64% | Table 3 |
| Adversarial training (ViT-B16) clean accuracy | 76.88% | Table 3 |
| Adversarial training (ViT-B16) robust accuracy | 56.19% | Table 3 |
| Classification token adapter, α=0.5, clean accuracy | 83.56% | Table 3 |
| Classification token adapter, α=0.5, robust accuracy | 49.87% | Table 3 |
| Classification token adapter, α=0.4, clean accuracy | 83.76% | Sec 5.1 |
| Classification token adapter, α=0.4, robust accuracy | 52.19% | Sec 5.1 |
| Pure adversarial training robust accuracy vs AA+MT | 54.15% | Sec 5.1 |
| Co-trained (α=0.4) robust accuracy vs AA+MT | 49.55% | Sec 5.1 |
| Classification token soup (β=0.9) mean accuracy on ImageNet variants | 61.23% | Table 7 |
| Fine-tuned MAE-B16 mean accuracy on ImageNet variants | 57.23% | Table 7 |
| Pyramid-AT mean accuracy on ImageNet variants | 58.86% | Table 7 |
| Classification token soup clean accuracy (ImageNet) | 83.69% | Table 7 |
| Extrapolation β=1.05 clean accuracy | 83.81% | Sec 5.2 |
| Extrapolation β=−0.05 robust accuracy | 52.26% | Sec 5.2 |
| Untargeted ℓ∞ soup mean accuracy on variants | 60.56% | Table 8 |
| ℓ₂ untargeted soup mean accuracy on variants | 59.89% | Table 8 |
| Pyramid-ℓ∞ soup mean accuracy on variants | 60.49% | Table 8 |
| Classification token ensemble mean accuracy on variants | 62.18% | Table 7 |
| Independent networks ensemble mean accuracy on variants | 58.99% | Table 7 |
| PGD-5 clean accuracy | 83.60% | Table 6 |
| PGD-5 robust accuracy | 50.27% | Table 6 |
| Fast-AT clean accuracy | 81.31% | Table 6 |
| N-FGSM clean accuracy | 81.00% | Table 6 |

## Adaptive-Attack Evaluation
- Adaptive attack run: NO
- What was done: The paper evaluates robustness against standard attacks (PGD-40, AA+MT) but does not describe any attack specifically designed to defeat the adapter-based defense or the dual-token architecture.

## Cost
- Training cost: NOT STATED (supervised training from scratch on ImageNet; co-training loss with PGD-2)
- Inference cost / speed: Model soups require the same compute as a single network (×1); ensembles require ×2 compute (two forward passes).
- Clean accuracy change: Nominal training 82.64% → classification token adapter (α=0.4) 83.76% (+1.12%); adversarial training 76.88% → 83.76% (+6.88%)

## Quotes (copied by Qwen, verified against the source text)
1. "We demonstrate that, contrary to previous findings, it is not necessary to separate batch statistics when co-training on clean and adversarial inputs, and that it is sufficient to use adapters with few domain-specific parameters for each type of input."
2. "We show that training separate classification tokens of a ViT for the clean and adversarial domains is enough to match the classification performance of dual normalization layers with 49\times fewer domain specific parameters."
3. "First, we improve upon the top-1 accuracy of a non-adversarially trained ViT-B16 model by +1.12% on ImageNet (reaching 83.76% top-1 accuracy)."
4. "This suggests that a key element to make the co-training loss of Eq. 1 work for various normalization layers is to have trainable parameters which are specific to the clean and adversarial images."
5. "Our ViT-B16 obtains top-1 accuracies on ImageNet variants that are on average +4.00% better than those obtained with Masked Autoencoders."

## Relevance to the Project (Hermes)
- Direct evidence for the blend question: souping two independently trained ViTs (one nominal, one adversarial) fails ("both robust and clean accuracies drop immediately", Sec 5.2, Table 13), but souping co-trained adapters gives a smooth clean-vs-robust trade-off. Matches REPAIR's note and the reason `b40` works: its two ends share one training path (1.35% apart).
- Soups and extrapolation (beta slightly above 1 or below 0) are free at inference; an optional cheap test on the `w30` blend line.
- Classifiers only (ViT-B16, ImageNet), L-inf eps 4/255, no patches, no adaptive attack on the soup. Doesn't answer the re-attack question either.

## Bad Triangle Plugin Fit
- Kind: fortify architecture (domain-specific adapters, then a soup of the two adapter sets).
- Effort: M. YOLO26n has no class token; the analogue is a pair of small per-domain parameter sets (BN scale/offset or a head adapter) co-trained on clean and patched batches, then blended with one beta. Overlaps HARP's adapter idea.
- CPU ok? no for training (Colab).

## Open Questions
- Does a detector analogue (a small clean/adversarial adapter set on a frozen YOLO26n, souped) beat whole-weight blending on clean COCO? This links to HARP's adapter idea already in the matrix.

## Evidence Confidence
pdf_verified (arXiv HTML). Facts pulled by Qwen, checked by Hermes: 5/5 quotes and 24/24 result numbers found in the source; the independent-soup failure claim confirmed in Sec 5.2. Read 2026-12-18.

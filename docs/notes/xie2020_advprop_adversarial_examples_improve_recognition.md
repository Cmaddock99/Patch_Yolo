# Paper Review: AdvProp (Xie et al. 2020) — A separate auxiliary BatchNorm for adversarial inputs lets adversarial examples raise, not lower, clean ImageNet accuracy

## Citation
- Title: Adversarial Examples Improve Image Recognition
- Authors: Cihang Xie, Mingxing Tan, Boqing Gong, Jiang Wang, Alan Yuille, Quoc V. Le (Google; Johns Hopkins)
- Venue/year: the arXiv PDF (v2, 14 Apr 2020) carries no venue line; "CVPR 2020" is from the task brief.
- arXiv: 1911.09665
- Code/models: https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet

## Problem
Training on adversarial examples usually lowers clean accuracy (the paper cites ~10% drop on CIFAR-10 and ~15% on ImageNet for standard adversarial training). Hypothesis: clean and adversarial images come from different distributions, and sharing one set of BN statistics mixes them badly.

## Method
- Loss (Eq. 3): L(theta, x, y) + max over eps-ball of L(theta, x+delta, y), i.e. clean + adversarial samples as extra training data (not Madry's adversarial-only).
- Auxiliary BN (Sec. 4.2-4.3, Alg. 1): every BN layer gets a second copy used only for adversarial inputs. Per step: (1) generate the adversarial minibatch by attacking the network through the aux BNs; (2) clean batch through main BNs; (3) adversarial batch through aux BNs; (4) sum the two losses and take one step. All conv/other weights are shared and trained on both. Aux BN adds ~0.5% parameters (EfficientNet-B7).
- **At test time the aux BNs are dropped; only the main BNs are used.**
- More than two domains = more aux BNs (e.g., a third for AutoAugmented images; "Fine-grained AdvProp", Table 5: +0.3 on B0 and +0.0 on B7).
- Preliminary (Sec. 3, Fig. 2): adversarial training only: B3 78.2 vs vanilla 81.7; adversarial pre-training then clean fine-tune: B3 81.5 (-0.2), B7 84.8 (+0.3).

## Experimental Setup
- EfficientNet B0-B8 and ResNet-50/101/152/200 on ImageNet (supervised, no extra data); evaluate on ImageNet val, ImageNet-C, ImageNet-A, Stylized-ImageNet. PGD L-inf with eps 1-4 (n = eps+1 steps, step 1; eps=1: 1 step), later up to eps=6 for B7. RMSProp, EfficientNet recipe, AutoAugment on by default.

## Results
| Result | Vanilla | Adv training | AdvProp | Source |
|---|---|---|---|---|
| ImageNet top-1, EfficientNet-B7 | 84.5 | 85.1 | 85.2 | Fig. 4 / Fig. 5 |
| ImageNet top-1, EfficientNet-B0 | 77.3 (=77.6-0.3) | 76.2-ish read from Fig. 5 (AdvProp +0.9 over it) | 77.6 (PGD1, eps=1) | Fig. 4, Table 2, Fig. 5 |
| ResNet-50 / 152 gain over vanilla (76.7 / 79.0) | | -3.2 / -2.0 | +0.4 / +0.8 | Table 8 |
| ImageNet-C mCE, B7 | 59.4 | 56.0 | 52.9 | Table 1, Table 4 |
| ImageNet-A top-1, B7 | 37.7 | 40.4 | 44.7 | Table 1, Table 4 |
| Clean val acc using MAIN BN vs AUX BN, B0 | | | 77.1 vs 73.7 (+3.4) | Table 3 |
| Same, B7 | | | 85.2 vs 83.3 (+1.9) | Table 3 |
| B3 vanilla / adv-train-then-clean-FT / AdvProp | 81.7 | 78.2 / 81.5 | 81.8-81.9 | Fig. 2, Table 2, 7 |
- Clean accuracy gain is small (0.2-0.7 on EfficientNets; ImageNet-C and -A gains are much larger). Gains grow with network size; weaker attackers suit small networks (Table 2, B0 best at eps=1).
- Table 3 is the useful diagnostic: running the AdvProp-trained network with the aux BN (wrong BN) on clean images costs 1.9-3.4 points, so the two BNs really do hold different statistics, and the gap shrinks as models get bigger.
- With ordinary shared-BN adversarial training, large EfficientNets already beat vanilla at small eps (B7 85.1), so the clean-accuracy gain from aux BN over joint training is small for big models (+0.1 on B7, +0.9 on B0; Fig. 5). On ResNets joint adversarial training still loses accuracy (Table 8).

## Adaptive-Attack Evaluation
None. The paper does not measure robustness to adversarial attacks at all; it tests natural distribution shifts (C, A, Stylized). The attacks are only used during training, and they are small (eps up to 6/255, whole image).

## Cost
Each step adds the attack (n+1 forward/backward steps with PGD, n=eps+1 up to 5-7) plus a second forward/backward on the adversarial batch; so a training step is several times a vanilla step (the paper does not give an exact multiple or GPU/TPU hours in the text I read). +0.5% parameters in training, 0 at inference.

## Relevance to the Project
- Strongest evidence for a core idea: separate BN for attacked inputs can avoid the clean-accuracy loss of adversarial fine-tuning. But the paper's setting is the opposite of ours at test time: in AdvProp the test inputs are CLEAN, and the main BN (clean statistics) serves them. Our deployed inputs may contain patches, and our model only helps if the patched image is normalised sensibly.
- It fits our BN finding in one direction: our hardened model got worse (-5.5 clean COCO) when we re-measured BN stats on clean photos. AdvProp Table 3 shows the same effect in reverse (aux BN on clean data costs 2-3 points), i.e. BN statistics are domain-specific and swapping them costs accuracy. In AdvProp the shared weights are trained under both sets of stats and the main BN is clean-calibrated; in ours, the weights adapted to patch-mixed stats, and the cost sits in the weights. So a dual-BN retry would train weights that must work under CLEAN stats on clean images and aux stats on patched ones — presumably a smaller clean cost. But then at deployment the clean BN serves patched inputs and the damage cut could drop. Untested; this is the key experiment.
- AdvProp gains are largest for big networks; YOLO26n is a nano model (the paper reports small networks gain only 0.2-0.4 and favour weak attackers, B0 +0.3). Expect a modest benefit.
- The paper does not give any weight-space method; combining with blending is compatible (blend conv weights, keep main BN) but BN buffers of the blend must be handled.

## Bad Triangle Plugin Fit
- Same dual-BN wrapper as in the Det-AdvProp note: replace each BatchNorm2d in the model with a module that holds main and aux BN and switches by a flag; clean batch uses main, patched batch uses aux; export folds to main only. Patch pasting is the "attack"; no PGD needed.
- Variant to test cheaply: train with the patched batch through aux BN, clean batch through main BN, then evaluate three deployments: main-BN only (AdvProp default), aux-BN only (what our current patched-mixed model effectively approximates), and a per-image switch is not possible without a patch detector. Report both clean and patched numbers for main-BN.
- Effort M (module surgery on Ultralytics; fused Conv+BN at export must be disabled during training).

## Open Questions
- Does main-BN evaluation on patched images keep the 30.8-point damage cut? AdvProp does not say; it assumes attacked images are train-time-only.
- Does the "weights shifted" part of our clean cost go away with a clean-calibrated BN, or is it mostly conv weights adapting to patch patterns?
- Which gradient path matters: do aux-BN gains hold when the "adversarial" input is a pasted patch (large, structured) rather than an eps-ball perturbation?
- No wall-clock cost is reported; I could not verify the training multiple.

## Evidence Confidence
pdf_verified for method, Algorithm 1, Sec. 3-5 and Tables 1-8 (full text read). Figure values (Fig. 2, 4, 5) were taken from the extracted text, which is partly garbled; the B0 adversarial-training figure in Fig. 5 is uncertain. Not read: references/appendix beyond what is in the arXiv PDF; code. Venue not printed in the PDF.

# Paper Review: ODDR — training-free patch removal via Isolation-Forest outliers + SVD low-rank fill

## Citation
- Title: ODDR: Outlier Detection & Dimension Reduction Based Defense Against Adversarial Patches
- Authors: Nandish Chattopadhyay, Amira Guesmi, Muhammad Abdullah Hanif, Bassem Ouni, Muhammad Shafique (NYU Abu Dhabi eBrain Lab; TII Abu Dhabi)
- Venue/year: arXiv cs.CR, v2 dated 27 Aug 2024; published at ICCV 2025, pp. 22999-23008 (per the authors' own citation as ref [35] in PatchBlock, arXiv 2601.00367; not printed in the ODDR PDF)
- arXiv: 2311.12084 (v2 read)
- Code: none — Sec 7.8 says code is "closed IP and proprietary" and cannot be shared

## Problem
- Threat model (Sec 4.1): white-box w.r.t. the victim model; attacker replaces an image region with a patch to cause misclassification / misdetection / wrong depth. The main attacks do NOT know about the defense.
- Attacks: classification — GoogleAP (GAP), LaVAN, GDPA, Shape Matters (SM); detection — AdvYOLO (Thys et al. 2019, person-hiding patch) and Naturalistic Patch (Hu et al. 2021); depth — SSAP.
- Detectors: "the YOLO model [2]" where [2] is YOLOv4 (exact variant/weights not stated); Faster R-CNN on a subset of INRIA (appendix 7.4). Classifiers: ResNet-152/50, VGG-19, Inception-v3, ViT-b/16, Swin-v2-b. Depth: MIMdepth.

## Method (Algorithm 1, Sec 3)
1. Fragmentation: slide a square kernel k x k (20x20 used; 20-40 range) with stride k/2 over the RGB image; flatten each fragment to a vector (k*k*3).
2. Segregation: fit an Isolation Forest on that one image's fragments (sample size 30% of fragments; T trees — Sec 4.2 says 500, Sec 5.4 says fixed at 100: inconsistent). Score each fragment with the standard iForest anomaly score (Eqs. 1-2). Take the top (1-c) fraction as outliers (c = 0.8-0.85 in experiments, 0.8-0.95 range). Group overlapping outlier fragments into clusters; keep clusters with >= minPts fragments (20-30).
3. Neutralization: for each cluster, center a d x d square mask (d = 5-50 px) on the highest-scoring fragment's center pixel; replace the masked region with its truncated-SVD low-rank reconstruction keeping a fraction inf (0.7-0.85) of singular-value "information". Mean-fill was the weaker alternative.
- No training. Per-image, unsupervised. Hyperparameters c, d, inf are "active" and results use their "optimal tuned values" (Sec 5.4) — i.e., tuned per setting.

## Experimental Setup
- Classification: ImageNet and Caltech-101, top-1 on 1,000 test images (App 7.3.1); patch sizes 38x38 to 50x50 px.
- Detection: INRIA (outdoor persons) and CASIA (indoor gait dataset) with AdvYOLO and Naturalistic patches. Image counts, input size and IoU/AP protocol not reported. "Robust Average Precision" and "Recovery Rate" (fraction of successful attacks undone) are the metrics.
- Baselines: LGS, Jedi, Jujutsu, DefensiveDR (DR, their prior work), plus certified DS and PatchGuard on classification.

## Results
| Setting | Clean | Attacked | ODDR | Best baseline | Source |
|---|---|---|---|---|---|
| ImageNet ResNet-152, GAP | 81.2 | 39.3 | 79.1 | DR 66.2, Jedi 64.4 | Table 4 |
| ImageNet ResNet-152, LaVAN | 81.2 | 10.1 | 74.1 | DR 59.4 | Table 4 |
| ImageNet Swin-v2-b, LaVAN | 84.5 | 6.9 | 81.2 | LGS 60.9 | Table 4 |
| INRIA, AdvYOLO (YOLO) | 96.42% | 39.28% | 83.21% RAP | — | Table 2 |
| CASIA, AdvYOLO (YOLO) | 96.77% | 32.25% | 93.54% RAP | — | Table 2 |
| INRIA AdvYOLO vs baselines | — | — | 82.14% RAP / 43.86% recovery | LGS 21%/27%, Jedi 28.03%/42% | Table 5 |
| CASIA AdvYOLO vs baselines | — | — | 93.54% RAP / 61.29% recovery | LGS 84%/48%, Jedi 80%/50% | Table 5 |
| INRIA subset, Faster R-CNN | 100% | 33.33% | 86.66% | — | App 7.4 |
| KITTI depth, SSAP: mean depth error | — | 0.59 | 0.11 | — | Table 3 |
- Clean accuracy cost with ODDR on unpatched images (App 7.4): ImageNet 79.8 (R152), 77.3 (R50), 73.2 (VGG19); i.e., up to several points below the clean numbers in Table 1 (exact pairing of clean baselines per model is ambiguous in the extracted table).
- Internal inconsistencies: the contribution list (Sec 1) and Table 2 give CASIA 93.54% / INRIA 83.21%, while Sec 4.2.2 text says 93.54% INRIA / 83.21% CASIA; Table 5 gives INRIA 82.14%. Table 6 (Naturalistic patch) is garbled in extraction; text says ODDR beats LGS and Jedi on INRIA, exact cells not reliably readable.
- Ablation (Sec 5.1): Isolation Forest beat DBSCAN (up to 20% better patch overlap, ImageNet); SVD beat min/max/mean fill by up to 15%; ODDR beats SVD-only DR by up to 13%.

## Adaptive-Attack Evaluation
- Partial and weak (Sec 5.6, App 7.6). Because iForest is non-differentiable, they constrain the patch's per-channel mean/std to match the average of random clean fragments (|mu - m| <= 0.5, 1 <= sigma/std <= 2) while optimizing. On ResNet-50/ImageNet they report the clean accuracy going "from 78% to 73%" and "a robust accuracy of 76%" (wording ambiguous); conclusion: a distribution-matched patch becomes too weak. Mahalanobis plots (Figs. 8-9) show the adaptive patch no longer separates as outliers.
- Missing: no BPDA/EOT through the masking + SVD steps, no attack on detection, no attack that only needs to keep fragments below the top-(1-c) quantile (e.g., spread the patch so many benign fragments outrank it, or exploit the fixed d-size mask by using a patch larger than d). Stats-matching on mean/std only is a strawman: iForest uses all 1,200 pixel dims, but higher-order texture constraints were not tried.

## Cost
- Training: none.
- Inference: 0.034 s/sample (ImageNet/Caltech) and 0.041 s/frame (INRIA/CASIA) on an AMD Ryzen 5955 CPU (Sec 5.3); image resolution for these timings not stated. Complexity O(n t log s) for iForest + O(d^3) SVD.

## Relevance to the Project
- Directly on point: person-hiding AdvYOLO patches on INRIA with a YOLO detector — the same family as our YOLOv8n universal patch.
- Training-free and CPU-only, so it fits the 4-core lab box with no Colab.
- Risk for our setting: our fair-size patch is 25% of person height. ODDR assumes the patch is a small minority of fragments (top 15-20% outliers) and repairs a fixed d<=50 px square; a large patch on a 640x640 image may exceed d, and bright/edgy benign regions may outrank it. Must test at our patch sizes.
- Also useful as a detector-agnostic baseline for YOLO26n (no model internals needed).

## Bad Triangle Plugin Fit
- Kind: preprocess (blind patch-recover). Can reuse the existing inpainting plugin's mask->fill interface: ODDR = iForest mask generator + SVD fill.
- Effort: S (scikit-learn IsolationForest + numpy SVD; ~100 lines; no official code so behavior must be reimplemented from Algorithm 1).
- CPU ok? yes.
- Needs: hyperparameter sweep (k, c, d, inf, minPts) on clean COCO persons to bound the clean-AP cost; mask IoU vs ground-truth patch box (oracle masks already exist in the lab) to separate localization failures from fill failures; an adaptive attacker that adds a fragment-outlier penalty (e.g., differentiable kNN/Mahalanobis surrogate) plus BPDA through the fill.

## Open Questions
- Performance on large patches (>50 px, ~25% of person height) and multiple patches per image?
- Exact YOLO version, image count and AP protocol for INRIA/CASIA?
- Clean mAP cost on COCO-style busy scenes (many textured regions -> false outliers)?
- Robustness to a surrogate-gradient adaptive attack rather than mean/std matching?
- Which of the conflicting INRIA/CASIA numbers is correct?

## Evidence Confidence
pdf_verified (full arXiv v2 text incl. appendix read via pdftotext; Table 6 and some Table 1/7 alignments garbled in extraction and not quoted), read 2026-11-21.

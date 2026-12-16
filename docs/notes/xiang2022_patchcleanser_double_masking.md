# Paper Review: PatchCleanser — certified double-masking for any classifier (the masking idea behind ObjectSeeker)

## Citation
- Title: PatchCleanser: Certifiably Robust Defense against Adversarial Patches for Any Image Classifier
- Authors: Chong Xiang, Saeed Mahloujifar, Prateek Mittal (Princeton)
- Venue/year: USENIX Security 2022
- arXiv: 2108.09135 (v2, 8 Apr 2022)
- Code: https://github.com/inspire-group/PatchCleanser (footnote 1, Sec. 4.1)

## Problem
- Threat: one patch (square by default; also any rectangle up to an area, or two patches) of arbitrary content placed anywhere; fully adaptive white-box attacker. The defender must know (an upper bound on) the patch size/shape (Sec. 2.2).
- Task: image CLASSIFICATION, not detection. Models: ResNetV2-50x1, ViT-B16-224, ResMLP-S24-224.
- Goal: certified correct prediction with no abstention (stronger than Minority Reports, which only detects attacks).

## Method
1. Mask set (Sec. 3.4): k x k rectangular masks (default 6x6 = 36) tiled over the image. With image size n, estimated patch size p and k masks per axis: stride s = ceil((n - p + 1)/k), mask size m = p + s - 1. Lemma 4: a mask set with size m and stride s covers any patch of size <= m - s + 1, so at least one mask fully hides any allowed patch ("R-covering").
2. First round: classify the image with each single mask applied. If all 36 predictions agree, output that label (Case I).
3. Otherwise, for each "disagreer" mask (label differs from the majority), apply every mask again on top (two-mask images). If all two-mask predictions agree, output the disagreer's label (Case II). If no disagreer passes, output the majority label (Case III).
4. Certification (Algorithm 2, Theorem 1): an image is certified if the classifier is correct on ALL two-mask combinations (36x36 pairs) of the clean image. Then no patch inside the threat model can change the output. No attack needs to be run: certified accuracy is a lower bound on accuracy under any adaptive attack (Sec. 4.1 remark).
5. Training trick: fine-tune the base model with Cutout augmentation so it tolerates masking (App. A/C).
- Multi-shape: union of mask sets for 6 rectangle shapes covers any 1%-area rectangle; K patches: all K-mask combinations, certify on 2K-mask combinations (Sec. 5.1).
- Worst-case inference cost is O(|M|^2) model calls; an alternative O(|M|) algorithm with lower clean accuracy is in App. B.

## Experimental Setup
- ImageNet, ImageNette, CIFAR-10 (main); CIFAR-100, SVHN, Flowers-102 (App. C). Images at 224x224.
- Patches: 1/2/3% of pixels (ImageNet-type), 0.4/2.4% (CIFAR-10); also 2-62% for the limit study.
- Baselines: IBP, Clipped BagNet, De-randomized Smoothing, PatchGuard (BN/DS), BagCert.
- Runtime on RTX 2080 Ti, batch size 1.

## Results
| Setting | Number | Source |
|---|---|---|
| ImageNet 2% patch, PC-ViT clean / certified | 83.9% / 62.1% | Table 2 |
| ImageNet 2% patch, best prior (PG-BN) clean / certified | 54.6% / 26.0% | Table 2 |
| ImageNette 1% patch, PC-ViT clean / certified | 99.6% / 97.5% | Table 2 |
| CIFAR-10 2.4% patch, PC-ViT clean / certified | 98.7% / 89.1% | Table 2 |
| Vanilla ViT ImageNet clean | 84.8% | Table 3 |
| ImageNet runtime PC-ViT: 36 masks vs efficiency setting | 672.4 ms (83.8/62.2%) vs 78.8 ms (82.7/44.3%) | Sec. 4.3 |
| ImageNet large patch, PC-ViT certified: 64x64 / 112x112 px on 224 | 46.1% / 20.5% | Sec. 4.3, Fig. 8 |
| Any 1%-area rectangle vs 1% square, ImageNet certified (500 imgs) | 49.8% vs 68.2% | Table 4 |
| Two 1% squares vs one 2% square, ImageNet certified | 45.8% vs 63.2% | Table 4 |
| Cutout fine-tuning, PC-ResNet CIFAR-10 certified: vanilla -> cutout | 39.4% -> 78.8% | App. C Table 5 |
| Patch area over-estimated 4x | clean barely changes; certified drops gradually but still beats prior work | Fig. 6 |

## Adaptive-Attack Evaluation
- Not needed: certified accuracy is a provable lower bound against any attacker within the threat model (Theorem 1). No empirical attack reported.
- The guarantee depends on the patch-size estimate. An under-estimated patch (or one bigger than the covering size) voids it, as in all masking defenses (Sec. 5.3).

## Cost
- 36 to roughly 1,300 forward passes per image (36 first round plus 36 per disagreer); ~672 ms/img for ViT on a 2080 Ti at 36 masks; ~79 ms in the cheapest setting (Sec. 4.3).
- Training: optional Cutout fine-tuning of the base model.

## Relevance to the Project (what transfers to detection)
- PatchCleanser is a classifier defense, so it does not apply directly to YOLO. Its descendant ObjectSeeker (already planned) moves the masking idea to detection with patch-agnostic line masks and box pruning, without a patch-size prior. Read this for the principles:
  1. R-covering: if at least one mask hides the whole patch, the masked prediction is benign. For detection, our patch is 25% of person height, so masks must be at least that big relative to the person, and they then also hide much of the person. Expect low certified recall on small COCO persons.
  2. Two-mask correctness is the certificate. The detection analogue (ObjectSeeker) checks that a box survives every relevant mask.
  3. Masking invariance is the bottleneck: Cutout-style fine-tuning roughly doubled certified accuracy on CIFAR-10 (App. C). Direct lesson: fine-tune YOLOv8n/YOLO11n with random-occlusion augmentation (Colab) before running ObjectSeeker, and report with/without.
  4. Cost scales with mask count (36 to O(|M|^2) passes). On our 4-core CPU this means small evaluation subsets, or ObjectSeeker's cheaper k-line masks.
- Reporting lesson: separate clean accuracy, certified accuracy and the stated threat model (patch area, shape set, single vs multi), and test over-estimated patch sizes.

## Bad Triangle Plugin Fit
- Kind: certified wrapper (classification). Could become a crop-level verifier (re-classify each detected person crop with double masking, e.g. against false-positive or label attacks), but that does not address hiding attacks.
- Effort: M for a person-crop verifier (official code, timm models); not worth it for hiding.
- CPU ok: partial (36+ forward passes per crop with a small model; slow but feasible on subsets).
- Needs: patch-size bound per crop, Cutout-fine-tuned classifier.

## Open Questions
- Does Cutout/occlusion fine-tuning also make YOLO-family detectors more mask-invariant, raising ObjectSeeker certified recall? (Untested here.)
- Patch sizes in our threat model (25% of person height, i.e. a large fraction of the box) are in the regime where PatchCleanser itself degrades (20.5% certified at half-image patches).

## Evidence Confidence
pdf_verified (full arXiv v2 text read via pdftotext incl. App. A/C excerpts), read 2026-11-21.

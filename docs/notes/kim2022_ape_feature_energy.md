# Paper Review: APE — suppress patches via outlier "feature energy" inside the detector (full text not accessible)

## Citation
- Title: Defending Physical Adversarial Attack on Object Detection via Adversarial Patch-Feature Energy
- Authors: Taeheon Kim, Youngjoon Yu, Yong Man Ro (KAIST)
- Venue/year: ACM Multimedia (MM '22), Lisboa, 10-14 Oct 2022, pp. 1905-1913 (per KAIST Pure record)
- DOI: 10.1145/3503161.3548362. No arXiv version found.
- Code: none found (searched title + GitHub; none listed on author site or Kudos page)
- Access: ACM PDF blocked by Cloudflare (403) from this machine; Semantic Scholar marks it CLOSED; Wayback snapshot of the PDF URL is the paywalled landing page; browser tool unavailable (CDP not running). Only the abstract and third-party descriptions were read.

## Problem
- From the abstract: existing defenses target noisy, localized patches by removing noisy input regions, but newer patches are natural-looking and evade them. APE targets "common deep feature characteristics" of any adversarial patch on object detectors, digital and physical.
- Detectors, datasets, attack list: not available to me (full text unread). Secondary source (Zhang et al. 2025, arXiv 2510.17322) re-implements APE on Faster R-CNN and FCOS for person detection on Inria; PAD (CVPR 2024, arXiv 2404.16452) says APE is built into a specific network and "cannot directly provide defense for a wide range of object detectors".

## Method
What is known (abstract + third-party descriptions; details unverified):
- Concept "Adversarial Patch-Feature Energy" (APE): patch regions produce outlier/high-energy deep features (same intuition as Feature Norm Clipping, Yu et al. 2021).
- Two components: APE-masking and APE-refinement (abstract).
- Zhang et al. 2025 (Sec 2.2) describe it as: "Adversarial regions are detected based on multi-level outlier features. Then the first-layer outlier features are clipped within the detected adversarial regions." They classify it as an "outlier feature filter" that needs the target model's internal features.
- PAD (Sec 2) describes it as "an APE discovery and suppression module" incorporated into the network.
- Exact energy formula, layers used, thresholds, whether any training is required: not known.

## Experimental Setup
- Not read (full text inaccessible). Abstract claims digital and physical-world experiments.

## Results
| Setting | Number | Source |
|---|---|---|
| Original paper's results | not available (full text unread) | — |
| Faster R-CNN + APE, random texture (clean-ish) AP | 88.31% (undefended 88.52%) | Zhang et al. 2025, Table 1 |
| Faster R-CNN + APE vs non-adaptive adversarial clothing texture | AP 0.05% (undefended 0.03%) | Zhang et al. 2025, Table 1 |
| FCOS + APE, random / adversarial texture | 63.01% / 0.03% | Zhang et al. 2025, Table 2 |
| Faster R-CNN + APE vs texture optimized on FNC-defended model (transfer) | AP 2.03% | Zhang et al. 2025, Table 3 |
| Physical-world ASR on Faster R-CNN + APE, ensemble-optimized clothes | 94.53% (undefended 96.09%) | Zhang et al. 2025, Table 4 |
- Caveat: Zhang et al. attack full-body 3D adversarial clothing textures, much larger than a patch; APE was designed for patches. Still, it shows APE adds ~no protection against large-area attacks, consistent with their Sec 3 finding that feature-norm defenses (FNC) vanish as patch size grows (relative size 1.5x vs the standard 0.2 x box diagonal).
- APE's clean cost in that reimplementation is negligible (88.31 vs 88.52 AP).

## Adaptive-Attack Evaluation
- Original paper: unknown (not read).
- Third party: Zhang et al. did not adaptively attack APE specifically (only AT and FNC got adaptive attacks), but APE failed even against non-adaptive and transfer textures (Tables 1-4).

## Cost
- Not reported in what I read. Being a feature-level filter inside the detector, inference overhead is presumably small, but this is unverified.

## Relevance to the Project
- Conceptually close to things the lab can do cheaply on YOLOv8n: compute per-location feature norms in early/mid backbone layers, find outlier regions, clip features there (FNC-style but localized). That is a model-internal defense, unlike the lab's current pixel-space preprocessors.
- Strong warning for our fair-size (25% of person height) patch: the only independent evaluation found shows feature-energy/feature-norm defenses collapse against larger attack areas. Expect APE-like defenses to help only for small patches.
- YOLO26n's resistance might be worth probing with a feature-energy map (do our patches create high-norm features in YOLO26's backbone the way they do in YOLOv8n?) — a cheap diagnostic, not a defense.

## Bad Triangle Plugin Fit
- Kind: model-hardening / in-network feature filter (forward hooks on backbone layers), not a preprocessor.
- Effort: M (reimplement from description without the paper's formulas; needs forward hooks for Ultralytics YOLO and an adaptive attack through the hook).
- CPU ok? yes for inference (hooks + clipping), assuming no training.
- Needs: the full paper for the exact APE definition; per-layer norm statistics on clean COCO persons; adaptive attacker that includes the clipping in the gradient path (it is differentiable almost everywhere).

## Open Questions
- Exact APE formula, layers, thresholds, detectors and datasets in the original?
- Was any adaptive attack run in the original?
- Does it need training (e.g., learned refinement)?
- Does a localized feature-norm clip help YOLOv8n against our COCO patch at 25% person height, or collapse as in Zhang et al.?

## Evidence Confidence
abstract_only (abstract via KAIST Pure/ACM landing page + third-party descriptions and results from arXiv 2510.17322 Tables 1-4 and arXiv 2404.16452 Sec 2, both read in full text), read 2026-11-21. Get the ACM PDF (ACM DL is open access; download in a normal browser) before relying on any method details.

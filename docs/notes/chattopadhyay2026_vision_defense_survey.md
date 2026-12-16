# Paper Review: Vision Adversarial-Defense Survey (Chattopadhyay et al.) — broad taxonomy, thin on detection and adaptive evaluation

## Citation
- Title: A Survey of Adversarial Defenses in Vision-Based Systems: Categorization, Methods, and Challenges
- Authors: Nandish Chattopadhyay, Abdul Basit, Bassem Ouni, Muhammad Shafique (NYU Abu Dhabi eBrain Lab; TII Abu Dhabi)
- Venue/year: IEEE Access vol. 14, pp. 71634-71665, 2026 (CC BY 4.0, gold OA; per Crossref/OpenAlex metadata)
- DOI: 10.1109/access.2026.3687144; preprint arXiv 2503.00384 (v1, 1 Mar 2025)
- Code: none (survey)
- Version note: I read the arXiv v1 preprint. Crossref lists 171 references for the published version, while the preprint's own Table 1 says 152, so the published text may add or change content I have not seen.

## Problem
- Scope: systematize defenses for two tasks, image classification and object detection. Map each defense to the attacks it was tested against, its datasets and its "best performance" (Sec. I-B).
- Threats: Table 2 lists ~70 physical attacks (patches, clothing, light, stickers, acoustics) across classification, traffic-sign, person (incl. infrared) and vehicle detection, adapted from an earlier physical-attack survey.

## Method (taxonomy extracted)
- Classification (Sec. III, Fig. 3, Tables 3-4):
  - A. Model modification: defensive distillation, gradient regularization ("deep defense"), ADNet, Parseval nets, SafetyNet, detector sub-networks.
  - B. Re-training: adversarial training, meta adversarial training (MAT), virtual adversarial training.
  - C. Preprocessing: data compression (ComDefend, feature-distillation JPEG), data transformation, dimension reduction, feature squeezing, Defense-GAN, MagNet, high-level guided denoiser.
  - D. Patch defenses: PatchGuard, PatchCleanser, Jedi, ODDR, Local Gradients Smoothing (LGS), Jujutsu, DefensiveDR, Anomaly Unveiled.
  - E. Others: trapdoor/honeypot model, defenses against universal perturbations (UAPs).
- Object detection (Sec. IV, Fig. 11, Fig. 12 maps each defense onto the ML pipeline stage):
  - A. Certifiable: DetectorGuard, ObjectSeeker.
  - B. Empirical, model modification: Parseval networks, Gabor convolutional layers, Meta Adversarial Training.
  - C. Empirical, sample modification (preprocessing): Adversarial Pixel Masking (APM), Adversarial Patch-Feature Energy (APE), Segment-and-Complete (SAC), PatchZero, Jedi, ODDR.
- Future directions (Sec. V): cross-domain robustness, interpretability, ensembles, dynamic defenses, domain knowledge/human-in-the-loop, privacy-preserving defenses, standardized quantitative security metrics.

## Experimental Setup
- No experiments. Tables report each paper's self-reported "best performance" with its own dataset and metric.

## Results (as tabulated by the survey; numbers are each paper's own claims, not comparable)
| Detection defense | Attacks listed | Datasets | "Best performance" | Source |
|---|---|---|---|---|
| Meta Adversarial Training | patch | Bosch Small Traffic Lights | 47% | Table 5 |
| Adversarial Pixel Masking | patch | COCO, INRIA | 92.2% (INRIA) | Table 5 |
| Patch-Feature Energy (APE) | LaVAN, Adv T-shirt, Adv-cloak, naturalistic | INRIA | 91.4% (INRIA) | Table 5 |
| Segment and Complete | PGD, DPatch, MIM | COCO, xView | 45.7% (COCO) | Table 5 |
| PatchZero | masked PGD | PASCAL VOC | 66.1% | Table 5 |
| Jedi / ODDR | YOLO AP, naturalistic patches | INRIA, CASIA | 88.2% / 93.5% (CASIA) | Table 5 |
| DetectorGuard / ObjectSeeker | listed as Adv T-shirt, Adv-cloak | VOC, COCO (KITTI) | 32% (KITTI) / 68.1% (VOC) | Table 6 |
| Gabor conv layers | TOG, DAG, RAP, UEA | VOC, COCO | 43.2% (TOG) | Table 6 |
- Caveat: Table 6 lists Adv T-shirt / Adv-cloak as the "attacks covered" by DetectorGuard/ObjectSeeker. Those papers report certified recall against any patch within the threat model (see our DetectorGuard note), so the survey's attack mapping is loose.

## Adaptive-Attack Evaluation
- The survey does not assess whether each defense was tested adaptively. "Adaptive" appears only in passing (certification definition, SAC/PatchZero/Jujutsu blurbs); BPDA is mentioned in the LGS and table entries. It does not report that SAC/PatchZero were later broken by stronger adaptive attacks (cf. our OODSmoother note).

## Cost
- Not discussed per defense.

## Relevance to the Project
- Useful mainly as a citation for a taxonomy and as a checklist. Detection defenses listed that are NOT yet in our build plan:
  - APM (Adversarial Pixel Masking): a patch-mask predictor in front of pre-trained detectors (COCO/INRIA).
  - APE (Adversarial Patch-Feature Energy): feature-energy-based masking + refinement; ASD's paper (our note) shows APE+AT is a strong baseline on YOLOv8 (53.14 avg AP50).
  - PatchZero: segmenter + mean-colour fill with two-stage adversarial training. Already broken by OODSmoother's two-loss attack (VOC 0.070 mAP50).
  - Jedi (entropy-based localization + autoencoder completion): CPU-friendly; Matlab official code per ASD paper.
  - ODDR (outlier detection + dimension reduction; same group as the survey's authors).
  - Meta Adversarial Training: universal-patch adversarial training at low cost. Relevant to our PBCAT-style fine-tuning as an alternative recipe for universal patches.
  - Gabor convolution front-end (architectural; aimed at l_p attacks).
- Gaps (I checked the full text for these names): no NAPGuard, no diffusion purification (DIFFender etc.), no PBCAT, no ASD, no mention of YOLO-version differences or NMS-free heads, and no "certified recall" metric. It will not help explain YOLO26's resistance.
- Fair-evaluation takeaways (from what the survey lacks): never compare defenses by self-reported "best performance" across datasets; always re-run every defense on the same detector, patch, size and data, with an adaptive attacker (as ASD and OODSmoother do).

## Bad Triangle Plugin Fit
- n/a (survey). Candidate plugins it surfaces: Jedi (preprocess, S-M, CPU yes), APE (in-model feature clipping, M), APM (preprocess with a trained masker, M, Colab), MAT (training recipe, M, Colab).

## Open Questions
- Does the published IEEE version add detection defenses (171 vs 152 references)? Worth a quick diff if access to the IEEE PDF is easy.
- Which surfaced defenses have public code (APM, APE, ODDR)? Not reported by the survey.

## Evidence Confidence
pdf_verified (arXiv v1 preprint full text read via pdftotext; published IEEE Access version not read; metadata from Crossref/OpenAlex), read 2026-11-21.

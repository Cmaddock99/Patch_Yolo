# Paper Review: PatchBlock — ODDR-style outlier + SVD patch suppression tuned for edge CPUs

## Citation
- Title: PatchBlock: A Lightweight Defense Against Adversarial Patches for Embedded EdgeAI Devices
- Authors: Nandish Chattopadhyay, Abdul Basit, Amira Guesmi, Muhammad Abdullah Hanif, Bassem Ouni, Muhammad Shafique (NYU Abu Dhabi eBRAIN Lab; DakAI)
- Venue/year: arXiv cs.CR, v1 1 Jan 2026; no venue printed
- arXiv: 2601.00367
- Code: none found (no code link in the paper)
- Note: same group as ODDR (cited as ICCV 2025 in ref [35]); PatchBlock is essentially ODDR's pipeline with a faster Isolation Forest and a mutual-information signal.

## Problem
- Threat model (Sec II-A): white-box, "the attacker knows the model architecture and defense strategy" — but no adaptive attack is actually run (see below).
- Attacks: GAP (Google Adversarial Patch) and LaVAN on ImageNet classification; AdvYOLO (Thys et al., person-hiding patch) for detection.
- Models: VGG-19, ResNet-50 (ResNet-152 named in setup), ViT-16; detector YOLOv4 at 416x416 on INRIA and CASIA person data.
- Focus: running the defense on embedded CPU cores in parallel with GPU inference (Jetson Orin, Orin Nano, Lambda Tensorbook laptop).

## Method (Sec III, Algorithms 1-4)
1. Chunking: sliding window, kernel k (50 px chosen, Sec V-A), stride str; chunks flattened to vectors.
2. Separating: a "Fast Isolation Forest" (sample size 30% of chunks) whose trees use targeted cuts instead of random cuts: at each node pick k random attributes, choose the attribute/split maximizing a separability index (squared difference of the two sides' means times variance, divided by sum of side variances), searched with a gradient-based adaptive step (Eqs. 3-4, Algorithm 4; from Liu et al. 2018). Chunks with top (1-c) anomaly scores are flagged; c corresponds to a "1%" outlier threshold (Sec V-A).
   - Localized mutual information (Eq. 5): MI between each chunk's pixel intensities and its immediate neighbors, O(N*K) instead of O(N^2), computed in parallel; patch regions show abnormally high MI (Fig. 2). How the MI score is combined with the iForest score is not specified precisely — Algorithm 1 runs the forest on raw chunk vectors, Fig. 4 says Separating uses "Mutual Information and Fast Isolation Forests".
3. Mitigating: each flagged chunk is replaced by its truncated-SVD reconstruction retaining info = 85-90% of the singular-value mass. Unlike ODDR there is no cluster/minPts step or d x d square mask in Algorithm 1.
- No training.

## Experimental Setup
- ImageNet classification at 224x224; INRIA and CASIA person detection at 416x416 with YOLOv4.
- Devices: Jetson Orin (12-core A78AE), Orin Nano (6-core), Tensorbook (i7-11800H + 3080 Ti; Sec V-B says i7-12800H — inconsistent). PatchBlock on CPU, model on GPU, batches of 2-4.
- Number of test images, patch size, AP/IoU protocol: not reported. "Clean accuracy" of 100% for detection and adversarial values of 14.28% / 17.07% (= 1/7 and 7/41) suggest very small test sets.
- Clean accuracy of models with PatchBlock on unpatched images: not reported despite the "minimal clean accuracy loss" claim.

## Results
| Setting | Clean | Attacked | PatchBlock | Runtime (s/img, CPU) | Source |
|---|---|---|---|---|---|
| ImageNet GAP, ViT-16, Tensorbook | 83.85 | 0.0 | 77.90 | 0.0729 | Table I |
| ImageNet GAP, ResNet-50, Tensorbook | 79.45 | 3.0 | 68.65 | 0.0738 | Table I |
| ImageNet LaVAN, ResNet-50, Tensorbook | 81.10 | 6.0 | 72.3 | 0.0725 | Table II |
| INRIA AdvYOLO, YOLOv4 | 100 | 14.28 | 92.86 AP | 0.326 (Tensorbook) / 1.384 (Orin Nano) | Table III |
| CASIA AdvYOLO, YOLOv4 | 100 | 17.07 | 100 AP | 0.315 / 1.352 | Table III |
- Comparison (Table IV, GAP, ResNet-50, ImageNet; table garbled in extraction, values per text): PatchBlock 68.65% vs Jujutsu 60%, FNC 59.6%; table also lists LGS 53.86%, DS 35.02%, PatchGuard 30.96%, DR 66.2%, Anomaly Unveiled ~67.10%. ODDR's own paper reports 75.6% for ResNet-50/GAP, higher than PatchBlock; PatchBlock compares to ODDR only on speed.
- Efficiency (Sec IV-F): per-sample time PB 0.317 s vs ODDR 0.431 s vs Jedi 1.133 s; energy per batch PB 15.83 J, ODDR 20.57 J, Jedi 48.87 J (device for timing not clearly stated; energy measured on Tensorbook). Note ODDR's paper claimed 0.041 s/frame on a Ryzen — not reconcilable from the text.
- Localized MI cut MI time from ~250 ms to ~60 ms per image (Sec V-B).
- Robust accuracy is identical across devices for detection (deterministic pipeline), slightly different for classification.

## Adaptive-Attack Evaluation
- No. Despite the stated white-box/defense-aware threat model, no attack that optimizes against PatchBlock is reported. Only off-the-shelf GAP, LaVAN, AdvYOLO patches. The paper only says "adaptive attackers may reduce robustness margins" (Sec II-A).

## Cost
- Training: none.
- Inference: 0.07 s (224 px classification, laptop CPU) to 0.33 s (416 px detection, laptop CPU) and up to 1.38 s on Orin Nano; 2-4x the model's own GPU time (Table V, Sec V-B). Runs on CPU in parallel with GPU, so it adds latency even if throughput is preserved via batching.

## Relevance to the Project
- Same target as ours (AdvYOLO-style person-hiding patch on INRIA), CPU-only — fits the 4-core lab machine.
- Adds little over ODDR scientifically; main contributions are speed tricks (targeted-cut iForest, local MI). The local-MI cue is a new, cheap, training-free localization signal worth trying as a mask source.
- At ~0.3 s per 416 px frame on an 8-core laptop, expect ~0.5-1 s per 640 px image on the 4-core lab box — fine for offline evaluation over 282 COCO images.
- Weak evidence: tiny/unspecified test sets, YOLOv4 only, no clean-with-defense numbers, no adaptive attack. Treat its numbers as non-adaptive upper bounds.

## Bad Triangle Plugin Fit
- Kind: preprocess (blind patch-recover); best implemented as a variant/option of the ODDR plugin (mask source = iForest | local-MI | both; fill = SVD).
- Effort: S as an ODDR option (sklearn iForest is fine; the targeted-cut tree is only a speed optimization, M if reimplemented faithfully).
- CPU ok? yes.
- Needs: local-MI implementation (histogram MI per chunk vs neighbors), the same hyperparameter sweep and clean-mAP check as ODDR, and an adaptive attack (BPDA through SVD fill + penalty keeping patch chunks' MI/anomaly score below threshold).

## Open Questions
- How many test images, what patch size, and what AP protocol for INRIA/CASIA?
- How exactly are MI scores fused with the Fast iForest?
- Clean accuracy/mAP with PatchBlock applied to unpatched images?
- Does a 1% outlier threshold with 50 px chunks cover a patch that is 25% of person height (often >50 px and >1% of chunks)?
- Robustness to a defense-aware attacker?

## Evidence Confidence
pdf_verified (full arXiv v1 text read via pdftotext; Table IV garbled in extraction, values taken from text where possible), read 2026-11-21.

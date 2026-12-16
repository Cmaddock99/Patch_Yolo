# Paper Review: TRACE — causal (IV-regression) adversarial fine-tuning of YOLOv5/v8 against hiding patches

## Citation
- **Title:** TRACE: Confounder-free Adversarial Fine-tuning for Robust Object Detection
- **Authors:** Wonho Lee, Jisu Lee, Hyunsik Na, Sohee Park, Daeseon Choi (Soongsil University)
- **Venue / Year:** WACV 2026, pp. 6705–6714
- **DOI:** 10.1109/WACV61042.2026.00648. Open version: CVF Open Access PDF plus supplementary (https://openaccess.thecvf.com/content/WACV2026/html/Lee_TRACE_Confounder-free_Adversarial_Fine-tuning_for_Robust_Object_Detection_WACV_2026_paper.html)
- **Code:** none found. The paper and supplement give no link, and a web search found no repo. The patch generator IPG is arXiv 2508.10946 by the same group.

## Problem
- **Threat:** digital and physical adversarial **hiding** patches on multi-object detectors. The patch is placed inside the object's box with random location (25–30% of box size), rotation (±30°) and brightness (±10%) (Sec. 5.1.3).
- **Defender assumption (Sec. 5.1.1):** full access to the pretrained model but only **10% of the training data**. The method is a *fine-tuning* defense, not training from scratch.
- **Detectors:** YOLOv5l and YOLOv8l (COCO-pretrained). A YOLOv5 model trained on a 21-class snack dataset is used for the physical test.
- **Attacker:** white-box. "Adaptive" means new IPG patches optimized against the fine-tuned model (Sec. 5.2).

## Method
1. **Patch pool:** Incremental Patch Generation (IPG) produces 50 diverse universal patches per model. It uses Poisson-sampled batches and 200 epochs per batch with a decaying lr. The attack loss minimizes max(cls × obj) under random location and transformations (Eq. 8).
2. **Instrument variable in feature space (Sec. 4.2.1):** Z = F_adv − F_clean, where F = backbone output. Treatment T = F_clean + Z.
3. **AMR-GMM zero-sum game, adapted to detection (Sec. 4.2.2):** two VAEs.
   - Test function g creates a counterfactual CF = F_clean + g(Z) that *lowers* objectness×class (obj_cls). Loss: L_inst = −log p_i · log p_c + λ_reg‖g(Z) − Z‖² + KL (Eq. 5).
   - Hypothesis model h reconstructs causal features CC = F_clean + h(g(Z)) that *restore* obj_cls. Loss: L_causal (Eq. 6).
   - Both feature types are injected into the neck/head after the backbone.
4. **Adversarial fine-tuning (Sec. 4.3):** sample the h-decoder from Gaussian noise to get F_AC = F_clean + h_d(z). Then "causal inversion" builds an input image X_adv whose detection distribution matches F_AC: PGD on the KL divergence (Eq. 7) with ε = 0.3, step 2/255, 10 iterations. The detector is fine-tuned on clean + X_adv images.
- **Not reported:** fine-tuning epochs, optimizer, learning rate, VAE architecture, λ values, GPU, wall-clock time. The supplement (Sec. 6) admits there are many sensitive hyperparameters.
- **Baseline ImageAT:** pixel-space fine-tuning that pastes the same IPG patches.

## Experimental Setup
- **Data:** fine-tuning uses 10% of the COCO 2017 train set. Evaluation uses "10% of the MS COCO2017 **test** set" (Sec. 5.3).
- Clean accuracy is measured on COCO val (supp. Table 1).
- **Metrics:** mAP and mAR at IoU 0.50:0.95, and ASR = 1 − TPR/N. Results are mean ± std over 50 patches.
- **"No Attack" scores 1.0 for every model (Table 1).** This implies the scores are relative to each model's own clean predictions (pseudo-labels). That is my inference; the paper does not say so.
- **Attacks:**
  - (1) Trained: the 50 IPG patches used in fine-tuning.
  - (2) Adaptive: new IPG patches made white-box on the tuned model.
  - (3) Unseen NPSTV: IPG with NPS + TV losses (Table 2).
  - Plus a qualitative sweep over location, rotation and brightness on 500 single-object COCO val images (Table 3, Fig. 2), and a physical unmanned-store testbed (Fig. 3).

## Results
Table 1 (ASR, lower is better; mean ± std over 50 patches):

| Model | Base (attacked) | ImageAT trained | TRACE trained | ImageAT adaptive | TRACE adaptive |
|---|---|---|---|---|---|
| YOLOv5l ASR | 0.621 | 0.553 | 0.599 | 0.764 ± 0.007 | **0.691 ± 0.006** |
| YOLOv5l mAP | 0.263 | 0.379 | 0.243 | 0.176 | 0.170 |
| YOLOv8l ASR | 0.550 | 0.546 | 0.596 | **0.616 ± 0.027** | 0.630 ± 0.005 |
| YOLOv8l mAP | 0.342 | 0.405 | 0.283 | 0.326 | 0.260 |

- **Unseen NPSTV (Table 2):** TRACE ASR 0.657 vs ImageAT 0.762; mAP 0.199 vs 0.186.
- **Clean accuracy, COCO val (supp. Table 1), mAP50:**
  - v5: Base 0.658 → ImageAT 0.538 / TRACE 0.538 (mAP50-95: 0.469 → 0.364 / 0.365).
  - v8: Base 0.681 → ImageAT 0.540 / TRACE 0.580 (mAP50-95: 0.517 → 0.389 / 0.417).
  - The authors state "approximately 10% reduction" vs base.
- **What the authors claim works:** a smaller trained→adaptive generalization gap (+0.092 vs +0.211 ASR on v5) and lower variance across patches.
- **What stays weak (my reading of their own tables):**
  - Under adaptive white-box patches, both fine-tuned models have **higher ASR than the undefended base under its own white-box patch** (v5: 0.691 vs 0.621; v8: 0.630 vs 0.550).
  - TRACE loses to ImageAT on YOLOv8 adaptive ASR and mAP.
  - TRACE has *lower* mAP than ImageAT under random-noise patches.
  - Clean mAP50 drops by about 10–12 points.

## Adaptive-Attack Evaluation
- **Partial.** The authors do re-optimize patches (IPG, white-box) against the fine-tuned model. That is the right adaptive test for a hardening defense, because the VAEs are training-only and inference uses plain gradients. However:
  - there are no stronger or EOT-heavy attacks;
  - no BPDA is needed or used;
  - there is no defense-aware loss;
  - the absolute adaptive numbers show little or no robustness gain over the base model (see Results).
- The physical test is small and reported only as a bar figure.

## Cost
- **Inference:** zero overhead; the detector is unchanged. The supplement claims it can run on a Jetson Xavier.
- **Training:**
  - IPG patch generation, 50 patches at 200 epochs per batch;
  - VAE game training;
  - 10-step PGD causal inversion per image during fine-tuning.
- GPU type, hours and epochs are **not reported**.
- Uses only 10% of the training data.

## Relevance to the Project
- **YOLOv8:** one of only two papers here that actually fine-tune ultralytics YOLOv8, though at the *l* size, not n.
- **YOLO11 / YOLO26:** not tested. The backbone-feature injection would port to YOLO11 directly; YOLO26's one2one head is untested.
- **Cite it for:**
  - adversarial fine-tuning on ultralytics YOLO being feasible with 10% of the data;
  - the clean-accuracy cost (about 10 points mAP50);
  - pixel-space patch AT overfitting to the trained patches (ImageAT trained→adaptive gap).
- Do **not** cite it as strong robustness evidence.

## Bad Triangle Plugin Fit
- **Kind:** training (fine-tuning) defense.
- **Effort:** L. There is no code, many unreported hyperparameters, and two VAEs plus a custom feature-injection path inside the ultralytics model.
- **CPU ok?** No for training; yes for evaluating the resulting weights.
- **Needs:** a full reimplementation, a COCO subset, an IPG implementation, and Colab.
- **Comparison:** ImageAT, its simple baseline, is easy and roughly as good in their tables. "ImageAT-style patch fine-tuning" is the cheaper thing to build. TRACE adds little over our existing pipeline beyond the location/rotation/brightness sweep idea, which is a useful *evaluation* protocol for our universal patch.

## Open Questions
- Is the evaluation on COCO test-dev done against pseudo-labels? "No Attack = 1.0" suggests so.
- Why do adaptive ASRs exceed the base model's ASR? Is it the patch strength or the degraded fine-tuned model?
- Fine-tuning epochs, compute and hyperparameters are unknown, so the method is not reproducible from the text alone.
- How does it behave on nano models and person-only evaluation?

## Evidence Confidence
pdf_verified. I read the full CVF open-access paper (Secs. 1–7, Tables 1–3) and the full supplementary (IV validity, clean accuracy Table 1, qualitative sweeps, physical test, limitations). Date read: 2026-11-19.

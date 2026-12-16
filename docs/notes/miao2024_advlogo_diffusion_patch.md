# Paper Review: AdvLogo — natural-looking diffusion-generated patch that hides persons and shrugs off SAC

## Citation
- Boming Miao, Chunxiao Li, Yao Zhu, Weixiang Sun, Zizhe Wang, Xiaoyi Wang, Chuanlong Xie. "AdvLogo: Adversarial Patch Attack against Object Detectors based on Diffusion Models." arXiv:2409.07002 (v1 Sep 2024, v2 3 Mar 2025). Beijing Normal U. / Tsinghua / Northeastern. Venue: preprint (no venue printed in the PDF).
- arXiv ID verified against the PDF title page.
- Code: https://github.com/Bomingmiao/Advlogo (MIT; found by web search, not cited in the paper). It's built on a T-SEA-style `UniversalAttacker` codebase with Stable Diffusion 2.1.

## Problem
Classic AdvPatch-style patches are effective, but they look like noise, so a patch detector (SAC) can segment them out. GAN-based naturalistic patches (NAP, Hu et al. ICCV'21) look natural but attack weakly. AdvLogo tries to get both: a patch that looks like a real image (e.g. "a dog") and still suppresses person detections, with decent black-box transfer.

## Method
- Generator: Stable Diffusion 2.1 with DDIM, T = 20 denoising steps. The text prompt stays fixed ("a dog, 8k"), so the conditional embedding is frozen.
- Optimized variables (Sec. III-C/D): (a) the last-timestep latent z_T, perturbed **in the Fourier domain** (real and imaginary parts each bounded in L_inf by ε, PGD sign steps); (b) the **unconditional embedding** at the last timestep (plain gradient step). The ablation (Table II) shows that optimizing both ("Hybrid") beats either one alone.
- Loss (Eq. 4): mean squared confidence over all detection boxes, L_det = (1/ΣM_i) Σ conf². It's a pure suppression loss. There is **no NPS, no TV, and no explicit EOT** in the paper. Augmentation comes from the inherited patch-applier pipeline (not described).
- Gradient trick (Sec. III-E): treat the predicted noise at later steps as constant, so you only backprop through one UNet step instead of the full 20-step chain. That's a big memory/time saving.
- Placement: the patch is pasted at the **centre of each clean-image detection box** for the person. Training scale 0.15, test scale 0.2 (a fraction of box size; the exact definition is in the codebase). Patch resolution 512×512.
- Hyperparameters: K=5 inner iterations per batch, M=20 epochs, T=20, ε=0.2, step size for the unconditional embedding 1e-4, guidance-related value 30 (text: "η=30", ambiguous in the extraction).
- Budget: compute and GPU are not reported.

## Experimental Setup
- Data: INRIA Person (614 train / 288 test).
- Detectors (surrogate and victim): YOLOv2, YOLOv3, YOLOv4, YOLOv4-tiny, **YOLOv5** (version/size unspecified), Faster R-CNN, SSD. No YOLOv8/11/26.
- Metric: person mAP using **clean-image detections as ground truth** (clean = 100). Lower is a stronger attack. Black-box avg = mean over the 6 non-surrogate models.
- Baselines: AdvPatch (Thys et al.) and NAP.
- Digital only. No physical experiments.

## Results (Table I, mAP %, lower = stronger)
| Surrogate → | White-box mAP (AdvPatch / NAP / AdvLogo) | Black-box avg (AdvPatch / NAP / AdvLogo) |
|---|---|---|
| YOLOv2 | 5.66 / 38.05 / 37.60 | 39.52 / 62.04 / 44.13 |
| YOLOv3 | 13.89 / 55.39 / 43.01 | 58.19 / 58.19 / 46.92 |
| YOLOv4-tiny | 14.50 / 57.58 / 22.51 | 59.03 / 50.32 / 44.52 |
| YOLOv5 | 13.39 / 70.10 / 18.66 | 51.43 / 59.28 / 40.76 |
| Faster R-CNN | 8.62 / 44.13 / 38.93 | 28.78 / 55.44 / 54.93 |
- In the white-box setting AdvPatch is still stronger (e.g. YOLOv5 13.4 vs 18.7 mAP). AdvLogo beats NAP everywhere and is roughly on par with AdvPatch in transfer: better for the v3/v4-tiny/v5 surrogates, worse for v2 and Faster R-CNN.
- Ablation (Table II, YOLOv2 surrogate): black-box avg is 73.92 with no optimization, 71.70 embedding-only, 55.42 latent-only, 44.13 hybrid. Optimizing in the frequency domain gives better aesthetics than the spatial domain (Fig. 3: AES ~4.5–6.3 vs 3.5–4.6).
- Prompt matters (Table IV): "a dog, 8k" gives black-box 44.13, "a tree, 8k" 54.00.

## Defense Evaluation
- **SAC (Segment and Complete)** only, Table III. It reports the change in black-box avg mAP after SAC. AdvPatch's mAP rises by +3 to +19.4 points (SAC finds the noisy patch). AdvLogo's changes by only -0.12 to +1.20, i.e. SAC basically doesn't detect it. Example: Faster R-CNN surrogate, AdvPatch 28.78→48.15 (+19.37) vs AdvLogo 54.93→56.13 (+1.20).
- No adaptive attack against SAC (none was needed; SAC just fails to see the patch). No tests vs. inpainting, purification, ObjectSeeker, or adversarial training.

## Cost
- Needs SD 2.1 (~5 GB weights) plus a detector in the loop. One UNet backward per step thanks to the approximation, but still a GPU job. The paper gives no time. The repo uses DDP. In practice this needs a Colab T4/L4 at minimum, and CPU is impractical.

## Relevance to the Project
- The victim/surrogate set tops out at YOLOv5. There are no YOLOv8/YOLO11/YOLO26 numbers. Its raw suppression is weaker than a white-box AdvPatch (YOLOv5 white-box mAP 18.7 vs 13.4), so it won't fix the "need a stronger attack" problem.
- Its value is as the **stealthy/natural-patch threat model**: a patch that semantic/patch-segmentation defenses (SAC, and likely our inpainting patch-recover if it uses a patch localizer) cannot find. A patch-detection defense in Bad Triangle should be tested against it.
- Metric caveat: "clean predictions as GT" inflates attack numbers relative to our COCO-GT AP50 protocol.

## What This Means for Bad Triangle
- **Attack plugin: "natural-patch / AdvLogo".** Train on Colab with the official repo, porting the detector wrapper to Ultralytics YOLOv8n/YOLO11n/YOLO26n (the confidence-squared loss is trivial to port). Export the PNG patch, and Bad Triangle applies it at the person-box centre at 0.2 scale (CPU is fine for evaluation).
- Use it mainly to stress **patch-detection defenses** (SAC, inpainting-recover, PatchZero-like localizers, AntiStyler) and to report the "detector misses natural patch" failure mode.
- Effort: **M** (diffusion dependency plus detector port). Training: Colab GPU. Evaluation: CPU OK.
- Recipe note: the Fourier-latent plus unconditional-embedding trick could be reused for any "natural prior" patch generator.

## Open Questions
- How does it do on YOLOv8+/YOLO26 and with COCO-GT AP rather than clean-pred GT?
- Robustness under EOT/physical printing (never tested)?
- Does a defense-aware (adaptive) version still evade SAC, or does SAC retrained on natural patches catch it?
- Per-table "scale" definition (box-relative side length?). Need to check the repo config.

## Evidence Confidence
pdf_verified (full arXiv v2 text read, Tables I–IV). Code URL from web search. Read 2026-11-21.

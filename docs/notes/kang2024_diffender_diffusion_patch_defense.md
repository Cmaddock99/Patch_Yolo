# Paper Review: DIFFender — Stable-Diffusion patch localization ("AAP") plus inpainting restoration, with few-shot prompt tuning

## Citation
- **Title:** DIFFender: Diffusion-Based Adversarial Defense against Patch Attacks
- **Authors:** Caixin Kang, Yinpeng Dong, Zhengyi Wang, Shouwei Ruan, Yubo Chen, Hang Su, Xingxing Wei (Beihang / Tsinghua)
- **Venue / Year:** ECCV 2024 (arXiv 2306.09124 v4, 17 Jul 2024; README "Accepted by ECCV 2024")
- **Journal extension:** "Real-world Adversarial Defense against Patch Attacks based on Diffusion Model", Wei, Kang, Dong, Wang, Ruan, Chen, Su, arXiv 2409.09406 v1 (14 Sep 2024).
  - It adds an infrared extension: an IDC token, a temperature non-uniformity correction (TNC) loss and an infrared edge-aware (IE) loss.
  - It adds infrared pedestrian *detection* experiments (YOLOv3 and Faster R-CNN on LLVIP).
  - Project context lists it as TPAMI 2024; the arXiv text I read does not state the venue.
  - Its visible-domain results are identical to the ECCV paper.
- **arXiv / DOI:** arXiv 2306.09124; arXiv 2409.09406
- **Code:** https://github.com/kkkcx/DIFFender
  - Contents: `DIFFender_text_demo.py` (manual-prompt pipeline) and `Prompt_tuning_demo.py` (a drop-in for CoOp's trainer).
  - The README TODO still lists "Add complete code, detailed documentation and examples" as not done. Last push was Sep 2024.

## Problem
- **Threat:** localized patch attacks on **classifiers**: ImageNet with Inception-v3, Swin-S, ResNet-50 and ViT-B/16, and face recognition (FaceNet on LFW).
- **Attacks:** AdvP, LaVAN, GDPA (position + content) and RHDE (natural stickers).
- **Digital and physical:** digital, plus physical stickers on 10 ImageNet object categories.
- **Adaptive white-box:** BPDA attacks.
- **Detection:** the journal version adds **infrared** patch attacks (AIP, UAP) on pedestrian detectors (YOLOv3, Faster R-CNN).
- **No visible-light object-detection results in either paper.** The only DIFFender-on-COCO-detection numbers I found are third-party (AntiStyler Tab. 1).

## Method
1. **Localization via "Adversarial Anomaly Perception" (AAP), §3.1–3.2.**
   - Add noise at ratio t* = 0.5 to the image latent.
   - Do a *one-step* x₀ prediction twice: once with promptL (e.g. "adversarial" or a tuned prompt) and once with an empty prompt.
   - Take |difference| in latent space, sum over channels, and average over m = 3 noise draws (Eq. 1).
   - Binarize with a threshold θ (value not stated in the text I read), then apply Gaussian smoothing and dilation.
2. **Restoration.** Run the Stable Diffusion inpainting pipeline (UNet with 5 extra input channels for the mask) with promptR ("clean" or a tuned prompt) over the full diffusion sequence.
   - The paper suggests running restoration only when a patch is detected.
3. **Prompt tuning (CoOp-style), §3.3.**
   - 16 learnable context tokens for each of promptL and promptR.
   - Loss: `L = CE(mask, GT mask) + L1(x_r, x) + d(x_r, x)` (Eq. 6), where d is a weighted feature distance in the *downstream classifier's* layers.
   - **8-shot**, using a single attack (AdvP, 5% patch).
4. **Models in the official code:** `CompVis/stable-diffusion-v1-4` (VAE, UNet), `openai/clip-vit-large-patch14`, and `runwayml/stable-diffusion-inpainting`.
   - Everything is fp16 and hard-coded `.to("cuda")`. Inpainting uses 20 steps at 512 px.
   - The `runwayml/...` model id now returns an HTTP 307 redirect on the HF API, so you may need the `stable-diffusion-v1-5/stable-diffusion-inpainting` mirror.
5. **Infrared (journal):** an IDC token learned by textual inversion from 10 IR images, plus TNC and IE losses. α, β, γ, δ = 0.4, 0.6, 0.7, 0.3.

## Experimental Setup
- **ImageNet:** robust accuracy on 512 correctly-classified test images. Patch is 5% of the image, 100 attack iterations.
- **Baselines:** JPEG, Spatial Smoothing, DW, LGS, FNC, DiffPure, SAC, Jedi.
- **LFW:** GDPA and RHDE.
- **Physical (ECCV Tab. 8):** 256 frames per configuration.
- **Infrared (journal Tab. 8):** LLVIP, 128 images that the detector recognizes. Patch is 150 px (~15% of the object), confidence 0.5. Metric is attack success rate (ASR).

## Results
| Setting (source) | Undefended | DIFFender | Best other |
|---|---|---|---|
| Inception-v3 clean acc (ECCV Tab. 1) | 100.0 | 91.4 | SAC 92.8 |
| Inception-v3 BPDA+AdvP acc | 0.0 | 88.3 | SAC 84.2 |
| Inception-v3 BPDA+LaVAN acc | 8.2 | 71.9 | SAC 65.2 |
| Inception-v3 RHDE (natural) acc | 39.8 | 53.5 | LGS 49.6 |
| Swin-S BPDA+AdvP / LaVAN acc | 1.6 / 3.5 | 94.5 / 85.9 | SAC 92.8 / 84.6 |
| AdvP at 15% patch size, Inc-v3 (Tab. 3) | 0.0 | 56.6 | SAC 34.8 |
| LFW RHDE acc (Tab. 7) | 42.8 | 60.7 | LGS 53.5 |
| IR YOLOv3 ASR, AIP / UAP (journal Tab. 8) | 84.4 / 89.1 | 14.8 / 10.2 | TV-min 73.4 / 50.0 |
| IR Faster R-CNN ASR, AIP / UAP | 86.7 / 78.1 | 17.2 / 19.5 | TV-min 47.7 / 47.7 |
| **Third-party: COCO Faster R-CNN, Google patch mAP50 (AntiStyler Tab. 1)** | benign 51.6 / adv 16.6 | benign 34.1 / adv 19.4 | AntiStyler 51.6 / 32.5 |

- **What worked:** strong results on classifiers and on infrared detection. It generalizes from AdvP-only tuning to other attacks and patch sizes.
- **What stayed weak:**
  - Natural stickers (RHDE 53.5%).
  - Large patches (15%: 56.6%).
  - Clean-image cost: clean accuracy drops 100 → 91.4, and IR clean ASR rises 0 → 7.0.
  - On visible COCO detection a third party measured a large benign drop (51.6 → 34.1 mAP) and little adversarial gain.
  - Zero-fill instead of inpainting (ECCV Tab. 4, "NR") is only a few points worse on AdvP (84.0 vs 88.3).

## Adaptive-Attack Evaluation
- **Partial.** BPDA+AdvP and BPDA+LaVAN with a straight-through estimator through the binarization (§4.1). 100 iterations, 5% patch.
- **Not done:**
  - **No EOT over the diffusion randomness** (noise draws for localization, inpainting sampling) is described. The authors explicitly credit "inherent stochasticity" for adaptive robustness (§4.2 (1), and Tab. 4 discussion: "longer diffusion steps introduce more randomness"). That is the classic randomness-based obfuscation pattern from Athalye et al.
  - It is not stated how BPDA approximates the diffusion inpainting step (identity or otherwise).
  - No adaptive attack is reported for the infrared or detection experiments.
- **Treat robustness as unverified against EOT + BPDA.**

## Cost
- **Per-image time:** not reported numerically in either paper. They only say one-step localization saves a factor of T and that it is "several times more efficient than DiffPure".
- **Per call:** about 6 UNet evaluations for localization (2 prompts × m = 3) plus a 20-step inpainting run (official demo). Restoration can be skipped when no patch is found.
- **Third-party timing:** about **7.6 s per image on an RTX 3090** for COCO detection (AntiStyler Tab. 1: 7,606 ms Faster R-CNN, 7,603 ms DETR).
- **Extra models:** SD v1-4, SD-inpainting and CLIP ViT-L/14, several GB.
- **Training:** prompt tuning needs GT patch masks, paired clean images and downstream-model features (8-shot), using the CoOp/Dassl stack.
- **CPU:** **not supported by the official code** (CUDA and fp16 are hard-coded). It could be patched to fp32 CPU, but Stable Diffusion on a 4-core CPU would likely take tens of seconds to minutes per image (my estimate, not measured). A BPDA/EOT adaptive attack through it on CPU is impractical. **Colab GPU required.**

## Relevance to the Project
- **YOLOv8 / YOLO11 / YOLO26:** none tested. The nearest result is infrared YOLOv3 pedestrians. Visible-light detection evidence is third-party and unfavourable (AntiStyler Tab. 1/4).
- **Cite for:**
  - the AAP idea (diffusion denoising disagreement localizes patches);
  - DiffPure failing on patches (Inc-v3 AdvP 10.5%);
  - as an example of an adaptive evaluation that **omits EOT** despite a stochastic defense, which motivates our BPDA+EOT protocol;
  - the cost argument (≈7.6 s per image on GPU).
- **Fit with our existing stack:** overlaps conceptually with the DPC-UNet purifier and with blind_patch_recover (localize, then inpaint).

## Bad Triangle Plugin Fit
- **Kind:** `recover` (localize, then diffusion inpaint).
- **Effort:** **L.** The code is incomplete and CUDA-only. It has a heavy dependency on SD and CoOp/Dassl. Prompt tuning would need re-targeting from classifier features to YOLO features.
- **CPU:** no (practically). Run it on Colab only.
- **Needs:** SD v1-4, SD-inpainting and CLIP weights; GT masks for 8-shot tuning (our patch-placement metadata could supply them); GPU.
- **If used:** run only the zero-shot manual-prompt variant ("adversarial"/"clean") on Colab over the 282-image set as a heavy reference baseline. Report clean and non-adaptive mAP50. Run any adaptive attack (BPDA + EOT over ≥8 noise draws) on a small subset and state the subset size.
- **Compared with our defenses:** expected to be far slower than AntiStyler, median or JPEG. A cheaper proxy for "diffusion inpainting" is our existing inpainting recover with a better localizer.

## Open Questions
- What is the binarization threshold θ, and how sensitive is it on COCO person images?
- Does AAP localize *universal* patches printed on persons at 640 px, or only 5% ImageNet patches at 512 px?
- How far does robustness drop under EOT over diffusion noise?
- Can localization alone (no inpainting) plus zero-fill give most of the benefit at about 1/4 of the cost (cf. Tab. 4 NR)?

## Evidence Confidence
pdf_verified. I read the full text of arXiv 2306.09124 v4 (ECCV, §1–5, Tables 1–8) and arXiv 2409.09406 v1 (journal, §1–7, Tables 1–12; the infrared physical-world section text was partially extracted), and inspected the official README and demo code. Date read: 2026-11-19.

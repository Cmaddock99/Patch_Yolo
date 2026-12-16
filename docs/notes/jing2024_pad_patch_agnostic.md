# Paper Review: PAD — training-free patch localisation from mutual information + JPEG-recompression cues, refined with SAM

## Citation
- **Title:** PAD: Patch-Agnostic Defense against Adversarial Patch Attacks
- **Authors:** Lihua Jing, Rui Wang, Wenqi Ren, Xin Dong, Cong Zou (IIE-CAS, UCAS, Sun Yat-sen Univ.)
- **Venue / Year:** CVPR 2024
- **arXiv:** 2404.16452 (v1, 25 Apr 2024). Supplementary is on CVF open access.
- **Code:** https://github.com/Lihua-Jing/PAD
  - The README says it is released "without parallel acceleration".
  - `run-PAD.py` uses SAM **ViT-L** (`sam_vit_l_0b3195.pth`) via `SamAutomaticMaskGenerator`.
  - Requirements pin torch 1.11, scikit-learn and OpenCV.

## Problem
- **Threat model:** any patch type, number, shape or location. The patch loss is not assumed, so hiding, misclassification and false detections are all in scope (Sec. 3).
- **Digital:** pre-generated patches. **Physical:** APRICOT, plus the authors' own 1100-photo video set with printed patches.
- **Knowledge model:** effectively **non-adaptive / transfer**. The patches are made against the detectors, never against PAD.
- **Detectors:** Faster R-CNN R50, YOLOv2, YOLOv3, YOLOv5s and **YOLOv8n**, all COCO-pretrained (Sec. 5.1).

## Method
Training-free and detector-agnostic preprocessing (Fig. 2):
1. **Semantic-independence heat map H_mi (Sec. 4.2):** slide a d×d window over a grey-scale image. For each window, compute mutual information (sklearn `mutual_info_score` in the code) with its 4 neighbours and average (Eqs. 3–5). Patches carry no information about their surroundings, so their MI is low.
2. **Spatial-heterogeneity heat map H_cd (Sec. 4.3):** re-save the image as JPEG over a range of quality factors Q_r and take the per-pixel squared difference (Eq. 7). Regions with a different compression history (the pasted patch) respond differently. The result is smoothed and normalised.
3. **Fusion (Sec. 4.4):**
   - Min-max normalise each heat map to [0, 255].
   - Weighted sum with r_mi = 0.5.
   - Adaptive per-image percentile threshold, p = 0.8 (Eqs. 11–12).
   - OPEN–CLOSE–OPEN morphology with base kernel min(w,h)/δ, δ = 80. Kernel sizes are k/2, k, 3k (supp Sec. 1).
4. **SAM refinement:** generate every SAM automatic mask. Keep masks whose intersection-over-area with the fused map is > t_m = 0.5 (Eq. 2). SAM "can be replaced with any pre-trained segmentation model".
5. **Removal:** black fill. Supp Table 3 also tests coherence-transport inpainting (inpaintBCT); black is better in most cases.
- **No training. All hyperparameters fixed** across patch types (Sec. 5.1).
- **Not stated in the paper:** window size d and the range of quality factors. Check `heatmap_MI.py` and `heatmap_CD.py` before porting.

## Experimental Setup
- **Data:** INRIA Person, 288 test images only (Sec. 5.1). Extra attacks on COCO-person, COCO and VOC (supp Table 1). Metric is **mAP@0.5**.
  - Clean mAP is about 96% for most detectors. How ground truth was defined is not stated (possibly the clean detections).
- **Attacks:** 11 patches.
  - DPatch 75×75 and 100×100, top-left corner, 200 iterations, lr 0.01.
  - Thys et al. "YOLO adversarial patch": OBJ, OBJ-CLS, Upper (printable).
  - Hu et al. Naturalistic Patch: P1–P6.
  - Supp: AdvTexture and T-SEA on YOLOv2; masked PGD on VOC.
  - **Labelling inconsistency:** the Sec. 5.1 text swaps the names (calls P1–P6 the YOLO patch). The Table 1 header assigns OBJ/OBJ-CLS/Upper to [43] (Thys) and P1–P6 to [17] (Naturalistic).
- **Baselines:** LGS, SAC (official), Jedi ("parameter tuning for some patches" because the defaults were weak), ObjectSeeker.
- **Physical:** APRICOT dev set (Faster R-CNN, ASR with IoU 0.10 and confidence 0.30), and the authors' 1100 photos (YOLOv8n, PR curves only).

## Results
Selected rows, mAP@0.5 (%) on INRIA. Main Table 1 covers Faster R-CNN; supp Table 2 covers YOLOv8n.

| Detector / defence | Clean | DPatch-100 | OBJ | Upper | P2 | P6 |
|---|---|---|---|---|---|---|
| FRCNN undefended | 96.13 | 3.84 | 50.37 | 49.99 | 74.30 | 47.66 |
| FRCNN SAC | 96.13 | 96.16 | 80.70 | 81.05 | 74.00 | 48.00 |
| FRCNN Jedi | 95.97 | 94.20 | 61.40 | 54.45 | 75.80 | 66.12 |
| FRCNN **PAD** | 96.11 | 96.26 | 84.55 | 88.95 | 87.81 | 83.23 |
| **YOLOv8n** undefended | 96.42 | n/a | 56.74 | 65.77 | 50.89 | 50.06 |
| YOLOv8n LGS | 96.60 | n/a | 47.52 | 82.00 | 51.41 | 64.30 |
| YOLOv8n SAC | 96.42 | n/a | 81.92 | 84.59 | 51.03 | 50.95 |
| YOLOv8n Jedi | 96.64 | n/a | 57.63 | 58.13 | 66.20 | 69.51 |
| YOLOv8n **PAD** | 96.40 | n/a | 87.53 | 88.92 | 74.84 | 77.25 |

- **Patch-localisation recall** (IoA ≥ 0.5, Faster R-CNN, Table 2): PAD 31–100% vs SAC 0–100% vs Jedi 9–41%. SAC is about 0–1.3% on P1/P2/P3/P5/P6.
- **YOLOv5s is the weakest case for PAD:** P1 42.01 vs 35.96 undefended (Table 1).
- **Ablation, YOLOv8n (Table 3):** the CD-only heat map is often as good as both cues combined (e.g. OBJ: 86.3 CD-only vs 87.5 both). Supp Table 4 (APRICOT) shows MI matters more for physical patches.
- **APRICOT, Faster R-CNN (Fig. 4):** ASR 2.27% with PAD. SAC, trained on APRICOT masks, is 0.1 points lower. The undefended ASR comes from the SAC paper (7.97%).
- **Other attacks (supp Table 1):** T-SEA on INRIA 17.05 → 74.93 (next best is Jedi at 40.22). On COCO-person, T-SEA reaches only 30.93 with PAD.
- **Internal inconsistency:** Faster R-CNN PAD-black OBJ is 84.55 in main Table 1 but 86.80 in supp Table 3.

## Adaptive-Attack Evaluation
- **No.** There is no defence-aware attack: no BPDA, no EOT and no gradient through PAD. Supp Sec. 4 only **argues** that adaptive attacks are weak, because a patch would need to match both the local image quality and the surrounding semantics, which hurts reusability. That argument is untested.
- **Our concerns** (my hypotheses, not claims from the paper):
  - The JPEG-recompression cue may be erased by compressing the whole attacked image at a common quality.
  - The MI cue may be weakened by a smoothness or texture prior.
  - SAM, JPEG and the thresholds are all non-differentiable, so a fair test needs BPDA (identity or a mask-STE) plus EOT.

## Cost
- **No training and no detector change.**
- **Runtime and FPS are not reported.** In the official code, MI is a Python double loop calling sklearn per window, the CD map re-saves the image at many JPEG qualities, and SAM ViT-L generates automatic masks. That is likely slow on CPU (not measured).
- **GPU:** strongly preferable for SAM ViT-L. The paper says SAM can be swapped for a lighter segmenter.

## Relevance to the Project
- **YOLOv8n:** directly evaluated (supp Table 2) and PAD is best on every patch. It is the only one of the three papers with YOLOv8 numbers from the authors themselves.
- **YOLO11n / YOLO26n:** not tested. PAD is model-agnostic, so it should transfer. Robustness on YOLO26 cannot be judged until our attack is strong there (16.3% suppression).
- **Cite it for:**
  - Training-free localisation that works on naturalistic patches.
  - Independent evidence that SAC and Jedi are brittle on naturalistic patches.
  - YOLOv8n baselines for LGS, SAC and Jedi.
  - A cautionary example: a CVPR defence with **no adaptive evaluation**.

## Bad Triangle Plugin Fit
- **Kind:** recover (blind localise → fill). It fits the same slot as `blind_patch_recover`. PAD's mask could feed our inpainter.
- **Effort:** **M**.
  - Port the code to the current Python stack (the repo pins torch 1.11 and numpy 1.22).
  - Vectorise MI, or compute it on a coarser grid.
  - Swap SAM ViT-L for ViT-B (the code has a commented-out vit_b line) or for no SAM, and ablate the choice.
- **CPU ok?** Partial. The heat maps are CPU-feasible but slow as written; SAM ViT-L on CPU is the bottleneck.
- **Needs:** official code (present) and SAM weights (public). No training data.
- **Adaptive evaluation we must add:**
  1. BPDA-identity through PAD inside `eot_pgd`.
  2. A "quality-matching" attack: random JPEG or resampling of the whole image inside EOT.
  3. A smoothness/TV prior on the patch to defeat the MI cue.
  4. Report the mask's IoA with the true patch under each attack.
- **Versus existing defences:** compare against `jpeg_preprocess` (same JPEG machinery, used differently) and `blind_patch_recover`.

## Open Questions
- What are the actual runtime, window size and quality-factor list (code only)?
- Does PAD still localise when the whole input has already been JPEG-compressed (e.g. COCO images are JPEGs and our patch is pasted digitally)?
- How does it perform on COCO-person versus INRIA? Supp T-SEA on COCO-person reaches only 30.93.
- How sensitive is it to r_mi, p and δ?

## Evidence Confidence
- **pdf_verified.** Read the full arXiv v1 text: Sec. 1–7, Tables 1–3, Figs. 4–6. Also read the CVF supplementary (Sec. 1–4, Tables 1–4) and the official repo README, `requirements.txt` and `run-PAD.py` header. Read on 2026-11-19.
- Table 1 values were taken from a raw-mode re-extraction of page 6.

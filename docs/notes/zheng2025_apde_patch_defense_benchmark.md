# Paper Review: APDE benchmark — unified evaluation of 11 patch defenses on person detectors (ICCV 2025)

## Citation
- **Title:** Revisiting Adversarial Patch Defenses on Object Detectors: Unified Evaluation, Large-Scale Dataset, and New Insights
- **Authors:** Junhao Zheng, Jiahao Sun, Chenhao Lin, Zhengyu Zhao, Chen Ma, Chong Zhang, Cong Wang, Qian Wang, Chao Shen (Xi'an Jiaotong U., CityU HK, Wuhan U.)
- **Venue / Year:** ICCV 2025, pp. 23476–23486
- **arXiv:** 2508.00649 (v2). The supplementary material is only on CVF open access (`Zheng_Revisiting_Adversarial_Patch_ICCV_2025_supplemental.pdf`), and it was read too.
- **Code / data:** https://github.com/Gandolfczjh/APDE (MIT). Dataset: https://huggingface.co/datasets/Gandolfczjh/APDE (~20 GB parquet). Retrained SAC/Adyolo/NAPGuard weights are linked from the README (Google Drive). **The README says the HF release is a reconstruction, not the exact paper dataset:** 57k/37k split by patch type, vs 56.4k/37.6k in the paper. The README roadmap still lists the detector evaluation framework and attack code as *to-do*.

## Problem
- **Evaluation paper.** Prior defense evaluations are inconsistent in parameters, attacks, patch placement and metrics. Some report only patch-localization accuracy.
- **Threat model:** universal patches (Eq. 1: EOT over transforms plus TV loss), mainly **hiding** attacks on the **person** class. **Appearing** attacks are covered in Supp. B.5. Digital white-box patches were trained on every target detector. There is a small physical test (§4.3) and adaptive attacks (§4.4).
- **Detectors (11):** YOLOv2, v3, v4, v5, v7, SSD, CenterNet, RetinaNet, Mask R-CNN, Faster R-CNN, Deformable DETR. **No YOLOv8/11/26.**

## Method (benchmark construction)
- **13 attacks:** T-SEA (Adam / MIM / PGD variants), TC-EGA, TCA, AdvPatch (object-score loss), GNAP and DM-NAP (naturalistic; GAN and SD-v1.4 respectively), AdvCloak, AdvTshirt, AA (appearing), AdvSticker (circle), UPC (dog-shaped). That gives **94 patches**: 8 attack families × 11 detectors plus 6 extras (Supp. Tab. 1, README).
- **Images:** 1,000 positive person images sampled from the INRIA test set (288) and COCO (2,693 person images). 416×416 PNG via pad/resize. **The patch is pasted on every labelled person.** Appearing patches go on negative images at random positions, 30–80 px. Masks and boxes are labelled automatically. 94 patches × 1,000 images = 94,000 images, split 6:4 train/test.
- **11 defenses (Table 1), in four groups:**
  - Patch segmentation: SAC, PAD (SAM ViT-L).
  - Patch detection: Adyolo, NAPGuard.
  - Patch priors: LGS, Zmask, Jedi.
  - Generative: DIFFender, NutNet (AutoEncoder32).
  - Certified: DetectorGuard, ObjectSeeker (k=30, β=0.6).
  - Reproduction details are in Supp. A.2. DIFFender was re-implemented because the official code is incomplete. For Adyolo and LGS, the detections were turned into masks and filled the same way as for the other defenses.

## Experimental Setup
- **Metrics (4):** person **AP@0.5** (main; mean *and minimum* over attacks per detector), **ASR**, **time per image (ms)**, and patch-localization **mIoU** in two forms: SmIoU (pooled pixels) and NmIoU (per-image mean). Clean AP without patches is reported as well (Supp. Tab. 2).
- **Physical (§4.3):** 30 printed patches, 3 distances (3/6/9 m), 5 light levels, angles from −90° to 90°, 540 frames on an iPhone 16 Pro.

## Results
**Table 2: person AP50, overall across 11 detectors (undefended 30.74), with time per image**
| Defense | mean | min | ms/img | clean AP (Supp. T2; undefended 92.70) |
|---|---|---|---|---|
| NutNet | **76.53** | **55.79** | 71 | 89.41 |
| PAD | 76.12 | 40.99 | **32,100** | 91.41 |
| NAPGuard | 75.94 | 46.93 | 59 | 92.68 |
| LGS | 71.58 | 29.55 | 82 | 86.64 |
| Adyolo | 63.12 | 26.59 | 62 | 92.69 |
| SAC | 60.88 | 20.62 | 44 | 92.70 |
| Jedi | 58.85 | 18.96 | 349 | 87.86 |
| Zmask | 56.71 | 6.43 | 417 | 90.99 |
| DIFFender | 56.23 | 11.98 | 1,240 | 86.55 |
- On YOLOv7, NutNet (63.66) scores *below* undefended (65.14) (Table 2).
- **Naturalistic patches** (GNAP, DM-NAP) slip past most defenses: SAC gains −0.01 / +0.19 AP (Table 4). Frequency histograms of naturalistic and non-naturalistic patches are similar. FID shows naturalistic patches are distributed differently from the rest. Hence insight (1): **data distribution, not high frequency, explains the failures.**
- **Retraining on APDE (Table 5):** SAC 4.17 → 71.29 on held-out AdvCloak. NAPGuard 50.21 → 70.89 on AdvTshirt. Adyolo improves little on AdvCloak (18.29 → 22.36). The headline "+15.09% AP@0.5" is the mean of all 21 cells in Table 5, including the 2 out-of-distribution attacks (my calculation reproduces 15.09).
- **Patch localization ≠ defense (Fig. 2):** NAPGuard has the best mIoU, but NutNet has the lowest ASR. Insight (2): **use the AP of the attacked object, not patch mIoU.**
- **Multi-patch, T-SEA (Table 3), person AP50 with 1/2/3 patches.** YOLOv3: undefended 32.20 / 29.83 / 27.14; NutNet 87.42 / 84.04 / 82.09; NAPGuard 87.37 / 85.23 / 83.10; PAD 86.57 / 80.24 / 81.31; ObjectSeeker 69.16 / 68.91 / –; DetectorGuard 68.50 / 68.32 / –.
- **Size (Fig. 8):** larger patches are easier to localize but harder to defend against.
- **Shapes (Supp. T3):** NAPGuard degrades on irregular shapes because its boxes are rectangular. NutNet and PAD stay consistent.
- **Filling (Supp. Fig. 1):** black ≥ gray. Inpainting is mixed, and overall "not substantial".
- **Appearing (Supp. T5):** PAD and NutNet reach 0.0 AP. Adyolo makes things worse.
- **Physical:** LGS and NAPGuard remove printed patches. PAD drops because it masks humans. Defenses are weakest between −30° and 30°.

## Adaptive-Attack Evaluation
- **Partial (§4.4, Fig. 5, Supp. A.3).** For SAC, Zmask, Jedi, DIFFender and NutNet they replicate each paper's own adaptive attack. For the others, Adyolo and NAPGuard get their detector outputs added to the attack loss. **PAD (SAM, not gradient-traceable)** gets only a heuristic: the patch is constrained to be semantically and spatially consistent with its surroundings. LGS gets a smoothness term added to the loss.
- **Results:** shown only as a bar chart (Fig. 5); I could not extract the numbers. Text: PAD "remains robust", DIFFender holds up better than NutNet ("stochasticity"), LGS is bypassed via smoothness, SAC is easily bypassed, Zmask and Jedi are "relatively robust". Insight (3): **complex/stochastic models or universal patch properties are relatively robust.**
- **Critical caveat for us:** no BPDA and no EOT over the defense's randomness is described. PAD's "robustness" comes from a non-gradient heuristic attack, and DIFFender's from randomness. Athalye et al. 2018 warn that both are classic symptoms of obfuscated gradients. Do **not** adopt insight (3) uncritically. The adversarial-clothes paper (arXiv 2510.17322) breaks Jedi physically with an 87.5% ASR.

## Cost
- Defense time per image is in the table above. GPU type is not reported in what I read. No training is needed to *use* APDE. Retraining SAC/Adyolo/NAPGuard needs a GPU. PAD (SAM ViT-L, 32 s per image) is impractical on CPU.

## Relevance to the Project
- **YOLOv8n / YOLO11n:** not tested. The closest tested model is YOLOv5 (ultralytics). The APDE patch PNGs (94 of them, in `assets/patches/`) give a free **transfer / non-adaptive attack suite** for our models.
- **YOLO26n:** no NMS-free detector was tested apart from D-DETR, which had the lowest undefended AP at 4.56. Their protocol gives no tooling for gradient masking.
- **Cite it for:** "patch-mIoU is the wrong metric"; reporting mean+min AP and time per image; the claim that naturalistic patches fail for distribution reasons; ranking NutNet/PAD/NAPGuard as the strongest non-adaptive defenses.

## Benchmark Protocol to Copy
1. **Primary metric:** person AP@0.5 (our ultralytics mAP50 restricted to person). Report **mean and minimum across attacks** for each detector. Add **ASR** with a fixed confidence threshold and IoU 0.5.
2. **Always report clean AP with the defense on** (Supp. T2). A defense that costs 6 AP clean (e.g. DIFFender 86.55 vs 92.70) has to earn it back.
3. **Time per image in ms** for every defense. Treat ≥1 s per image as impractical (PAD 32 s, DIFFender 1.24 s).
4. **Patch placement:** paste the universal patch on **every** labelled person, scaled to the person box, on fixed-size letterboxed inputs. They used 416; we use 640, so state the size.
5. **Attack suite, three tiers:**
   - (a) Our own white-box patches per model (v8n/11n/26n).
   - (b) **Transfer patches from APDE** (T-SEA, AdvPatch, TC-EGA, GNAP, DM-NAP). Include **naturalistic** ones. Their main failure finding is that defenses break on GNAP/DM-NAP.
   - (c) **Adaptive:** BPDA+EOT for each defense. Go *stronger* than APDE here (see caveat above).
6. **Robustness sweeps:** number of patches (1/2/3), patch size (small/medium/large; add the clothes paper's κ up to 1.5×), shapes (square/rect/circle/irregular), and fill method (black vs gray vs inpaint) for mask-based defenses.
7. **Do not use patch-localization mIoU as a headline.** If you report it, give both SmIoU and NmIoU: a gap between them shows a tendency to flag background as patch.
8. **Train/test hygiene for learned defenses:** split by **patch type**, not by image (as the README release does), and hold out at least two attack families as out-of-distribution.
9. **Certified defenses** get a constrained threat model (one patch, fixed size) and are reported side by side with empirical ones on the same images.
10. **Optional:** a small appearing-attack check on person-free images (Supp. B.5).

## Bad Triangle Plugin Fit
- **Kind:** evaluation method + dataset. Two concrete plugins:
  - (i) `apde_transfer` attack: load APDE patch PNGs and paste them onto persons. **Effort S, CPU yes.**
  - (ii) Optional SAC / NAPGuard defenses with the released retrained weights. **Effort M**, CPU for inference.
- **Needs:** the patch PNGs from the repo (no 20 GB download required) and our 282 COCO person images.
- **vs our defenses:** their best cheap defenses (NutNet 71 ms, NAPGuard 59 ms) are *learned patch localizers*. Our blind_patch_recover plays the same role with a heuristic localizer. Our purifiers (JPEG, bit-depth, median, DPC-UNet) are not among their 11. Their filling result suggests a black fill is enough, so inpainting quality is not the bottleneck.

## Open Questions
- What are the exact numbers behind Fig. 5 (baseline vs adaptive AP per defense)? They exist only as a chart.
- Do PAD and DIFFender stay robust under BPDA+EOT?
- Supp. Tab. 3's caption says "lower AP indicates better defense" for hiding attacks. That looks like a typo, because the values follow higher = better.

## Evidence Confidence
pdf_verified: full arXiv v2 main text (§1–6, Tables 1–5) plus the CVF supplementary (A.1–A.3, B.1–B.7, Supp. Tables 1–5) and the official README. Fig. 5 numbers could not be extracted. Read 2026-11-19.

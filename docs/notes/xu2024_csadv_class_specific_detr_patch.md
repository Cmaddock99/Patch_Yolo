# Paper Review: CSAdv — corner patch that hides one class in DETR via global attention, protecting other classes with a Hungarian-matched decoder-query loss

## Citation
- Xu, Wang, Zheng, Huang, Du, Zhou, Liu, Ma (Beijing Univ. of Posts & Telecom). "CSAdv: Class-Specific Adversarial Patches for DETR-Style Object Detection." ECAI 2024, Frontiers in AI and Applications vol. 392, pp. 1631-1638. doi 10.3233/FAIA240670. Open access, CC BY-NC 4.0.
- Code: none mentioned in the text I read.
- Access note: the IOS Press PDF endpoint returned only the HTML landing page to curl/web_extract. **The full text was read through a search-index copy of the open-access chapter**: Secs. 3, 4.1, 4.2.1-4.2.4, 4.3.1-4.3.3, 5; Tables 1, 3, 4, 5; captions of Figs. 2-6. Not seen: Table 2 per-class values, Related Work, and part of 4.2.3.

## Problem
Patch attacks were mostly built for CNN detectors and hide everything near the patch. DETR's global self-attention might allow a **remote** patch (in the image corner, not on the object) that hides only one chosen class and leaves other detections intact, which makes the attack harder for a human to notice.

## Method (Sec. 3)
- White-box. 64x64 patch (~1% of the image) fixed in an image corner (Sec. 3.1, 4.1).
- **Attack loss (Eq. 3):** mean class probability p(c_t) over the decoder predictions of the target class t.
- **Protection loss (Eqs. 4, 7):** L2 distance between the clean and patched **decoder query outputs** (the last decoder layer's embeddings fed to the FFN) for non-target predictions.
- **Matcher (Eqs. 5-6):** the patch reorders query indices (Fig. 3). Hungarian matching on L1 box distance restores the clean↔patched query correspondence before the protection loss.
- Total: λ1·Ladv + λ2·Lpro (Eq. 8). λ values not given in the text I saw.
- Optimiser: FGSM-style sign steps with a decaying step size. Trained only on images that contain the target class (to avoid class imbalance) (Sec. 4.1).

## Experimental Setup
- Models: DETR-R50 and Deformable-DETR-R50 (pre-trained).
- Data: VOC 2012 (train/test), COCO 2017 (cross-dataset). Traffic classes on COCO (Table 3).
- Metrics, both measured against the model's **own clean predictions**, not GT:
  - ASR = fraction of clean target-class boxes with no same-class box at IoU>0.7 after patching;
  - PSR = fraction of non-target clean boxes still matched at IoU>0.7 (Eqs. 9-10).
- Transfer to CNNs: DETR-trained patches tested on YOLOv3 and YOLOv5, in the corner and on the target (Table 4).

## Results

| Setting | mASR | mPSR | Source |
|---|---|---|---|
| DETR, VOC, 17 classes | 77.04 | 71.51 | Table 1 |
| Deformable-DETR, VOC | 71.39 | 46.37 | Table 1 |
| DETR, "person" target, VOC | 71.23 | 62.33 | Table 1 |
| VOC→COCO, DETR / DDETR | 73.12 / 70.63 | 69.12 / 47.01 | Sec. 4.2.2 |
| DETR patch → YOLOv3 / v5, corner | 37.34 / 36.63 | 50.74 / 49.13 | Table 4 |
| DETR patch → YOLOv3 / v5, on target | 96.23 / 98.74 | 41.27 / 34.26 | Table 4 |

- Target-class AP drops 57→14% on DETR. Non-target mAP also drops, 57→36% (Sec. 4.2.1), so "protection" is partial.
- **Deformable DETR has lower PSR.** The authors attribute this to sparse/local deformable attention behaving "more like convolution": the remote patch can't reach object features selectively (Sec. 4.2.1).
- **YOLO corner patches mostly fail** (CNN receptive field). On-target patches work (Table 4, Fig. 4).
- Loss ablation (Table 5, DETR VOC):

| Attack \ Protection | none | class-prob protection | query protection (Lpro) |
|---|---|---|---|
| Ladv (class prob) | ASR 99 / PSR 19 | 83 / 17 | 77 / 71 |
| query-distance attack | 99 / 6 | 76 / 20 | 83 / 31 |

  - So: matching on decoder queries is much better for *protection* than matching on output probabilities.
  - Without protection, the corner patch hides almost all target-class objects (ASR 99) but also wrecks other classes (PSR 19).
- Matcher vs plain index: PSR better for every class; ASR stays at 70-85% vs a 45% worst case with index only (Fig. 5).
- Averaging Lpro over all decoder layers: ASR 73.75 / PSR 68.37, about the same as last layer only (Sec. 4.3.3).
- DETR-Seg: ASR 60.85 / PSR 83.56 (Sec. 4.2.4).

## Adaptive-Attack / Defense Evaluation
- None. No defenses tested and no physical/printed evaluation (digital only).

## Cost
- One patch per class, FGSM iterations over target-class images; DETR-R50 forward/backward. GPU-scale. Hardware and time not stated in what I read.
- The Hungarian matching over N=100 queries per image is cheap.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- **Key point for YOLO26's patch resistance.** YOLO26 borrows DETR's *one-to-one assignment* but stays a CNN. CSAdv's power comes from *global attention* (a remote patch reaching all queries). It weakens with local attention (Deformable DETR) and fails for CNN YOLOs unless the patch covers the object. So one2one assignment alone doesn't grant DETR-style remote vulnerability. For YOLO26, the patch must sit on or near the person, like v8n.
- **The Matcher idea transfers directly.** Index reordering under attack (Fig. 3) also happens with one2one heads. Any loss that compares clean and patched predictions on YOLO26 (feature-consistency, protection, or "suppress the matched prediction") should Hungarian-match by box first. Comparing by anchor index may quietly target the wrong prediction, which could explain weak v26n results if Colin's loss relies on index/anchor identity.
- **Untargeted vs targeted.** Without the protection loss, the corner patch got 99% ASR on DETR's target class. For DETR-like detectors, plain class-probability suppression over all of the model's predictions of that class is very effective. Worth testing the equivalent on the YOLO26 one2one head: sum person probability over all one2one outputs, not just the top-k / matched ones.
- Metrics are clean-prediction-relative with IoU>0.7. That is lenient: a box shift counts as success. Not comparable to Colin's GT-based AP50.

## What This Means for Bad Triangle
- **Attack plugin (M, CPU ok on small models):** a "class-specific stealth patch" scenario: hide persons, keep other COCO classes. A defense that only checks for a global detection drop or anomaly would miss it. Needs a PSR-style "collateral" metric.
- **Loss utility (S):** a Hungarian-matched clean↔patched consistency term as a reusable component for one2one heads (YOLO26, RT-DETR).
- **Test idea (S):** place a patch in the corner vs on the person for v8n, v26n, RT-DETR. This measures the "reach" of each architecture. Bad Triangle defenses that mask the patch region assume locality, which RT-DETR may violate.

## Open Questions
- Does RT-DETR (hybrid CNN+transformer decoder, used in Ultralytics) show CSAdv-style remote vulnerability?
- Physical realisability of a corner patch (only digital).
- λ1/λ2 values, iteration count and Table 2 per-class numbers were not seen.

## Evidence Confidence
pdf_verified (full text of the CC BY-NC OA chapter read via a search-index copy; the PDF itself was not downloadable via curl; Table 2 and Related Work not seen). Read 2026-11-21.

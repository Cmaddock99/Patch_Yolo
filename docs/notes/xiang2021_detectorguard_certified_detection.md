# Paper Review: DetectorGuard — certified patch-hiding detection by cross-checking a detector with a robust objectness map (alert-based)

## Citation
- Title: DetectorGuard: Provably Securing Object Detectors against Localized Patch Hiding Attacks
- Authors: Chong Xiang, Prateek Mittal (Princeton)
- Venue/year: ACM CCS 2021 (DOI 10.1145/3460120.3484757)
- arXiv: 2102.02956 (v3, 26 Oct 2021)
- Code: https://github.com/inspire-group/DetectorGuard (stated in Sec. 1 and 5)

## Problem
- Threat: patch HIDING (false-negative) attacks. One contiguous patch region, arbitrary pixel content, any location within one of three location models: over-patch (on the object), close-patch (feature distance < 8 from it), far-patch (Sec. 2.2, 5.4). Fully adaptive white-box attacker.
- Guarantee: for a "certified" object, DetectorGuard either detects at least part of it (any overlap) or raises an ALERT, whatever the attacker does (Theorem 1). Class label is NOT guaranteed.
- Detectors: Scaled-YOLOv4-P5, Faster R-CNN R101-FPN, and a hypothetical Perfect Clean Detector (ground truth).

## Method
1. Base Detector: any off-the-shelf detector, run normally.
2. Objectness Predictor: BagNet-33 (ResNet-50 with mostly 1x1 convs, 33x33 receptive field), fine-tuned to classify feature-space boxes into object classes + background. Local logits are clipped to [0, c] (secure aggregation, like Clipped BagNet).
   - Slide an 8x8 window over the 48x48 feature map (416x416 input); classify each window with the clipped robust head; add the window's logits to every cell it covers.
   - Per cell, keep the max non-background score (label thrown away), then binarize with threshold beta * window area (beta = 32 VOC, 36 COCO, 11 KITTI).
3. Objectness Explainer: for every detected box, if the binary objectness inside it is non-zero, zero that region ("explained"). Then run DBSCAN (eps = 3, min_points = 24) on leftover objectness. Any cluster -> ALERT; otherwise output the base detector's boxes unchanged. Objectness the predictor misses is ignored (benign mismatch), which keeps clean AP almost unchanged.
4. Certification (Algorithm 2, needs ground truth): for every patch location, zero every clipped local logit the patch can touch (the worst case under clipping), rebuild the objectness map, and check that a DBSCAN cluster survives inside the object's box. If true for all locations, the object is certified.
- Extensions: an auxiliary robust classifier to filter false-positive boxes (Sec. 6.2, empirical only); PatchGuard robust masking as an alternative head (App. B, Table 5); multi-patch analysis (App. C).

## Experimental Setup
- PASCAL VOC (07+12 trainval -> 07 test), MS COCO 2017, KITTI (80/20 split, 3 classes). Images padded/resized to 416x416 (KITTI 224x740).
- Patch: 32x32 px (0.6% of the image). Certification on a 500-image subset because every location is checked.
- Metrics: AP, False Alert Rate at a fixed clean recall (FAR@0.8 VOC/KITTI, @0.6 COCO), Certified Recall CR@0.x.

## Results
| Setting | Number | Source |
|---|---|---|
| Clean AP vanilla -> defended, VOC: PCD / YOLOv4 / FRCNN | 100->99.3 / 92.9->92.4 / 90.0->89.6 | Table 2 |
| FAR@0.8 VOC: PCD / YOLOv4 / FRCNN | 0.9% / 4.0% / 2.9% | Table 2 |
| COCO clean AP YOLOv4: vanilla -> defended (FAR@0.6) | 73.6 -> 73.4 (1.6%) | Table 2 |
| VOC CR@0.8, YOLOv4: far / close / over | 24.6% / 18.6% / 7.5% | Table 3 |
| COCO CR@0.6, YOLOv4: far / close / over | 10.1% / 6.5% / 1.9% | Table 3 |
| KITTI CR@0.8, YOLOv4: far / close / over | 30.6% / 10.9% / 2.1% | Table 3 |
| Runtime VOC: YOLOv4 base / objectness predictor / explainer | 54.0 / 55.2 / 0.2 ms (~2x on 1 GPU) | Table 4 |
| Two 24x24 patches vs one 32x32 (PCD, 50 VOC imgs), over-patch CR | 3.1% vs 8.7% | Table 6 |
| Object-size context: COCO objects smaller than the 32x32 patch | 44.5% | App. A |
- Comparison from the ObjectSeeker paper (arXiv 2202.01811 Sec. 4.2, read for this note; table layout garbled in extraction, so text claims only): with a 1%-pixel patch, ObjectSeeker-Swin (no class certification) roughly doubles DetectorGuard's VOC certified recall in all three location models (+16.5 to +39.6 points absolute); ObjectSeeker-YOLOR gives about 6x on COCO over-patch; ObjectSeeker never raises alerts (FAR 0), and it can certify class labels, which DetectorGuard cannot.

## Adaptive-Attack Evaluation
- Not needed empirically: the guarantee holds against any attacker within the threat model (Theorem 1, worst case computed by zeroing clipped logits). No empirical attack is reported, apart from a visual case study (App. H).
- Limits of the guarantee: a single patch of a given size (multi-patch only proof-of-concept); success = any part of the object detected, or an alert; abstention counts as a win, so an attacker can cause denial of service by triggering alerts. False positives and class labels are not covered.

## Cost
- About 2x inference on one GPU (BagNet-33 costs about as much as YOLOv4); near 1x with 2 GPUs (Table 4).
- Training: fine-tune BagNet-33 on detection boxes (ImageNet-pretrained). GPU hours not reported.
- Certification is expensive (every patch location per object), hence 500-image subsets.

## Relevance to the Project
- Historical baseline for certified detection. ObjectSeeker (already planned) is alert-free, patch-agnostic, certifies labels and has much higher certified recall, so DetectorGuard is mostly for citation/comparison.
- Useful framing for our evaluation: report the three location models (over/close/far), report false-alert rate alongside AP for any alert-style defense, and state the robustness notion (any overlap vs IoU).
- Our universal patch sits ON the person (over-patch), where DetectorGuard certifies only 2-8%, so in practice it would not defend our current attack.
- Takeaway that carries over: certified recall is dominated by object size vs patch size. Our 25%-of-person-height patch is huge in that sense; certified numbers will be low for small COCO persons.

## Bad Triangle Plugin Fit
- Kind: certified / attack-detection wrapper (detector + robust objectness network + explainer).
- Effort: L (BagNet-33 fine-tuning on COCO person boxes on Colab, port of the clipping head, DBSCAN explainer, certification loop). Official code exists but targets YOLOv4/FRCNN.
- CPU ok: partial: inference on CPU is feasible but slow (two networks); certification over all locations is too slow on 4 CPU cores except on small subsets.
- Needs: Colab for BagNet training; an "alert" output type in the lab's result schema.

## Open Questions
- How does it combine with YOLO26's NMS-free head? The explainer only needs boxes, so it should be architecture-agnostic, but untested.
- What happens to FAR on crowded COCO person scenes (many people the base detector misses at a given confidence threshold)?
- Can an attacker cheaply force alerts on clean scenes (denial of service)? Not measured.

## Evidence Confidence
pdf_verified (full arXiv v3 text incl. appendices read via pdftotext; ObjectSeeker comparison from the text of arXiv 2202.01811 Sec. 4.2 only), read 2026-11-21.

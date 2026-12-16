# Paper Review: LDAP — a low-detectable adversarial patch: small, scattered, texture-consistent patches that evade a binary patch detector

## Citation
- Zijian Zhu, Hang Su, Chang Liu, Wenzhao Xiang, Shibao Zheng (Shanghai Jiao Tong University; Tsinghua University). "You Cannot Easily Catch Me: A Low-Detectable Adversarial Patch for Object Detectors." arXiv:2109.15177v1 [cs.CV], 30 Sep 2021. No venue is stated in the PDF.
- Code: no URL is stated in the PDF. The detectors were run through mmdetection (§4.1.2).

## Threat Model
- **Access:** white box. The method is gradient-based through the target detector (§3.5).
- **Setting:** digital only. The authors explicitly removed the EOT and physical modules from all baselines (§4.1.4).
- **Goals:** (a) a classification / *disappearing* attack, where no correct-class box overlaps the target object; (b) a localization attack (horizontal box shift), where the best correct-class box has IoU < 0.5 (§4.2.1–4.2.2).
- **Per-image (instance-specific) perturbation:** several small rectangular regions with soft, feathered edges whose position, shape and texture are optimized. The perturbation is **additive** (image + texture⊙mask) and penalized for magnitude, so the patch pixels stay close to the original image ("texture-consistent"). It is not an opaque sticker.
- **Defender assumed:** a "detect-only" defense, namely a binary ResNet-18 classifier trained to tell adversarial images from clean ones (§4.1.5). **The attack is not optimized against this detector.** Low detectability comes only indirectly, from small area and small magnitude.

## Approach (high level)
The patch region is modelled as a union of a few boundary-smoothed rectangles, so their positions and sizes can be learned by gradient descent along with the patch content. The objective combines three terms: an attack loss on the detector, a penalty on total patch area, and a penalty on the perturbation's magnitude so the content stays consistent with the underlying image. The attack loss weights every candidate box on the target by its IoU with the target ("soft attack"), which stabilizes where the patches end up. Mask and texture are optimized alternately, and the area/texture penalties are increased gradually so each image ends up with the smallest patches that still work.

## Evaluation Setup
- **Detectors:** Faster R-CNN (R50-FPN), Mask R-CNN (R50-FPN), SSD (VGG16), YOLOv3 (Darknet-53), all via mmdetection at confidence threshold 0.3 (§4.1.2, §4.1.6).
- **Datasets:** 1,454 COCO-2017 train images with a large, unoccluded, correctly detected *person* target; 1,096 D2-City driving frames with a *car* target (§4.1.1).
- **Baselines:** DPatch, AdvPatch, RP2-Sticker, UPC-7P, plus two in-house fixed multi-rectangle variants (2-Rects-H, 4-Rects). Each baseline patch was grown until success, giving its minimum area (§4.1.4).
- **Patch detector (the defense):** ResNet-18 + FC binary classifier. On COCO: 500+500 train, 200×2 validation, 500×2 test. On D2-City: 400×2 / 200×2 / 400×2. A separate detector was trained per attack method (§4.1.5).
- **Metrics:** ASR under an area threshold (success = attack works and total patch area < threshold); MAR = mean patch-area / object-area ratio; LPIPS against the clean image; **ADA** = adversarial-detection accuracy of the patch detector on adversarial+clean pairs, where 50% is chance (§4.1.6).

## Reported Results
| Task / detector (source) | LDAP ASR (area thr) | LDAP MAR | LDAP LPIPS ×10⁻³ | LDAP ADA | Best baseline ADA (lowest) |
|---|---|---|---|---|---|
| COCO person disappearing, FRCN (Table 1) | 63.61% (10%) | 9.36% | 12.23 | 73.1% | 87.5% (AdvPatch) |
| COCO, MRCN (Table 1) | 60.93% (10%) | 9.70% | 15.12 | 71.1% | 88.9% (AdvPatch) |
| COCO, SSD (Table 1) | 63.06% (7%) | 6.39% | 9.33 | 76.6% | 78.4% (AdvPatch) |
| COCO, YOLOv3 (Table 1) | 63.75% (6%) | 5.61% | 8.98 | 62.5% | 75.0% (AdvPatch) |
| COCO person box-shift, YOLOv3 (Table 2) | 63.61% (9%) | 8.31% | 11.94 | 68.8% | 82.0% (AdvPatch) |
| D2-City car vanish, YOLOv3 (Table 3) | 63.50% (3%) | 2.81% | 6.70 | 65.1% | 84.8% (AdvPatch) |
| D2-City car lane-shift, YOLOv3 (Table 4) | 63.50% (12%) | 11.66% | 10.64 | 62.5% | 84.7% (AdvPatch) |

- **Baseline detectability:** the binary patch detector catches existing patches at roughly 75–98% accuracy (DPatch 94–98%; UPC-7P 85–93%) (Tables 1–4).
- **Fig. 8:** LDAP's ADA stays below the baselines at every patch-detector training-set size.
- **Ablations (Tables 9–10):** removing the region search or the texture constraint each raises ADA (e.g., FRCN COCO 73.4% → 81.8% / 85.3%). Small area *alone* (UPC-7P) does not give low detectability (§4.2.1 point iv).
- **Cost:** about 360–415 s per image on a TITAN Xp (Tables 5–6).
- **One-stage detectors needed less patch area than two-stage ones (§2.1.2, §4.2.1).** This is a vulnerability signal for YOLO-family models.
- **Caveat:** LDAP's ASRs cluster suspiciously tightly around 63–64% across many detector/dataset/threshold combinations (e.g., 63.61, 63.50, 63.75). The area thresholds look tuned per detector, so ASRs are not comparable across rows.

## Defenses Tested by the Authors
- **Binary adversarial-image classifier (ResNet-18), trained on that attack's examples. Non-adaptive:** the attack never sees the detector's gradients or outputs.
- **Outcome:** LDAP lowered detection accuracy from about 75–98% (baselines) to about 62.5–80%. That is **still above chance**, so the detector is degraded, not defeated.
- **Not tested:** no input transforms (JPEG, median, bit-depth), no localize-and-inpaint, no certified (ObjectSeeker/DetectorGuard/PatchCleanser) defenses, no adversarial training.

## Implications for Defense Evaluation
1. **Patch-*detection* defenses must be tested against low-saliency patches.** Our localization stages (SAC-style segmentation, AntiStyler / outlier and entropy cues, saliency → inpainting) are tuned on conspicuous, high-contrast patches. The benchmark should include a low-detectability attack class with several small (≈3–10% of object area), dispersed, feathered-edge patches whose magnitude is bounded relative to the underlying pixels. Report the defense's localization recall/IoU and end-to-end recovery against it.
2. **Several patches, not one.** LDAP's solutions spread across several separate regions (§4.2.1 iv). Defenses or certifications that assume **a single contiguous patch** (ObjectSeeker, PatchCleanser-style masking with one mask) should either be tested against multi-patch inputs or explicitly declare multi-patch as out of model.
3. **Additive, near-image textures sit between L2/L∞ and opaque patches.** Purifiers (DPC-UNet) and JPEG/median filters may handle these better or worse than opaque stickers, and that should be measured rather than assumed. Our benchmark should include both opaque replacement patches and bounded additive localized perturbations.
4. **Metric for detection defenses:** report ADA/AUROC at a fixed clean false-positive rate, broken down by patch area and LPIPS. Fig. 8 suggests also reporting how detector accuracy scales with the amount of attack-specific training data, plus **cross-attack generalization** (train the detector on AdvPatch, test on LDAP-like patches). The paper trains per attack, which flatters the detector.
5. **Adaptive attack:** LDAP evaded the detector only incidentally. A true adaptive evaluation of any patch detector in our lab should add the detector's score to the attack objective (end-to-end or via BPDA/EOT for non-differentiable stages) and report the resulting drop.
6. **Report class flips and box shifts, not only disappearance.** The localization attack (IoU < 0.5) degrades a detection without removing it, and pure "person missing" metrics would miss that.

## Relevance to YOLOv8/YOLO11/YOLO26
- YOLOv3 was the *easiest* target, with the smallest area thresholds and lowest ADA (Tables 1, 3, 4). Modern Ultralytics YOLOs are untested but share the one-stage dense-prediction design. White-box access is realistic because the weights are public.
- The COCO person-disappearing setting maps directly onto our YOLO person-detector benchmark.

## Open Questions
- Does LDAP evade *localization-based* patch defenses (segmentation/saliency) as well as the image-level classifier? This was untested.
- How do purifiers and simple transforms affect additive, low-magnitude localized perturbations?
- What does a detector-aware (adaptive) LDAP achieve against our pipeline?
- How does it transfer across detectors and physically? The method is digital and per-image, so physical relevance is limited.
- The repeated ~63.5% ASRs need explaining; the area-threshold choices are not justified.

## Evidence Confidence
pdf_verified. I read the full arXiv PDF (v1) on 2026-11-21. Table values were parsed from the extracted text column order (detector blocks in FRCN, MRCN, SSD, YOLOv3 order, matching the table header).

# Paper Review: ObjectSeeker — certified patch-hiding defense built from masked copies of the image

## Citation
- **Title:** ObjectSeeker: Certifiably Robust Object Detection against Patch Hiding Attacks via Patch-agnostic Masking
- **Authors:** Chong Xiang, Alexander Valtchanov, Saeed Mahloujifar, Prateek Mittal (Princeton)
- **Venue / Year:** IEEE S&P 2023 (arXiv v1 Feb 2022, v2 Dec 2022; v2 read)
- **arXiv:** 2202.01811
- **Code:** https://github.com/inspire-group/ObjectSeeker (YOLOR + mmdet/Swin entry points; checkpoints on Google Drive)

## Problem
- **Threat model:** patch **hiding** (the attacker wants the detector to miss the object, i.e. more false negatives). One patch with arbitrary pixel content. Shape, size and location are unknown to the defender. Multi-patch is only a proof-of-concept (§5, Table 4).
- **Location models:** far-patch (more than 10% of image H/W away from the object), close-patch, and over-patch (patch pixels inside the object box). Over-patch is the hardest and matches "patch anywhere" (§4.1).
- **Digital, white-box, fully adaptive attacker.** The guarantee holds for *any* attacker inside the threat model. Physical constraints (printability, lighting) are not modelled, so the certificate is over-conservative for physical attacks (§5).
- **Detectors:** YOLOR-S (one-stage) and Mask R-CNN with a Swin-S backbone (two-stage). The method itself is detector-agnostic.

## Method
- **Step 1, patch-agnostic masking (Alg. 1, MASKSET):** choose k evenly spaced vertical and k evenly spaced horizontal lines. For each line, mask one half of the image (left/right/upper/lower), giving **4k masked images**. Run the *vanilla, unmodified* detector on each one, keeping boxes with confidence ≥ γ_m ("masked boxes"). Also run it once on the full image with threshold γ_b ("base boxes"). For any single patch, some line misses it, so at least one mask removes the whole patch.
- **Step 2, secure box pruning (BOXPRUNE):**
  1. *Filter:* drop each masked box whose IoA with some base box is above β (IoA(b0,b1) = |b0∩b1|/|b0|, same class only).
  2. *Unionize:* cluster the remaining masked boxes with DBSCAN, using distance = 1 − max(IoA(b0,b1), IoA(b1,b0)), ε=0.1, min_samples=1 (App. A.3). Output the **union box** of each cluster.
  3. Final output = base boxes ∪ pruned masked boxes. The defense never raises alerts (FAR = 0).
- **Certification (Alg. 2):** for each object and each allowed patch region r, look at every mask that fully covers r. If any of those masked images yields a box with (|b_m|·β − |b_m \ b_gt|)/|b_gt| > T, the object is certified against r. It is certified overall if this holds for every r. Theorem 1 (with Lemmas 1–3) proves soundness against any adaptive attacker. My note: the masked-image detections are the same for every r, so they can be computed once and cached. Certification is then pure geometry.
- **Training:** none. It wraps any off-the-shelf detector (App. D).
- **Key hyperparameters (§4.1, App. A):** k=30 and β=0.6 by default. γ_m = max(a, γ_b + (1−γ_b)·b'), with (a, b') = (0.8, 0.8) for YOLOR-VOC, (0.7, 0.5) for YOLOR-COCO, (0.8, 0.5) for Swin-VOC and (0.9, 0.8) for Swin-COCO. The Greek symbols were garbled in the PDF text; the values are as printed. Gains in CertR are minimal for k > 30 (§4.3).
- **IoU variant (App. B, Alg. 3):** splits boxes into those that do and do not overlap a mask, and uses NMS-style IoU pruning on the non-overlapping ones. It certifies IoU ≥ 0.5 only against far-patch.

## Experimental Setup
- **Datasets:** PASCAL VOC (train 07+12 trainval, test 2007, 20 classes), COCO 2017 (val 5k, 80 classes), KITTI (App. E: 7481 images split 80/20; car/pedestrian/cyclist).
- **Metrics:** clean AP@0.5, and **Certified Recall** at a fixed clean recall: CertR@0.8 for VOC and KITTI, CertR@0.6 for COCO. CertR = fraction of ground-truth objects that Alg. 2 certifies.
- **Default threat model:** one square patch covering **1% of image pixels**, certification threshold T=0. Sweeps cover patch size 1–10% (and 1–100% for over-patch), aspect ratio 16:1 to 1:16, and T from 0 to 0.9.
- **Baseline:** DetectorGuard (CCS'21), run from its official code on the same detectors.
- **Attacks:** none run empirically. Robustness is only certified.

## Results (Table 2; "cls" = also certifies the class label)
| Detector / data | Clean AP50 vanilla → OS(cls) | CertR far / close / over, OS(cls) | DetectorGuard far / close / over |
|---|---|---|---|
| YOLOR / VOC | 94.3 → 92.9 | 58.9 / 46.7 / 18.0 | 32.7 / 25.1 / 12.0 (FAR 5.2%) |
| YOLOR / COCO | 70.3 → 69.3 | 41.5 / 28.8 / 15.5 | 13.7 / 8.0 / 3.0 (FAR 2.4%) |
| Swin / VOC | 93.9 → 92.6 | 68.0 / 55.2 / 22.5 | 31.2 / 23.0 / 10.4 |
| Swin / COCO | 69.6 → 68.9 | 34.9 / 24.8 / 11.7 | 11.4 / 6.8 / 2.4 |
- When the class label is not certified, CertR is a few points higher (e.g. YOLOR/COCO 44.6 / 31.8 / 18.1). Clean AP drops by about 1 point.
- **Patch size (Fig. 10):** over-patch CertR falls as the patch grows. Far- and close-patch barely change. Shape (Table 3): far/close are flat across aspect ratios; over-patch ranges from 16.8 to 21.3.
- **Two 0.5% patches (Table 4, 200 VOC images):** AP 94.4, CertR 51.7 / 24.6 / **5.1**.
- **Weak spot:** over-patch, which is exactly our setting (patch on the person). 47.2% of COCO objects are smaller than 1% of the image (App. A.2), so a 1% over-patch can cover them completely.
- **Independent check (APDE, ICCV'25, Table 3):** T-SEA attack on YOLOv3 with 1/2 patches: ObjectSeeker 69.16 / 68.91 person AP50 vs 32.20 / 29.83 undefended. On FRCNN: 71.45 / 71.03. NutNet, PAD and NAPGuard score higher empirically (≈ 81–87).

## Adaptive-Attack Evaluation
- **Yes, by proof rather than by attack.** The certification covers every attacker inside the threat model, including one with full knowledge of the defense (§2.3, Thm 1). No empirical BPDA/EOT attack is run, and none is needed inside the model.
- **Caveats:** the guarantee covers only the defined R (one patch of a fixed size, T=0 means "detect any sliver of the object", IoA rather than IoU). Larger patches, multiple patches and clothing-scale textures fall outside it. False-positive (appearing) attacks are not covered.

## Cost
- **(4k + 1) detector forward passes per image:** 121 at k=30, 41 at k=10. Fig. 9 shows ObjectSeeker beats DetectorGuard only above roughly 20× normalized overhead.
- **Wall clock on NVIDIA RTX A4000 (App. D, Fig. 16), k=10:** 1280px on 1 GPU = 770.6 ms. On 8 GPUs = 117.4 ms. 640px on 8 GPUs = **39.6 ms (≈25 fps)** with far-patch CertR 58.8 → 58.4. At 320px, CertR drops to 41.2.
- No extra models, no training. Embarrassingly parallel.

## Relevance to the Project
- **YOLOv8n / YOLO11n:** drop-in wrapper around `model.predict()`. Our universal patch sits on the person (over-patch), so expect modest certified recall. Empirical mAP50 under our existing patch should still recover a lot (APDE YOLOv3: 32 → 69 AP).
- **YOLO26n (NMS-free one2one head):** ObjectSeeker only needs final boxes, so the one2one head is no obstacle. It also sidesteps the gradient-masking question: the certificate needs no gradients. That makes it the cleanest "non-gradient" robustness number we can report for YOLO26.
- **Cite it for:** certified recall as a metric; the far/close/over-patch taxonomy; "patch-agnostic masking"; the claim that the guarantee holds against any adaptive attacker inside the threat model.

## Bad Triangle Plugin Fit
- **Kind:** detector-side wrapper (inference-time ensemble over masked inputs plus box post-processing). It is not a preprocess step: it outputs boxes, not an image.
- **Effort: M.** MASKSET and BOXPRUNE are about 150 lines (sklearn DBSCAN). Certification needs GT boxes plus a patch-location sweep over cached detections. The reference code `objseeker/defense.py` can be ported.
- **CPU ok? Partial.** No training and no weights beyond the YOLO model. Cost is 41–121 YOLO-n passes per image. **My estimate, not from the paper:** at a few hundred ms per YOLO-n CPU pass at 640, that is tens of seconds per image, or several hours for 282 images at k=30. Use k=10 and/or 320–416px, or Colab.
- **Needs:** our existing YOLO weights only. Optional: the ultralytics val pipeline needs a custom predictor that returns the pruned boxes. Clean AP needs a confidence sweep over γ_b.
- **vs our defenses:** jpeg/bit-depth/median/c_dog/DPC-UNet are differentiable or BPDA-able purifiers that EOT-PGD can attack. blind_patch_recover guesses where the patch is. ObjectSeeker is the only one with a formal guarantee. The price is 41–121× compute and weak over-patch numbers.

## Open Questions
- How large is certified recall for **COCO persons only** with patch sizes matching our attack (our patch is much bigger than 1% of the image)?
- Does union-box output hurt mAP50 at IoU 0.5? The paper's clean AP drop is about 1 point, but persons in crowds could merge into one union box.
- For an empirical attack on ObjectSeeker, what is the best adaptive loss: attack the base image plus every masked image whose mask does not cover the patch?

## Evidence Confidence
pdf_verified: full arXiv v2 read (§1–7 and Appendices A–E: Algorithms 1–3, Tables 2–7, Figs 9–11 and 16). Code README checked. Read 2026-11-19.

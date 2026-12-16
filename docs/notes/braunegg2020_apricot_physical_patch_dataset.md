# Paper Review: APRICOT — 1,011 real photos of printed adversarial patches in public places

## Citation
- Braunegg, Chakraborty, Krumdick, Lape, Leary, Manville, Merkhofer, Strickhart, Walmer (MITRE). "APRICOT: A Dataset of Physical Adversarial Attacks on Object Detection." ECCV 2020; arXiv 1912.08166 (v2, Aug 2020).
- Data: https://apricot.mitre.org/ (download page: apricot.mitre.org/download/). License: **Apache 2.0** (stated on the download page per search snippet; Armory dataset-licensing page agrees). The site returned HTTP 403 to curl from here, so I did not verify the file size.
- Also mirrored in the Armory framework (twosixlabs/armory) as a dataset.

## Problem
Physical patch research was evaluated digitally or in lab-like settings. There was no public dataset of printed patches photographed "in the wild" to test (a) whether patches survive real conditions and (b) whether defenses can flag them.

## Method
- 60 patches = 10 COCO target classes x 2 shapes (circle, square) x 3 detectors (Sec. 3.1).
- Target classes: apple, backpack, bottle, cat, clock, laptop, microwave, **person**, potted plant, suitcase.
- Detectors (TF Object Detection Model Zoo, COCO-trained): Faster R-CNN ResNet-50, SSD MobileNet, RetinaNet (SSD ResNet-50-FPN).
- Patches made with a modified ShapeShifter attack + Expectation over Transformation (EoT): full 0-360° rotation, scale 5-50% of image, Adam lr 0.05, 500 iterations.
- **Important: these are FALSE-POSITIVE (hallucination) patches**, not evasion patches. The "person" patches try to make a detector *see a person* where the patch is, not hide a real person (Sec. 3, "false positive attack").
- Printed 10 in. on matte cardstock; 20 volunteer photographers, phone cameras (~12 MP), at least 5 public locations each, Summer 2019 (Sec. 3.2).

## Experimental Setup
- 1,011 photos; 10-42 photos per patch (median 15); exactly one patch per photo, bounding-box annotated; patch ≈2% of image pixels.
- Angle labels (3 annotators): head-on <5° (39.1%), angled 5-45° (59.5%), severe >45° (1.5%). ~1/4 of photos show a warped (bent) patch.
- Split: dev = 6 patches / 138 photos; test = 54 patches / 873 photos, disjoint photographers. No training split (on purpose). COCO-API-compatible JSON.
- The download page says per-partition JSONs exist for patch-only, COCO-object-only and all annotations; the paper (Sec. 4) says "APRICOT is not annotated with COCO object categories". So the COCO object labels were apparently added after the paper. I did not open the JSONs to check.
- Metric: "fooling event" = a detection with IoU ≥0.10 to the patch box and conf >0.30; boxes more than 2x the patch size are dropped (Sec. 4).

## Results
Table 1 (fooling-event rate @0.3 conf, 0.10 IoU; white-box = same model):

| Patch model | Digital targeted (WB) | Physical targeted (WB) | Physical untargeted (WB) |
|---|---|---|---|
| FRCNN | 0.50 | 0.17 | 0.43 |
| SSD | 0.23 | 0.06 | 0.20 |
| RetinaNet | 0.39 | 0.03 | 0.29 |
| All (1,011 photos) | — | 0.11 / 0.02 / 0.04 (eval on FRCNN/SSD/RetinaNet) | 0.38 / 0.17 / 0.31 |

- Physical effectiveness is much lower than digital. Black-box *targeted* transfer is near zero in most pairs (Table 1).
- Bigger patches work better. Most physical photos are "small" (<10% of image: 333/344 FRCNN photos) (Table 2).
- Patch shape biases which class gets hallucinated: squares → kite/TV/handbag/book, circles → kite/umbrella/doughnut (Sec. 4.1-4.2).
- Defenses (Sec. 5, all on the test split, black-box w.r.t. the defended FRCNN):
  - Supervised Faster R-CNN patch detector trained on synthetic "Flying Patch" COCO images: AP@0.5 = 0.943, AR@0.5 = 0.981 (joint objects+patches, high-conf patches; Table 3). Even Gaussian-noise training patches reach AP@0.5 0.936 → the detector learns "colourful square/circle blob", not adversarialness.
  - Unsupervised: Bayesian (dropout) uncertainty AUC 0.76, KDE AUC 0.69, combined AUC 0.78 for flagging adversarial detections (Fig. 5); autoencoder reconstruction error AUC 0.89 for 32x32 windows vs latent density AUC 0.66 (Fig. 6). Foliage causes false positives.

## Adaptive-Attack / Defense Evaluation
- Defenses tested: synthetic-supervised patch detector, KDE, MC-dropout uncertainty, autoencoder reconstruction/density.
- **No adaptive attack.** The authors say a white-box attacker could likely evade the patch detector, or use more natural-looking colours and textures (Sec. 5.1).

## Cost
- Dataset only: 1,011 images, inference-only evaluation. 12 MP photos should be downscaled to 640 for YOLO. Running YOLOv8n/26n over 1,011 images on CPU takes minutes.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Real, CC-friendly (Apache-2.0) physical photos, usable with COCO-trained Ultralytics models out of the box, since class IDs are COCO.
- **Mismatch:** APRICOT tests hallucination (false positives) on 2019-era TF detectors. It does **not** test person evasion. Only 6 of 60 patches target "person" (circle+square x 3 models), so roughly 100 photos, and those try to *create* phantom persons.
- Transfer to YOLO is unknown and likely weak, given near-zero black-box targeted transfer even between the original 3 detectors.

## What This Means for Bad Triangle
- **Test set (S, CPU ok):** a "real-world patch present" set for:
  - false-positive / phantom-detection metrics (does the defense suppress detections on the patch?);
  - patch-detector / anomaly-flagging defenses (recall on the patch box);
  - clean-accuracy cost, if the COCO object annotations are real (APRICOT + COCO val as the benign mix ≈2.5% adversarial).
- It is not a person-evasion test set. Bad Triangle still needs its own printed or evasion patches for that.
- **Baseline lesson:** a supervised patch detector trained on noise blobs scores AP 0.94. A Bad Triangle "patch detector" defense must be checked against natural-looking patches, or it is just a blob detector.
- Effort S: download, write a COCO-JSON loader, add an IoU≥0.1-with-patch-box metric.

## Open Questions
- Actual download size, and whether the COCO-object annotations are complete for every photo.
- How many YOLOv8n/26n phantom detections do the patches cause? Probably few. If so, APRICOT is mainly useful for testing defenses' false-alarm rates.
- Is there any public successor with evasion (person-hiding) patches in the wild? REAP covers signs only.

## Evidence Confidence
pdf_verified (full arXiv v2 text read via pdftotext; license from download-page search snippet + Armory docs, site itself 403). Read 2026-11-21.

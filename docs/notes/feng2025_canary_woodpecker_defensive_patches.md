# Paper Review: Fight Fire with Fire (Canary & Woodpecker) — detecting patch attacks by injecting randomized defensive patches

## Citation
- **Title:** Fight Fire with Fire: Combating Adversarial Patch Attacks using Pattern-randomized Defensive Patches
- **Authors:** Jianan Feng, Jiachun Li, Changqing Miao, Jianjun Huang, Wei You, Wenchang Shi, Bin Liang (Renmin University of China)
- **Venue / Year:** IEEE S&P 2025
- **arXiv / DOI:** arXiv 2311.06122. I read v2 (8 Nov 2024), the S&P version, which includes the PC meta-review. DOI 10.1109/SP61157.2025.00006.
- **Code:** https://github.com/1j4j1230/Fight_Fire_with_Fire. It has per-detector scripts (FSRCNN/YOLOv2/YOLOv4/YOLOR/**YOLOv8**_Combiner.py), a vendored `ultralytics/` folder, and `trained_dfpatches/` for each detector including YOLOv8. Detector weights are on Google Drive. Tested with PyTorch 1.12.1 (README).

## Problem
- **Threat:** patch *hiding* attacks (AdvPatch/Thys, TC-EGA) and *misclassification* attacks (Naturalistic, UPC). Person is the main target class; car, bicycle, dog and train appear in §4.4.
- **Digital and physical:** digital on VOC07, COCO and INRIA, plus a self-collected physical set (1,960 adversarial and 1,960 benign photos, 14 situations; App. A).
- **Defender's knowledge:** the defender knows only one attack (AdvPatch, or TC-EGA for Faster R-CNN). The other attacks are "unknown".
- **Attacker's knowledge:** for the adaptive evaluation the attacker has full knowledge, including every pre-generated canary and woodpecker (§2.3).
- **Output:** this is **attack detection** (a binary alarm per image), not patch removal. For images it flags benign, the system returns the original O(x).
- **Detectors:** YOLOv2, YOLOv4 (Scaled), YOLOR, **YOLOv8** (Ultralytics; model size not stated in the parts I read), and Faster R-CNN.

## Method
1. **Candidate boxes.** Run O(x) and collect person boxes whose class or objectness score lies between the candidate threshold τ and the detection threshold. These are boxes that were "suppressed but not erased". τ = 0.05 for YOLO detectors (YOLOv8 uses class score with a 0.25 detection cutoff) and 0.075 for Faster R-CNN, from a pilot study (Tab. 2). Overlapping candidates are merged. If there are no candidate boxes, the image is benign and no further passes run.
2. **Canary** (a fragile probe). Start from an image of a rare class (zebra, giraffe, elephant…) and optimize it so it is detected in benign images but **missed** when an adversarial patch is present.
   - Loss: `L = λc·L_benign − L_adv` (Eq. 1–3), using objectness, class and box losses. For YOLOv8 the objectness term is dropped.
   - λc = 2.0; at most 50 epochs.
   - It is placed at a fixed offset from each candidate box: centre, or ±30 px up/down/left/right.
3. **Woodpecker** (a repair patch). Start from random noise and optimize it so persons that were detectable in the benign image are detected again in the adversarial image with the woodpecker added.
   - Loss: `L = λw·L_benign + L_adv` (Eq. 4–6), with λw = 1.0.
   - Pseudo ground truth comes from detections on the benign image.
   - **Flags an attack** if a new person appears in O(x+w).
4. **Deployment modes.**
   - Mode #1: canary only.
   - Mode #2: woodpecker only.
   - Mode #3: canary first, then woodpecker if the canary survives.
5. **Randomization.** Pre-train n positions × m patch contents and pick one at random per query, in the spirit of ASLR / stack canaries.
6. **Sizes** (from Tab. 3): YOLOv8 canary and woodpecker are 80×80. YOLOv2 and YOLOv4 use 60×60. Faster R-CNN uses 120×120. YOLOR uses 120 (canary) and 140 (woodpecker).
7. **Training data** (Tab. 1): YOLOv8 used 120 adversarial training images (plus matching benign images) and 100 validation images from VOC07, attacked with AdvPatch.

## Experimental Setup
- **Test set:** 6,800 digital and 1,960 physical adversarial samples, with 6,071 distinct benign counterparts (§4.3).
- **Patch generation:** 19 attack × detector combinations, with patches trained on INRIA-train.
- **Metrics:** F1 for detecting attacks, and false-positive rate on benign images. No mAP is reported.
- **Baselines:** LGS, UDF, DetectorGuard, ObjectSeeker, SAC (retrained on AdvPatch/TC-EGA), and PercepGuard (§4.6).
- **Effectiveness runs:** a fixed zebra canary at the centre position.
- **Hardware:** one RTX 3090, PyTorch 1.12.

## Results
| Setting (Tab. 4/5/9) | Mode #1 | Mode #2 | Mode #3 |
|---|---|---|---|
| YOLOv8, AdvPatch (known), F1 | 0.974 | 0.885 | 0.971 (SAC 0.996) |
| YOLOv8, TC-EGA (unknown), F1 | 0.807 | 0.811 | 0.900 |
| YOLOv8, Naturalistic (unknown), F1 | 0.871 | 0.850 | 0.911 |
| YOLOv8, UPC (unknown), F1 | 0.936 | 0.886 | 0.950 |
| All 8,760 adversarial samples, F1 | 0.948 | 0.885 | 0.964 (ObjectSeeker 0.807, SAC 0.445) |
| FPR over 6,071 benign images | 4.9% | 1.4% | 5.5% |

- These per-row values were read from a PDF table whose text extraction scrambled the columns. Totals and the YOLOv8 rows agree with the prose (e.g. "SAC outperformed … AdvPatch/YOLOv8"). Re-check against the PDF before quoting individual cells.
- **Other results:**
  - Sample-specific AdvPatch on YOLOv8: F1 1.000 (Mode #3, 100 samples, Tab. 7).
  - Other target classes with YOLOv8 (car/bicycle/dog/train): Mode #3 total F1 0.893 (Tab. 6).
  - 3–8 patches per image: 149/150 detected (§5).
- **Weak spots:**
  - Mode #2 struggles on hard targets.
  - Canaries give false positives on cluttered backgrounds (App. B).
  - Transfer of person canaries to bicycles drops F1 from 0.920 to 0.786.
  - Results are parameter-sensitive (§5, "Adaptive Parameters").

## Adaptive-Attack Evaluation
- **Yes** (§4.8, Tab. 9). The setup is YOLOv8 with 488 images (VOC07, COCO, INRIA and physical).
- **Attack:** AdvPatch with EOT, adding the translation transforms that AdvPatch lacked. It uses defense-aware losses:
  - against the canary, `L_ac = Σ_{c∈C}[L_AdvPatch + L_adv(c)]` (Eq. 8), i.e. hide the person while keeping every equipped canary detectable;
  - against the woodpecker, `L_aw = Σ_{w∈W} L_AdvPatch(x + ap + w)` (Eq. 9).
- **Images bypassed, out of 488:**
  - Dep #1 (a single fixed canary): 338
  - Dep #3 (a single fixed woodpecker): 228
  - **Dep #2 (canary placed left or right × 3 objects): 0**
  - **Dep #4 (woodpecker placed left or right): 0**
  - UDF baseline: 357 (73.2%)
- **Attacker compute:** 906 GPU-hours for Dep #2 and 434 h for Dep #4.
- **Unseen attack:** an adaptive Naturalistic attack (200 samples) also got 0 bypasses on Dep #2 and Dep #4.
- **Candidate-box evasion (§4.9):** pushing the class score below τ requires the patch to grow from 0.218 to 1.050 of the object area (3.82×; 40 samples).
- **Caveats:**
  - Iteration counts and step sizes for the adaptive attack are not reported. Zero bypasses against just 6 patterns is a strong claim that we should reproduce.
  - The attack target is "bypass detection". There is no evaluation of an attacker who accepts partial success, or of black-box query attacks on the randomized deployment.

## Cost
- About 0.1 s or less per image. YOLOv8 rows in Tab. 8 are roughly 70–80 ms on an RTX 3090. Benign images without candidate boxes skip the extra passes.
- At most 3 detector forward passes.
- No detector retraining is needed. A one-off optimization is needed per detector, per class, per position and per content (≤50 epochs on about 120 adversarial plus benign images).
- GPU is not strictly required at inference. Patch training on CPU is untested by the authors.

## Relevance to the Project
- **YOLOv8:** directly supported, with code and trained patches in the repo. Our universal patch (20→2 persons) is AdvPatch-like, the in-distribution case where they report F1 ≈ 0.97. Testable on CPU.
- **YOLO11:** not tested. The YOLOv8 scripts should port because the head and score semantics are similar (no objectness term), but the canary and woodpecker need retraining.
- **YOLO26:** not tested. This is interesting: the defense relies on *residual low-score boxes* (≥0.05) around hidden persons. YOLO26's one2one NMS-free head may emit far fewer low-score duplicates. That is worth measuring and could be a novel finding either way.
- **Cite for:** the clearest example in our set of a defense evaluated with a defense-aware EOT loss over the full randomization set. Also: randomization helps against adaptive attacks (Dep #1 vs Dep #2), and "residual-evidence" detection (candidate boxes).

## Bad Triangle Plugin Fit
- **Kind:** detector-side wrapper or **attack-detection** plugin that outputs an alarm. Our mAP50 pipeline can't score it directly. It needs a new metric path: image-level TPR/FPR/F1 on clean vs patched copies of the 282 images.
- **Optional recover variant:** output O(x+w) when the alarm fires. This is not evaluated in the paper and would be our own extension.
- **Effort:** M. Port YOLOv8_Combiner logic into a plugin, retrain the canary and woodpecker for YOLOv8n, YOLO11n and YOLO26n against our own patch, and add the detection metric.
- **CPU:** yes for inference (3 passes of a nano model). Training 80×80 patches on about 240 images with a nano model should fit on CPU or Colab; it was optimized on GPU in the paper.
- **Needs:** repo code (check the license), our attacked training split (separate from eval), and COCO images of rare canary classes.
- **Adaptive eval plan:** replicate Eq. 8/9 with our `eot_pgd`, summing over the deployed canary and woodpecker set. Add a candidate-suppression term (Eq. 11) and report bypass rate against patch area.
- **Compared with our defenses:** orthogonal to all current preprocess and recover plugins (none detects attacks). It complements them rather than competing.

## Open Questions
- Which YOLOv8 size was used? Do canaries trained on YOLOv8n transfer?
- Does YOLO26's NMS-free head leave candidate boxes ≥0.05 under our patch?
- Would an attacker with a larger compute budget, or one adding position/content EOT beyond the 6 deployed patterns, break Dep #2?
- How many canary and woodpecker variants are needed before the false-positive rate grows?

## Evidence Confidence
pdf_verified. I read the full text of arXiv v2 (§1–7, App. A–D, Tables 1–10), inspected the repo README and file listing, and noted that the table text extraction was partly scrambled (see the note under Results). Date read: 2026-11-19.

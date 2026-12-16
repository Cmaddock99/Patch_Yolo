# Paper Review: NutNet — tiny block autoencoder flags patches as out-of-distribution, then masks them

## Citation
- Title: I Don't Know You, But I Can Catch You: Real-Time Defense against Diverse Adversarial Patches for Object Detectors
- Authors: Zijin Lin, Yue Zhao, Kai Chen, Jinwen He (IIE, CAS / UCAS)
- Venue/year: ACM CCS 2024 (doi 10.1145/3658644.3670317)
- ID: arXiv 2406.10285 (v2, includes appendix)
- Code: https://github.com/0502tonylin/NutNet (README read: AE training notebook, pretrained AE weights, eval notebooks, wrapped baselines for LGS, ObjectSeeker and SAC; detectors are YOLOv2-v4 style wrappers at 416 px). Demos: https://sites.google.com/view/nutnet

## Problem
- Threat model (Sec 3.1): white-box attacker on the detector. The attacker can choose hiding (HA, targeted or untargeted) or appearing (AA), and the patch size, shape, position and number. The attacker "might be aware of" the defense (adaptive attack). The defender does not know whether an input is attacked.
- Detectors: YOLOv2, YOLOv3, YOLOv4, SSD (VOC), Faster R-CNN (R50), DETR (R50). No YOLOv5 or later, no anchor-free or NMS-free YOLO.

## Method (enough to reimplement)
- **NutNet = a ~5k-parameter conv autoencoder** (3 conv + 3 transposed-conv layers) that runs on small non-overlapping blocks (Sec 4.1; the "5k" figure is from the arXiv HTML).
- **Image-splitting:** the 416x416 input is cut into 32x32 blocks of 13x13 px. The 26 and 52 px variants are AE16/AE8 in the code. Rationale: the smallest effective patch is about 1/30 of image height, so a block roughly the size of a patch makes its blocks clearly out-of-distribution.
- **Destructive training** (Eq. 1-2): train on clean random crops from an "open dataset". Paste scaled and stretched N(0,1) noise blocks onto clean blocks. The loss reconstructs the clean blocks and forces the AE output on noised blocks toward zero-mean, unit-variance noise (mean and variance terms), which removes the identity shortcut. Uniform noise worked about as well (Sec 6). No adversarial patches are seen in training.
- **DualMask** (Sec 4.2): M1 = blocks whose mean reconstruction error > tau1 (code: 0.2). M2 = pixels whose channel-summed |x - AE(x)| > tau2 (code: 0.25). Final mask = M1 * M2, filled with grey. Then the original detector runs on the masked image.
- An alarm comes for free (any M1 block over threshold = "patch present"), but the paper scores restoration, not alarms.
- Optional PICNet inpainting of the masked area (Sec 6, Table 12).

## Experimental Setup
- Targeted HA: INRIA person, patches from AdvPatch(a-d) (Thys), AdvT-shirt, AdvCloak, NaturalPatch, AdvTexture. Patch height is 0.2-0.25 x the bbox diagonal (App B.2).
- Untargeted HA: COCO2014 val (40,504 images), PAPatch (Lee & Kolter) in the image corner.
- AA: 1,000 KITTI crops with YOLOv2-generated stop-sign and person patches.
- Physical: printed 40 cm patches (50 cm for natural ones), more than 40 s of 30 FPS video each. APRICOT (873 images) checked qualitatively (App C.1).
- Baselines: SAC, Jedi, LGS, ObjectSeeker (OS). Adversarial training in App B.1.
- Hardware for FPS: not reported in the text I read.

## Results
| Setting (source) | No defense | NutNet | Best baseline |
|---|---|---|---|
| INRIA YOLOv2 AdvPatch(a) AP50 (Tab 1) | 0.310 / 0.218 | 0.780 / 0.786 | LGS 0.546 / Jedi 0.517 |
| INRIA YOLOv3 AdvPatch AP50 (Tab 1) | 0.206 / 0.341 | 0.837 / 0.823 | LGS 0.733 (transf.) |
| COCO YOLOv3 PAPatch mAP50 (Tab 2) | 0.299 | 0.438 | Jedi 0.395 |
| COCO YOLOv4 PAPatch mAP50 (Tab 2) | 0.425 | 0.440 | OS 0.482 |
| KITTI AA YOLOv2 stop-sign AP50, lower is better (Tab 3) | 0.900 | 0.041 | Jedi 0.861 |
| Clean AP50 YOLOv2 INRIA (Tab 1) | 0.847 | 0.868 | n/a |
| Physical success rate, AdvPatch(a) YOLOv2 (Tab 7) | 83.0% | 0.7% | n/a |
| Mask overlap with GT, transformed AdvPatch (Sec 5.3) | n/a | 0.97 | SAC 0.53, Jedi 0.39 |
| Overhead (Sec 5.4, Fig 5) | n/a | +8.6% time | LGS +5.5%, SAC about -50% FPS, OS about seconds per image |

- Two values per cell in Tab 1 are without/with patch transformations.
- Patch size sweep (Tab 4): NutNet tracks the "grey patch of the same size" upper bound within about 2-3 AP. At size 0.4 it reaches 0.344, against a grey-patch bound of 0.334-ish. So large patches still hurt through occlusion alone.
- Thresholds (Tab 10): larger tau raises clean AP and HA AP but weakens AA defense, a clear FPR/FNR trade-off.
- Alarm metrics: **no TPR/FPR/AUC reported**. Evaluation is restoration AP plus mask overlap plus physical success rate. The paper does both: it localises and restores detections.

## Adaptive-Attack Evaluation
- Yes, partially (Sec 5.3, Tab 5): EOT patch loss + lambda * reconstruction loss through the AE. They state the DualMask is non-differentiable and only optimise the AE reconstruction error. There is no BPDA or straight-through estimate of the mask and no attempt at a smooth, low-frequency patch.
- With large lambda (>1), the patch evades more but loses attack power: YOLOv2/v3/v4 AP50 is 0.780/0.630/0.660 without defense. With small lambda (<1) the patch still attacks (0.520/0.429/0.456) but NutNet restores it to 0.786/0.769/0.852.
- Fig 3: the gradients of the attack loss and the evasion loss have a consistently negative inner product. They read this as a fundamental conflict.
- SAC under the same adaptive attack falls to 0.437 AP50.
- Caveats: lambda is described only as large/small. There is no attack-iteration budget and no AutoAttack-style ensemble. The threshold logic stays un-attacked except through reconstruction error. Patches with naturally low reconstruction error (smooth, natural-colour) are the obvious next test. NaturalPatch is already NutNet's weakest case (Tab 1: 0.708 / 0.649).

## Cost
- Inference: about 5k-parameter AE on 1,024 tiny blocks, +8.6% time (Fig 5). Inpainting brings FPS down to about 43% of the no-inpainting speed for +4.25 AP50 (Tab 12).
- Training: clean crops + noise only, no patches needed. The training compute and GPU are not reported, but the model is tiny.

## Relevance to the Project
- Probably the best "cheap, patch-agnostic" fit for Colin's setup. It needs no attack knowledge and runs on CPU, and the blocking is tied to the input size. YOLOv8/YOLO11/YOLO26 run at 640 px, so the blocks would be 20 px (640/32) or retuned blocks.
- Directly comparable to the lab's blind patch-recover. NutNet could become the mask source for the existing inpainting pipeline (their Tab 12 shows inpainting adds about 4 AP).
- Colin's universal patch is high-contrast and printed-style, the case NutNet is designed for. The real test is the adaptive attacker Colin is already building: add the AE reconstruction loss (+ BPDA through the threshold) to the EOT-PGD loss and see whether the "gradient conflict" holds on YOLOv8n.
- Untested on modern YOLO and on NMS-free heads. Its gains on COCO (Tab 2) are much smaller than on INRIA, the same pattern as Colin's COCO results.

## Bad Triangle Plugin Fit
- Kind: patch-removal (mask) preprocess with a built-in alarm (count of flagged blocks).
- Effort: S-M. The official code exists. Port the AE + DualMask (about 50 lines), then retrain the AE at 640 px or resize. Training is light enough for CPU or a short Colab run.
- CPU ok? Yes (5k params).
- Needs: clean COCO/person crops for training, threshold sweep (tau1, tau2) on clean data to fix the FPR, and an adaptive-attack hook (reconstruction-loss term + BPDA for the mask).

## Open Questions
- Which "open dataset" and how many crops were used for AE training (not clear in the text I read; check the repo notebook).
- Behaviour against smooth or low-frequency, naturalistic or camouflage patches, and against BPDA through the mask.
- Clean-image false-mask rate (pixel FPR) is not reported. Only clean AP is given.
- Does it hold on 640-px YOLOv8/YOLO26 with person-overlapping patches at 25% of person height?

## Evidence Confidence
pdf_verified (full arXiv v2 incl. appendix via pdftotext; parameter count from the arXiv HTML; thresholds from the repo README), read 2026-11-21.

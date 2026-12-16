# Paper Review: KDAT (Levi et al. 2025) — self-distillation fine-tuning: a frozen copy of the detector teaches the patched-image student to match its clean-image features

## Citation
- Title: KDAT: Inherent Adversarial Robustness via Knowledge Distillation with Adversarial Tuning for Object Detection Models
- Authors: Yarin Yerushalmi Levi, Edita Grolman, Idan Yankelev, Amit Giloni, Omer Hofman, Toshiya Shimizu, Asaf Shabtai, Yuval Elovici (Ben-Gurion University; Fujitsu)
- Venue/year: AAAI 2025 (Proc. AAAI 39(5), pp. 4598-4606)
- DOI: 10.1609/aaai.v39i5.32485. No arXiv version found (arXiv API title search for "KDAT" returned nothing). Full text is the AAAI OJS PDF.
- Code: https://github.com/Yarinyl/KDAT (PyTorch, ART 1.15.1). Checkpoints for Faster R-CNN and DETR are on Google Drive (README).

## Problem
- Threat model: adversarial patches placed on the image:
  - DPatch, Google adversarial patch (Brown), Masked-PGD (from the ART library).
  - Pre-made natural patches (Hu et al. 2021), printable patches (Thys et al. 2019 "OBJ / Upper / CLS / CLS DET"), T-SEA.
  - Physical printed DPatch (Superstore dataset).
- Patches were generated against the UNDEFENDED model. Only examples that fooled the undefended model were kept. So the main evaluation is a transfer / non-adaptive setting.
- Detectors: torchvision Faster R-CNN (COCO-pretrained) and the original DETR. No YOLO.

## Method
- Two copies of the pretrained detector: a frozen teacher that sees clean images, and a student that is fine-tuned.
- Offline data generation: for each clean training image, precompute a set of adversarial versions (about 300 universal patches per attack per split; squares and circles; sizes 50-300 px).
- Each batch, the student sees the clean image plus a random subset of n of its adversarial versions.
- Loss (Eq 7) = a1*L_OD + a2*L_FM + a3*L_CLS + a4*L_FA. Each term is weighted B on the clean branch and A on the adversarial branch:
  - L_OD (Eq 2): the model's normal detection loss vs ground truth on the clean and patched inputs. This is the only term that uses labels.
  - L_FM (Eq 3): p-norm between student and teacher "enhanced feature maps" (DETR encoder output; RPN-level features for Faster R-CNN). The teacher target for the patched image is the image with the patch area MASKED BLACK, so the student learns to ignore the patch rather than imagine what is behind it.
  - L_CLS (Eq 4): p-norm between class-probability vectors of pre-NMS predictions matched by IoU ("probability vectors over areas").
  - L_FA (Eq 5/6), architecture-specific: RPN objectness matching for two-stage detectors; decoder-embedding matching for DETR.
- Self-guiding (Sec 3.6): if the student's clean loss falls below the teacher's, use the student's own clean features as the target.
- Training: AdamW wd 1e-4, StepLR, lr 1e-6 for the backbone and 1e-5 for the rest. 30 epochs (DETR) on one RTX 4090.
- Only 200 training images for COCO and INRIA (80 pairs for Superstore). Hyperparameters were picked on a validation split.

## Experimental Setup
- COCO:
  - Train on DPatch only. Test on DPatch plus "unseen" Google patch and M-PGD.
  - val2017 split 1:2 into validation and test.
- INRIA (614 train / 288 test): P1-P3 seen in training; P4-P6, printable patches and T-SEA test-only.
- Superstore: physical, 1,600 images (80 attacked) train / 600 (30 attacked) test.
- Metric: mAP@0.5 (COCO API) plus inference time.
- Baselines: undefended, PGD-AT, LGS, Grad-Defense, AD-YOLO, SAC, ObjectSeeker, PAD.

## Results
Numbers below come from the PDF text layer. Table rows were misaligned and I re-aligned them, checking each by recomputing the "Mean" columns. They all match.

| Setting (source) | Benign mAP50 | Patched mAP50 |
|---|---|---|
| COCO DETR undefended, DPatch / Google / M-PGD (Table 1) | 0.589 / 0.548 / 0.534 | 0.352 / 0.310 / 0.327 |
| COCO DETR KDAT, DPatch / Google / M-PGD (Table 1) | 0.613 / 0.579 / 0.559 | 0.501 / 0.435 / 0.435 |
| COCO DETR PGD-AT, DPatch (Table 1) | 0.579 | 0.470 |
| COCO FRCNN undefended, DPatch / Google / M-PGD (Table 1) | 0.483 / 0.519 / 0.496 | 0.229 / 0.164 / 0.223 |
| COCO FRCNN KDAT, DPatch / Google / M-PGD (Table 1) | 0.506 / 0.501 / 0.520 | 0.344 / 0.316 / 0.343 |
| COCO FRCNN PAD, DPatch (Table 1; 42.8 s/img) | 0.420 | 0.359 |
| INRIA FRCNN undefended vs KDAT, benign / P1 / CLS-DET (Table 2) | 0.951 vs 0.961 | 0.544->0.916 / 0.425->0.895 |
| Superstore physical FRCNN undefended vs KDAT (Table 4) | 0.969 vs 0.956 | 0.568 vs 0.788 |
| DETR ablation, average over 3 attacks: undefended / full KDAT / w/o FA (Table 3) | 0.557 / 0.584 / 0.571 | 0.330 / 0.457 / 0.452 |

- Inference time is unchanged: 34.37 ms (DETR) and 43.14 ms (FRCNN). PAD and ObjectSeeker are 100-1000x slower.
- The ablation shows each loss term adds only about 0.5-1.5 points. Most of the gain is already there without any single term.
- Supplementary results (T-SEA, multi-attack training, SAC+KDAT combination about +10%) are in the supplement, which I did NOT read.

## Adaptive-Attack Evaluation
- Weak.
- Main results use patches crafted against the UNDEFENDED model (transfer setting).
- Adaptive test (Sec 4.2): on 100 COCO images, a per-image 75x75 M-PGD patch was optimized against each model until it succeeded. The defended model needed only 8-10% more iterations (FRCNN 324.83 -> 350.52, DETR 383.5 -> 425.5).
- In other words, a white-box attacker who knows the defense still breaks it essentially every time. The authors admit KDAT is "susceptible to adversarial and adaptive attacks".
- No universal-patch adaptive attack, no EOT.

## Cost
- Training: a short fine-tune (200 images, 30 epochs, one RTX 4090), plus precomputing about 300 patches per attack. Wall-clock time is not reported in the main paper.
- Each step needs a teacher forward pass plus student forward passes on 1+n images, so roughly 2-4x a normal fine-tune step on a tiny dataset.
- Inference overhead: none.

## Relevance to the Project
- Gives a clean-accuracy-preserving fine-tune recipe that could sit on top of PBCAT for YOLOv8n. The masked-teacher feature-matching idea (teacher sees the black-masked patch area) is a cheap and interesting extra loss.
- Evidence of real robustness is weak: the gains are mostly against transferred, pre-computed patches, and adaptive white-box attackers break it at ~1.1x cost.
- For our project:
  - Our universal patch attack, re-optimized against the defended model, would likely still succeed.
  - The Bad Triangle adaptive attacker should be the main evaluation, not transfer.
- Offers nothing on YOLO26 or architecture-dependent robustness. Its FA loss would have to be redesigned for YOLO heads; for an NMS-free one2one head the analog would be matching one2one outputs.

## Bad Triangle Plugin Fit
- Plugin kind: model-hardening (fine-tune recipe that outputs a new weights file the lab loads like any model).
- Effort: M. Re-implement in ultralytics:
  - teacher/student copies;
  - neck-output (P3-P5) feature L2 against the masked-teacher target;
  - IoU-matched class-score L2 on raw pre-NMS predictions;
  - the DETR/RPN-specific FA term has to be dropped or replaced.
- CPU ok? Inference yes (unchanged model). Fine-tuning on 200 images at 640 with YOLOv8n might be barely possible on CPU (hours). Colab is preferred.
- Needs: a precomputed patch bank. We can reuse our existing universal patches plus EOT-PGD patches.
- Colab feasibility (my estimate): highly feasible. 200-2,000 images, teacher+student YOLOv8n, 30 epochs takes well under 1 h on a T4.

## Open Questions
- Does KDAT add anything over plain patch adversarial fine-tuning (PBCAT) once the attacker is adaptive?
- Would recomputing patches online against the student (instead of a fixed bank) fix the adaptive weakness? That would essentially become MAT/PBCAT plus distillation.
- Do the results scale beyond 200 tuning images?

## Evidence Confidence
pdf_verified (AAAI OJS PDF main paper read in full; supplementary material not read), read 2026-11-21.
- INRIA per-patch numbers were re-aligned from a scrambled text layer. Treat them as ±1 cell uncertain, though they are consistent with the "8 of 10 best" claim.

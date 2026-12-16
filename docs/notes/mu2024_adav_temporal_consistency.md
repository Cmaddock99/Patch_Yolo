# Paper Review: ADAV — temporal-consistency alarm + saliency masking against vanishing patches on video

## Citation
- Title: A Real-Time Defense Against Object Vanishing Adversarial Patch Attacks for Object Detection in Autonomous Vehicles
- Authors: Jaden Mu (East Chapel Hill High School; single author)
- Venue/year: arXiv preprint, Dec 2024 (no peer-reviewed venue stated in the PDF)
- ID: arXiv 2412.06215 (v1)
- Code: none found (no repo linked in the paper)

## Problem
- Threat: universal object-vanishing patch (maximise YOLO confidence loss so every box falls under threshold), pasted digitally on video frames; patch moves and rescales over time.
- Detector: YOLOv5s trained from scratch on BDD100K (Sec 4.2, 0.47 mAP). Single detector, single attack.
- Setting: video only. The defense assumes a clean reference frame 0.5 s earlier.

## Method (enough to reimplement)
Two stages (Sec 3, Fig 2):
1. **Alarm (temporal consistency).** Keep a "Cleaned Output Queue" of raw YOLO outputs for the last 0.5 s (first 0.5 s of video assumed clean, or cleaned with LGS). For the target frame, compute MSE between the raw model output (all 25,200 candidate boxes, before NMS) and the output of the frame 0.5 s earlier. If MSE > k, raise an alarm. Reported output-MSE stats: attacked pair mean 46.9 (sd 4.7) vs clean pair mean 25.5 (sd 6.2) (Sec 3.2).
2. **Localise + mask (only if alarm).** Guided backprop of that MSE w.r.t. input pixels gives a saliency map. Sum it with a 20x20 box filter, stride 5 ("suspicion score"). Threshold per image: n = median + alpha * IQR of the suspicion scores. Every window above n gets filled with a neutral colour, then the detector runs again. The cleaned output goes back into the queue (Sec 3.3-3.4).
- Tuning: k and alpha picked together by grid search (100 samples) that minimises (best adv mAP - adv mAP) + (best clean mAP - clean mAP), i.e. adversarial and clean performance weighted equally (Sec 3.5, Fig 3). The final k and alpha values are not reported.

## Experimental Setup
- Data: BDD100K. Eval set of 100 random videos, kept clean plus 100 synthetic attacked copies = 200 videos, 240,000 frames, 133 min (Sec 4.5).
- Attack: method of Pavlitskaya et al. 2022 (suppress-with-a-patch): EOT over position and scale, Adam lr 0.1, 200x200 patch = 9.8% of the image (Sec 4.3). In the videos the patch appears at a random time 1-10 s in, follows a random walk, scale is a sinusoid between 0.2 and 2 (Sec 4.4).
- Baselines: LGS, JPEG (quality 20%), Universal Defensive Frame (Sec 4.7). Not compared: PatchGuard/DetectorGuard or any other detection-style defense.
- Hardware: FPS measured on a T4 GPU.

## Results
Detection (alarm) metrics, Table 1 (frame-level binary classification):

| Patch scale | Accuracy | Precision | Recall |
|---|---|---|---|
| > 0.8 | 0.88 | 0.83 | 0.95 |
| < 0.8 | 0.67 | 0.71 | 0.52 |

No TPR/FPR curve, no AUC, and FPR is not reported directly.

Restoration (mAP@0.5), Table 2:

| Defense | Adv mAP | Clean mAP | Adv FPS | Clean FPS |
|---|---|---|---|---|
| No defense | 0.22 | 0.46 | 63 | 63 |
| LGS | 0.30 | 0.38 | 35 | 35 |
| JPEG q=20 | 0.23 | 0.41 | 8 | 8 |
| Universal Defense Frame | 0.20 | 0.43 | 62 | 63 |
| ADAV | 0.36 | 0.44 | 20 | 56 |

(I took the Table 2 row split from the pdftotext layout. The text's claims that ADAV beats LGS and loses "almost no FPS on clean" back up that reading.)
- So ADAV both raises an alarm and restores detections: adv mAP goes 0.22 -> 0.36, about half the attack damage recovered, against a clean ceiling of 0.46.

## Adaptive-Attack Evaluation
- None. The patch is a standard, defense-unaware vanishing patch. Sec 5 claims in one sentence that dynamically generated patches are "still bound by the temporal consistency check", but tests nothing.
- Obvious bypasses not addressed: (a) a patch that is present from frame 0, which poisons the "clean" reference queue; (b) a gradual-onset or partial-suppression attack that keeps output MSE under k; (c) gradient masking or saliency evasion against guided backprop; (d) a once-missed attack enters the queue and becomes the new reference.
- Recall is only 0.52 for small patches (scale < 0.8). The paper argues those are weaker, but gives no number for that.

## Cost
- Clean frames: one extra MSE over cached outputs, 63 -> 56 FPS on a T4.
- Attacked frames: one backward pass plus a second forward pass, 20 FPS on a T4.
- No training for the defense itself. Only the grid search over k and alpha on labelled video.

## Relevance to the Project
- Only works on video. Colin's evaluation sets (48 custom photos, 282 COCO images) are still images, so ADAV can't be applied without new video data, e.g. a BDD100K/MOT-style clip set or Colin filming himself.
- The idea carries over to YOLOv8/YOLO11: the raw head output is differentiable before NMS. For YOLO26 (NMS-free, one2one head) the output tensor is much smaller. The MSE-over-outputs alarm is simple, but the k threshold would need retuning.
- The useful insight for fair evaluation: report alarm metrics (precision, recall, accuracy) and post-defense mAP separately, and on clean video as well as attacked video. ADAV does this, but with no FPR or AUC.
- The guided-backprop localisation is close to the existing blind patch-recover plugin, with a saliency map as the mask source. It could be an alternative mask generator even on still images, using a "reference" such as a heavily JPEG'd or median-filtered copy of the same image instead of a past frame. That is my idea, not the paper's.

## Bad Triangle Plugin Fit
- Kind: attack-detection (alarm) + patch-removal (mask) plugin. Needs a frame-sequence input mode, which the lab may not have.
- Effort: M. The algorithm is about 100 lines; the video harness and synthetic moving-patch video generator are the bulk of the work.
- CPU ok? Partial. The backward pass on YOLOv8n on 4 CPU cores is slow but fine for offline evaluation.
- Needs: video clips, the existing universal patch, a moving-patch compositor (random walk + sinusoid scale as in Sec 4.4), and a grid search for k and alpha.

## Open Questions
- Final k and alpha values, and how sensitive they are, are not reported.
- What happens when the attack is present from the start (poisoned queue)?
- FPR on clean videos is not separated out (precision is given only per scale bin).
- Does the output-MSE alarm generalise to other detectors or to NMS-free heads?
- What happens with an adaptive attacker who penalises output change between frames?

## Evidence Confidence
pdf_verified (full arXiv v1 text read via pdftotext), read 2026-11-21. Some Greek symbols were lost in extraction (alpha, mu/sigma), and I inferred their meaning from context.

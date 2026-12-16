# Paper Review: RAPTOR — YOLOv8n billboard patches flood edge detectors with false positives; transfer + Jetson telemetry + preprocessing defenses

## Citation
- Mavroudi, Savva, Kyrkou, Theocharides (Univ. of Cyprus / KIOS CoE). "RAPTOR: Robustness Assessment of Patch Transfer and Operational Risk in Edge Object Detectors for Mobile Robots." IEEE COINS 2026, pp. 1-6. doi 10.1109/COINS69995.2026.11715615.
- **No open PDF found.** IEEE CSDL / computer.org is paywalled; there is no arXiv copy that I could find.
- Code / results (author's BEng thesis repo, which matches the paper's numbers): https://github.com/Lefkios/adversarial-robustness-edge-detectors. Weights, patches and data are on Google Drive (pointers only).
- Related repo by the same author: https://github.com/Lefkios/person-suppression-patch (YOLO person-suppression patch with Top-K anchor loss, TV loss, live blur/JPEG/LGS demo).
- Sources actually read: the abstract (computer.org page), the repo README (results tables), the author homepage, and a GuardAI LinkedIn summary. **Not the paper body.**

## Problem
Edge-deployed detectors on robots are evaluated on accuracy only. Patch attacks may cause "perception overload" (lots of false positives) that mAP doesn't show and platform telemetry doesn't reveal. Transfer to other detectors and the cost of defenses on edge hardware are not well studied.

## Method (from abstract + README)
- Scenario-specific patches optimised white-box on YOLOv8n with EoT (scale, rotation, lighting, blur).
- The loss is an "overload" loss: Top-K confidence plus a threshold reward. In other words, it **creates** many confident detections rather than hiding objects.
- Optimisation: Adam lr 0.03, 250 iterations, 3 seeds, 80x80 patch (README "Adversarial Patches").
- Patches go on billboards in 9 CARLA-GeAR scenarios. Evaluation is black-box transfer to the other detectors with no re-optimisation.
- Detectors are fine-tuned from COCO on CARLA-GeAR for 200 epochs (Ultralytics; NanoDet official repo).
- Platform: Jetson AGX Orin, TensorRT FP16, 15 W mode.

## Experimental Setup
- 5 detector configurations, 3 design families (abstract). The README lists them: YOLOv8n (surrogate), YOLOv8s, YOLOv5n, NanoDet-Plus, RT-DETR-L.
- Protocol: leave-one-scenario-out style. Billboards 01-03 for tuning, 04-09 held out for defenses (README).
- Defenses: Gaussian blur, median filter, JPEG, bit-depth reduction, Local Gradient Smoothing (LGS). The thesis also has PatchBlock and SODA; it's unclear whether these are in the paper.
- Thesis extras (not clearly in the paper): Isaac Sim warehouse and a real Nova Carter robot, both with digital overlay.

## Results
README tables; the abstract confirms the headline numbers.

| Model | mAP50 clean → patched (own patch) | Patch1 (bb01) transfer Δ to bb02-09 |
|---|---|---|
| YOLOv8n (white-box) | 80.6 → 49.2 (−31.5 pp; abstract −31.4) | −33.7 pp |
| YOLOv8s | 89.0 → 63.2 (−25.8) | −20.5 |
| YOLOv5n | 86.1 → 56.7 (−29.4) | −24.2 |
| RT-DETR-L | 90.4 → 67.8 (−22.6) | −16.6 |
| NanoDet-Plus | ~68 → ~61 (~−7) | −6.3 |

- False positives/img at conf 0.5 on YOLOv8n: 0.26 → 10.71, about 40x (abstract).
- **FP flooding barely transfers.** FP/img at 0.5: YOLOv8s 0.21→0.22, YOLOv5n 0.28→0.77, RT-DETR-L 0.43→0.98. The mAP drop transfers, but the overload mostly stays on the surrogate (README table).
- The abstract quotes −13.3 pp for Patch1 across eight unseen scenarios. The README's per-model averages differ; maybe the paper averages over models or uses another setting. Unresolved.
- Jetson: +3.5% end-to-end latency, 0.05 W mean power change (abstract). 44/45 model-scenario pairs show no significant telemetry change (README / homepage).
- Defenses on held-out bb04-09, YOLOv8n (README):

| Defense | clean | patched | FP/img@0.5 |
|---|---|---|---|
| none | 77.8 | 58.6 | 1.59 |
| Gaussian σ4 | 71.1 | 40.3 | 0.23 |
| median k13 | 71.8 | 44.1 | 0.12 |
| JPEG q95 | 77.6 | 58.6 | 1.57 |
| bit-depth 7 | 77.9 | 58.6 | 1.62 |
| LGS σ1.5 | 71.2 | 60.3 | 0.16 |

- Abstract: LGS cuts low-threshold FP flooding by 63.6% at a 6.6 pp clean-accuracy cost. Blur and median *lower* patched mAP.

## Adaptive-Attack / Defense Evaluation
- Defenses are explicitly **"non-adaptive preprocessing"** (abstract). No BPDA / EoT-through-defense attack is reported.
- JPEG q95 and 7-bit reduction are so weak they are basically no-ops, so the defense comparison is soft.

## Cost
- Patch: 250 Adam iterations x 3 seeds on a T4 (Colab), i.e. small.
- Detector fine-tuning: 200 epochs per model on a T4.
- All of the defenses are cheap per-frame preprocessing. LGS is CPU-friendly.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Very close to Colin's setup: same surrogate (YOLOv8n), Ultralytics, transfer to other Ultralytics/RT-DETR models, edge focus.
- **RT-DETR-L (one-to-one, NMS-free set prediction) was the most resistant YOLO-style target on mAP (−16.6 pp transfer).** Only NanoDet was more resistant. This echoes Colin's v8n→v26n transfer weakness (14%). It is also confounded by RT-DETR-L being 10x bigger.
- The objective is different from Colin's: overload/hallucination, not person suppression. Its FP flooding did not transfer even to YOLOv8s. A hint that class-score-saturating objectives overfit the surrogate's head.
- This is a 6-page conference paper, so expect small-sample results (one CARLA town, nine billboards).

## What This Means for Bad Triangle
- **Metric idea (S, CPU ok):** add "output load" metrics to every defense evaluation:
  - FP/img at τ=0.001/0.3/0.5;
  - share of images with ≥50 detections.
  mAP alone hides overload attacks.
- **Attack plugin (S):** "overload" patch (Top-K confidence + threshold reward) as a second attack family beside evasion. A defense must handle both.
- **Defense baselines (S, CPU):** LGS, median, Gaussian, JPEG, bit-depth. Run them **adaptively** (BPDA/EoT through the filter), which RAPTOR did not.
- Test set: the CARLA-GeAR billboards are vehicle/driving scenes and only via Drive links. Low fit for person evaluation.

## Open Questions
- Paper body unread: the exact loss formula, patch size in the scene, per-family transfer table, and whether RT-DETR counts as its own "design family".
- Why RT-DETR resists transfer less than NanoDet but more than the YOLOs: capacity, or the one-to-one head?
- The −13.3 pp (abstract) vs per-model README averages discrepancy.

## Evidence Confidence
abstract_only (abstract + author repo README/homepage; paper PDF paywalled, not read). Read 2026-11-21.

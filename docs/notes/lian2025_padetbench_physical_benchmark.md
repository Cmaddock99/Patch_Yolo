# Paper Review: PADetBench — CARLA-simulated, pose/weather-aligned benchmark of 23 physical attacks × 48 detectors

## Citation
Jiawei Lian, Jianhong Pan, Lefan Wang, Yi Wang, Shaohui Mei, Lap-Pui Chau (HK PolyU; NWPU). "PADetBench: Towards benchmarking texture- and patch-based physical attacks against object detection." *Knowledge-Based Systems* 329 (2025) 114395, doi:10.1016/j.knosys.2025.114395. Open copy: arXiv:2408.09181v3 (31 May 2025), titled "PADetBench: Towards Benchmarking Physical Attacks against Object Detection" — same authors and identical abstract to the KBS record (checked via search of the DOI/PolyU pages), so the arXiv ID matches. Code/data: https://github.com/JiaweiLian/PADetBench.

## Problem
Physical attack papers each test under different, unaligned conditions (view angle, shadows, distance, weather — Fig 2), on their own victim models, so attacks can't be compared and robustness progress can't be measured. Real experiments can't capture strictly aligned clean vs adversarial images.

## Method / Main Argument
- Use CARLA/Unreal Engine 4 to render the *same* scene, camera pose, weather and lighting with clean, random-noise, and adversarially textured objects (Sec 3.1, Fig 3). 10+ maps, 40+ vehicles, 40+ pedestrians; camera on a half-sphere (radius, polar, azimuth); sun position, clouds, rain, fog, wetness controllable.
- 23 attacks imported as textures (Table 1): 7 vehicle (FCA, DTA, ACTIVE, 3D2Fool, POOPatch, RPAU, CAMOU), 12 person (DAP, AdvPattern, UPC, NatPatch, MTD, AdvCaT, AdvTexture, AdvTshirt, AdvPatch, LAP, InvisCloak, AdvCam), 3 traffic sign.
- 48 MMDetection detectors (Table 2/A.5): 25 one-stage (incl. YOLOv5/6/7/8-L, YOLOX, RTMDet), 15 two-stage, 8 transformer (DETR, DINO, DDQ …), all COCO-pretrained, no fine-tuning.
- **Two baselines for every attack**: clean object and random-noise texture (Sec 3.4).
- Metrics: mAP50, mAR50, mAP50:95, mAR50:95 and ASR = 1 − M_attack/M_clean on each. They argue **mAR is the primary metric** for physical attacks because error rate = 1 − recall (Eq. 1–2). Violin plots over detectors/attacks; Grad-CAM, Shapley, t-SNE tooling.
- Note: the paper describes the "50" in mAP50 as a *confidence* threshold of 0.5 and 50:95 as a range of confidence thresholds (Sec 3.4); conventionally it is an IoU threshold. This looks like a wording error, but it makes the exact metric definition unclear.

## Experimental Setup
Overall datasets: 3 objects × 10 weather × 2 altitude angles × 8 azimuths × 5 radii × 3 spawn points per attack (Sec 4.1); ablations with 100-image sub-benchmarks per dynamic (weather, spot, distance, azimuth, altitude, sphere). 24 main datasets plus 4 traffic-sign datasets. >8,000 evaluations.

## Results
| Finding | Number | Source |
|---|---|---|
| Vehicle attacks | avg recall drop up to ~50%; ACTIVE ASR >70% | Sec 4.2, Fig 8/10 |
| Person attacks | avg recall drop <20%; most ASR <20%, some negative | Sec 4.2, App. B.3.2 |
| YOLOv8 person mAR50 | clean 0.677, random 0.667, best attack (AdvTexture) 0.675 | Table B.12 |
| Faster R-CNN person mAR50 | clean 0.69, random 0.682, AdvTexture 0.615 | Table B.12 |
| Random noise texture can match attacks | Faster R-CNN vehicle mAR50 clean 0.846 → random 0.479 | Table 3 |
| Training data barely matters | median person ASR 0–7% across 48 detectors (AdvTexture/INRIA best at 7) | Table B.21 |
| Full-surface vs patch-only | e.g. AdvTexture CornerNet 74 vs 81 (patch adds 7 pts back) | Table B.22 |
| Reproduction of reported results under simplified conditions | YOLOv7 ACTIVE reported 42 vs reproduced 41 | Table C.23 |
Robust-looking detectors: EfficientNet, YOLO series, RTMDet, DDQ; detection accuracy did not predict robustness (Sec 4.2).

## Adaptive-Attack Evaluation
None — it benchmarks fixed, published attack textures transferred to 48 detectors (mostly black-box transfer, since textures were optimized on other victims). No defenses are evaluated at all. So "robust" here means "published patches don't transfer", not adversarial robustness.

## Cost
CARLA + UE4 rendering (GPU, Docker guide provided) plus 48 MMDetection models. Heavy setup; not CPU-friendly.

## Relevance to the Project
Moderate. Strongest takeaways: (a) always include a random-noise/benign texture baseline — random textures sometimes cause most of the drop; (b) transferred person patches mostly fail on modern YOLOs (YOLOv8 mAR50 essentially unchanged), which matches our observation that the COCO universal patch only cuts AP50 0.736 → 0.693; (c) report recall-based ASR. It is not a defense benchmark and has no adaptive attacks.

## What This Means for Bad Triangle
1. **Every attack row gets two controls** rendered/pasted at the identical location and scale: clean, and random-noise patch (we already have grey/noise/shuffled). Report ASR relative to clean *and* the gap over random ("adversarial excess").
2. **Add recall metrics**: person mAR50 / recall@conf 0.25 alongside AP50 and AP50:95; compute ASR on each (ASR = 1 − M_attack/M_clean) and a defense "recovery" = (M_def,attack − M_attack)/(M_clean − M_attack). Define IoU vs confidence thresholds explicitly (avoid PADetBench's ambiguity).
3. **Aligned-conditions principle for our physical set**: for the 48 custom photos, shoot clean / grey-patch / adversarial-patch versions from the same tripod position and lighting so differences are attributable; log distance, angle, lighting per image.
4. **Transfer row**: evaluate the YOLOv8n patch (and defenses) on at least one other family (e.g. Faster R-CNN or DINO via MMDetection/Ultralytics RT-DETR); PADetBench shows vulnerability is very detector-dependent.
5. **Optional simulated-physical tier**: if a physical benchmark is wanted without fieldwork, the PADetBench CARLA pedestrian pipeline could render our patch as a texture on walkers over azimuth × distance × weather; treat as a "sim-physical" column, not a replacement for real photos.
6. **Don't over-claim defense wins on weak attacks**: if the undefended model already resists a transferred patch (YOLOv8 case), a defense can't show meaningful recovery; benchmark defenses only against attacks that first produce a sizable drop on the undefended model (white-box on that model).

## Open Questions
- Sim-to-real gap is argued only via a visual "mini-test" (App. A.1) and a reproduction table (C.23), not quantitative real-photo validation for persons.
- Patches are mapped onto 3D walker textures; placement/size per attack isn't tabulated, so 2D-patch attacks may be disadvantaged.
- Metric definition (confidence vs IoU threshold) unclear.

## Evidence Confidence
pdf_verified — full text of arXiv v3 read (Sections 1–6, Appendices A–C; numeric tables sampled for key detectors), read 2026-11-21. KBS version of record not read directly; abstract identical.

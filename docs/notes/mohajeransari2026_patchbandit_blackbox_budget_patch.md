# Paper Review: PatchBandit — score-only black-box, size-adaptive, instance-specific patch attack on detectors

## Citation
- Pedram MohajerAnsari, Amir Salarpour, David Fernandez, Mert D. Pesé (Clemson University). "Budget-Aware Adaptive Adversarial Patches for Black-Box Object Detection." arXiv:2606.18318v1 [cs.CV], 16 Jun 2026. The extracted text names no venue (the 6-page, Index-Terms format looks like an ICASSP/ICIP-style submission, but that's my guess). The BMW Group funded it in part.
- Code (stated in the abstract): https://github.com/pedram-mohajer/PatchBandit
- Source read: a local copy of the PDF, which is identical to `pdfs/2606.18318.pdf` (same size). I read it in full with read_file plus pdftotext.

## Threat Model
- **Access:** score-based black box. The attacker sees only the output detections (boxes, classes, confidences) and gets no gradients or parameters (§3, "Threat model and objective").
- **Goal:** untargeted. Push the image's original top-class confidence down (strict suppression), which in practice shows up as misclassification, wrong boxes or low-confidence detections (Fig. 1, Table 4).
- **Patch:** a square, *instance-specific* (per-image) patch. The attacker picks its location, texture and size. It is digital, with an optional "printable" mode and a print–capture pilot.
- **Budget:** an explicit cap on detector queries. Patch area is also treated as a cost (the "visual footprint").
- **Scope caveat for us:** the evaluated object classes are generic (bicycle, boat, bottle, chair, tvmonitor). The paper does **not** evaluate person detection specifically.

## Approach (high level)
PatchBandit runs a black-box optimization loop with three parts. A lightweight contextual bandit chooses which grid cell to put the patch in, favouring cells near the object or with high texture. A gradient-free evolution-strategies estimator updates the patch pixels using score queries only. The patch grows to the next size only when progress stalls. The authors judge success on the plain, untransformed image. EOT robustness is logged separately and never counted as success. Optional appearance and printability terms are there to show the trade-off between attack strength and visibility. (I've left out implementation detail on purpose.)

## Evaluation Setup
- **Detectors:** YOLOv5 (one-stage CNN), Faster R-CNN (two-stage CNN) and YOLOS (ViT-backbone transformer) (§1, §4.1). The model sizes and weights are not stated in the text I read.
- **Dataset:** not named in the text. The class names (tvmonitor, motorbike, boat, cat) suggest PASCAL VOC-style labels, but this is **not confirmed**. The number of evaluation images is also not stated.
- **Metrics:** strict success rate (the top-class score must fall by at least an absolute margin *and* end below an absolute cap, Eq. 1); mean confidence drop; patch area as % of the image; median queries; queries per success; area per success; joint cost J = q_med × a_med/100 (Table 2).
- **Variants:** 18 single-knob ablations (growth patience, query schedule, context masking, budget stress, stealth bias, EOT, fixed-size controls), some repeated across seeds (§4.1).
- **Physical test:** a pilot with a printed patch on a bottle, shown to YOLOv5 under frontal and tilted views and on two unseen objects (Table 4, Fig. 3).

## Reported Results
| Setting (source) | YOLOv5 | Faster R-CNN | YOLOS |
|---|---|---|---|
| Strict success, main config (Table 2) | 77.5% | 89.7% | 59.1% |
| Median patch area (% of image) (Table 2) | 8.32 | 0.92 | 8.32 |
| Median queries (Table 2) | 1079 | 177 | 290 |
| GP5 fast-growth variant: success / queries (Table 2) | 77.7% / 529 | 90.0% / 155 | 60.8% / 47.5 |
| Fixed 160 px (non-adaptive): success / area (Table 3) | 71.1% / 14.79% | 79.6% / 14.79% | 55.4% / 14.79% |
| Fixed 80 px: success / area (Table 3) | 48.2% / 3.70% | 66.2% / 3.70% | 36.0% / 3.70% |
| Success vs. size (Fig. 2) | ~45–50% by 80 px, 65–70% at 160 px | >70% by 60 px, ~85–87% plateau | ~40–42% by 80 px, ~60% plateau |

- The EOT variant (eot10) and stealth variant keep success close to the main configuration on all three detectors (Table 2, e.g. YOLO 79.3% / 78.4%).
- **Physical pilot (Table 4):** clean shots gave bottle confidence >0.90. With the patch, YOLOv5 misread the frontal view at 40 cm as chair (0.59) and the tilted view at 50 cm / 10° as tvmonitor (0.35). On the two unseen objects it gave a wrong box or low confidence. This is n=4 qualitative conditions, not a statistical result.
- Compared with Lapid23 (Patch of Invisibility, Tiny-YOLOv3, about 1.1×10⁵ queries), the authors claim "over three orders of magnitude fewer queries" (§2/Table 1 text).
- **Internal inconsistency:** the Table 1 text says "median of 49 calls", and Table 3 lists 49.0 queries for YOLO method-full, but Table 2 gives a median of 1079 queries for the same YOLO configuration. Faster R-CNN and YOLOS also differ between the two tables (8.0 vs 177; 290 matches). Treat the query-efficiency claims cautiously.

## Defenses Tested by the Authors
**None.** No input preprocessing, purification, patch detection, certified defense or adversarially trained model was evaluated. Every result is against undefended stock detectors.

## Implications for Defense Evaluation
1. **Include a score-only, query-based adaptive attacker as well as gradient attacks.** A black-box attacker that queries the *whole defended pipeline* (for example inpainting → YOLO, or JPEG/median → YOLO) is the natural adaptive attack against non-differentiable preprocessing. Gradient masking does not help against it. Our benchmark should run a query-based attack end-to-end through each defense and report attack success against the number of queries.
2. **Report results as a function of patch area.** Faster R-CNN was suppressed with a median area of under 1% (Table 2). Defenses that depend on patch size or saliency (localize-and-inpaint, outlier/entropy detectors, ObjectSeeker-style masking with an assumed patch-size bound) need sweeps down to roughly 1–4% area as well as the usual large patches. Certified methods should state the patch-size bound they certify and compare it with these footprints.
3. **Instance-specific patches as well as universal ones.** Per-image, freely placed patches with no fixed location undercut defenses tuned on universal-patch statistics such as learned patch appearance or fixed-location priors.
4. **Plain-view vs EOT reporting.** Following the paper's protocol, score defenses on untransformed attacked images and report robustness to transformations as a separate number. Preprocessing defenses (JPEG, bit-depth, median) can look effective only because the attack was not optimized through them.
5. **Placement as an attack variable.** Placements were chosen near the object or in high-texture regions. Defenses should be tested with patches on, next to and off the object, not just at a fixed torso position.
6. **Budget-based metrics.** A useful defense metric is the queries (and patch area) needed for a given success rate, before and after the defense. If a defense multiplies the attacker's query cost, that is a meaningful deployment-level gain even without certification.
7. **Misclassification, not only disappearance.** Success here includes class flips and wrong boxes. Person-detection defense metrics should count class flips and box degradation, not just missed detections.

## Relevance to YOLOv8/YOLO11/YOLO26
- Only YOLOv5 was tested, but the threat model is architecture-agnostic: any detector exposed through an API that returns scores is in scope. Ultralytics YOLOv8/11/26 return per-box confidences, so they fit the score-only interface directly.
- YOLOS was the hardest target (59.1%). That is weak evidence that transformer detectors are more robust to this attack. It does not apply to CNN YOLO variants.
- Persons were not evaluated. Our benchmark would need to port the threat model to the person class (suppressing or flipping 'person').

## Open Questions
- Which dataset was used, how many images, and which model weights and input resolution? None of these appear in the text.
- Why do the query counts differ between Table 2 and Table 3/Table 1 (1079 vs 49 for YOLO)?
- How much does success fall against even simple preprocessing defenses, and does an adaptive query attack through the defense recover it?
- Does it work against multi-instance scenes or person-class suppression, where several boxes need to be hidden?
- The physical evidence is a 4-condition pilot. How robust is it across distance, lighting and cameras?

## Evidence Confidence
pdf_verified. I read the full PDF on 2026-11-21 (6 pages, arXiv:2606.18318v1). The dataset and detector variants are not stated in the text.

# Paper Review: WiSE-FT (Wortsman et al. 2022) — interpolating zero-shot and fine-tuned weights recovers natural-shift robustness lost in fine-tuning, with no adversarial evaluation

## Citation
- Title: Robust fine-tuning of zero-shot models
- Authors: Mitchell Wortsman, Gabriel Ilharco, Jong Wook Kim, Mike Li, Simon Kornblith, Rebecca Roelofs, Raphael Gontijo-Lopes, Hannaneh Hajishirzi, Ali Farhadi, Hongseok Namkoong, Ludwig Schmidt
- Venue/year: The arXiv v3 text I read (21 Jun 2022) states no venue; the project brief says CVPR 2022, unconfirmed from the paper.
- arXiv: 2109.01903
- Code: https://github.com/mlfoundations/wise-ft

## Problem
Zero-shot CLIP-like models are robust to distribution shift but less accurate on a given target; standard fine-tuning raises target accuracy and lowers robustness under shift. Can one get both?

## Method
- Fine-tune the zero-shot model (end-to-end or linear classifier only), then use theta = (1-alpha)*theta_0 + alpha*theta_1 (Eq. 1) with theta_0 zero-shot and theta_1 fine-tuned.
- The pseudocode (App. A) interpolates every key of the state dict, with an assertion that the key sets match. The paper does not mention BatchNorm; the main model is a CLIP ViT (layer norm), and BN is not discussed even for the ResNet CLIP variants.
- One global alpha. alpha = 0.5 is recommended if no domain knowledge is available (Sec. 4, App. B).
- For linear-classifier fine-tuning, weight-space ensembling equals output-space ensembling of the two classifiers.

## Experimental Setup
CLIP ViT-L/14@336px (main), plus other CLIP sizes, ALIGN, BASIC-L, and JFT ViT-H/14. Reference distribution ImageNet; shifts ImageNet-V2, -R, -Sketch, ObjectNet, -A; additional WILDS (FMoW, iWildCam), CIFAR-10.1/10.2, ImageNet-Vid-Robust, YTBB-Robust; seven transfer datasets for reference-accuracy gains. Image classification only; the paper says object detection is future work.

## Results
| Finding | Number | Source |
|---|---|---|
| CLIP ViT-L/14@336 zero-shot: IN / avg of 5 shifts | 76.6 / 73.4 (PyTorch zero-shot row) | Table 1 |
| Standard end-to-end fine-tune: IN / avg shifts | 86.2 / 68.6 | Table 1 |
| WiSE-FT end-to-end alpha=0.5: IN / avg shifts | 86.8 / 76.9 | Table 1 |
| WiSE-FT end-to-end with oracle alpha: IN / avg shifts | 87.1 / 77.4 | Table 1 |
| Gain of oracle alpha over alpha=0.5 | 0 to 0.4 pp on avg of reference and shifts | Table 3, App. B |
| Abstract headline | +4 to +6 pp under shift over prior work while ImageNet +1.6 pp | Abstract |
| Accuracy on target after fine-tuning (ImageNet 86.2 -> 86.8 at alpha 0.5; CIFAR-100 92.2 -> 93.3) | gains of 0.6 to 2.8 pp at alpha 0.5 across 7 datasets | Table 2 |
| Interpolated accuracy lies above the straight line between endpoint accuracies, and often above both endpoints | qualitative | Observations 1-2, Fig. 6 |
| Small hyperparameter changes (lr, epochs) change shift accuracy by up to 8 pp; WiSE-FT frontier is not reached by other hyperparameters | Sec. 4, Fig. 3 | |

## Adaptive-Attack Evaluation
None. The paper mentions adversarial examples only when listing kinds of synthetic distribution shift in its background section. It runs no adversarial attack of any kind (white-box or black-box) on any WiSE-FT model. Its robustness claims are strictly about natural distribution shift accuracy. It therefore provides no evidence about adversarial robustness, and no evidence for or against gradient hiding.

## Cost
No extra training beyond the fine-tune and no extra inference cost. Trying a different alpha needs no retraining, so it is cheap to sweep.

## Relevance to the Project
Our numbers for reference: blend a=0.4 of YOLO26n and fortify_v3_lo gives clean AP50 +2.4 (INRIA) / -0.5 (COCO, 95% CI -1.0 to +0.2) and a 20.2-point cut of r3_20k damage; a=1 gives +4.3 / -3.7 and a 30.8-point cut. Everything below is tied to those numbers.
- Real robustness under adaptive attack: not addressed. Nothing in this paper licenses extending its natural-shift gains to attacks. Use it for the interpolation mechanics and the reporting practice only.
- Curve shape: Observation 1 says accuracy along the interpolation path sits at or above the chord between endpoints. Our robustness gain (cut of 11.6, 20.2, 25.3, 28.6, 30.8 at a=0.2...1) is above the chord (chord would be 6.2, 12.3, 18.5, 24.6, 30.8), which matches the pattern. Our clean cost on COCO (0.0, -0.5, -1.0, -2.1, -3.7) is also above the chord (-0.7, -1.5, -2.2, -3.0, -3.7), so it is slightly convex rather than linear; INRIA clean (+1.3, +2.4, +2.9, +3.7, +4.3) is concave. This matches their message that mid-path points beat the chord, but their claim is for natural shifts, not attacks.
- Picking a: they recommend a=0.5 as a default and show an oracle alpha helps by 0-0.4 pp. Their "optimal alpha" in Table 1 is chosen to maximise the column on the evaluation data itself, which is the thing we should not copy: our a=0.4 pick came from practice sets, so the headline numbers on practice sets are optimistic and must be re-measured on held-out sets. Report every a tried.
- BatchNorm: no guidance. The pseudocode blends all state-dict keys (which would include BN running stats in a BN model); our own test says re-measuring BN after blending hurt clean COCO (-1.2 vs -0.5 at a=0.4), so keep blended BN buffers.
- Re-attack design: nothing here predicts failure or success. WiSE-FT's endpoints share an initialization, as ours do (YOLO26n and its fine-tune), which is the condition under which linear paths stay low-loss in their discussion.

## Bad Triangle Plugin Fit
The `blend` plugin should be this paper's Algorithm 1: assert matching keys, interpolate every float tensor, load, evaluate on a sweep of alpha with no retraining. Add a log of which data split picked alpha.

## Open Questions
- Does the shape of the clean-vs-a curve for a detector (AP50) follow their classification-accuracy observation, and do ours differ on INRIA vs COCO because the endpoint was trained on COCO persons?
- Their Limitations section says object detection is future work, so there is no precedent for a detector with NMS-free head.
- Is a=0.5 vs our a=0.4 a meaningful difference? Our data show a=0.6 buys +5.1 cut points for 0.5 more points of clean COCO cost.

## Evidence Confidence
pdf_verified for the main text, Table 1-3, Appendix A and B. I did not read appendices C-E in full (additional backbones, distillation, diversity), so statements about them rely on the section summaries. Venue (CVPR 2022) and per-alpha tables 4-5 were not checked.

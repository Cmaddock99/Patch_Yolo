# Paper Review: Corrupting Attention — PGD on encoder attention logits collapses DETR/DINO with no detection loss

## Citation
Jayasundara, Mohamed, Fernando, Gammulle, Fernando, Rasnayake, Subramanyam, Sridharan, Fookes (QUT SAIVT et al.). "Corrupting Attention: Evasion-Based Adversarial Attacks on Encoder Attention in Detection Transformers." arXiv:2608.06674v1, 7 Aug 2026 (preprint).
Code: none linked in the paper text.

## Problem
Most attacks on detection transformers optimize a detection-output loss; attention-targeting attacks (Attention-Fool, Patch-Fool, LQA) use a visible patch that becomes an attacker-owned "sink" token and only work on dense dot-product attention. The authors ask whether directly corrupting the encoder's own attention (the memory every decoder query reads) under an imperceptible L-inf budget is a stronger attack, and whether it works on deformable attention (DINO).

## Method (loss, targets, budget)
- Victim f = Dec ∘ Enc ∘ g (Eq. 1). Perturbation on the image; objective defined only on attention inside the encoder.
- Clean forward pass, keep detections with score > 0.5, target set O = encoder tokens whose spatial location falls inside a predicted box (Sec. III-A). Only those rows are corrupted.
- Corruption operator T builds a fixed target row from the clean logits (Sec. III-B, Fig. 3): dispersion (all logits = 0 → uniform attention), re-ranking (z* = max z − z), permutation (random key shuffle), peak-suppression (move peak onto least-attended key, flatten the rest).
- Loss: MSE between perturbed and target **pre-softmax logits**, per head and per object token, averaged (Eqs. 3, 8). **No detection loss at all**; attack is blind to the output.
- Optimizer: PGD, uniform random init, sign step (Eq. 9). Budget ε = 8/255, step 2/255, 10 iterations (Sec. IV-A, following AFOG's setup).
- Deformable attention (DINO): same operators applied to the K sampling-point weights instead of S keys (Sec. III-D, Eq. 10).
- Default layer: last encoder layer.

## Experimental Setup
- COCO val2017 (5,000 images), COCO mAP@[.5:.95]. Single RTX A6000.
- Victims: DETR-R50, DETR-R101 (global attention); DINO with R50, ConvNeXt, Swin-L, InternImage, FocalNet, EVA backbones (deformable attention). Table II.
- Baselines: AFOG (ICCV 2025) and surrogate/victim attacks; **baseline numbers copied from the AFOG paper**, not re-run (Table I caption).

## Results
| Setting (source) | Clean mAP | AFOG | Ours |
|---|---|---|---|
| DETR-R50, ε=8/255, 10 it (Table I) | 42.1 | 4.1 | 0.97 (dispersion) |
| DINO-Swin-L (Table I) | 56.8 | 7.3 | 1.44 (re-ranking) |
| DINO-R50 (Table II) | 49.2 | 5.3 | 4.18 |
| DINO-EVA, 1B params (Table II) | 62.1 | 12.2 | 11.56 |

- Target choice (Table III, DETR / DINO-Swin-L): random noise 39.9 / 56.2; dispersion 0.97 / 4.73; re-ranking 1.28 / 1.44; peak-supp. 2.48 / 1.59; permutation 2.58 / 9.22.
- Layer (Table IV, DETR-R50): L1 3.60 … L6 0.97; all six jointly 1.03 → last layer alone suffices.
- **Pre- vs post-softmax (Table VI): logits 0.97/1.28 vs softmax probabilities 7.96/7.45 — optimizing post-softmax is 6-8× weaker** (gradient attenuation).
- Transfer DETR-R50 ↔ DINO-R50 (Table V): ours 12.19 / 12.35 vs AFOG 17.81 / 13.20 (still large drop from clean, but far from white-box).
- Fig. 5: dominates AFOG across ε and iteration sweeps; attention flattens within a few iterations (Fig. 6).
- Note on margins: on DINO backbones other than Swin-L the gain over AFOG is small (e.g., 4.73 vs 7.3 Swin-L dispersion; 11.56 vs 12.2 EVA).

## Defense Evaluation
None. No adversarial training, input transforms, or adaptive-defense evaluation. Robustness differences vs CNN+NMS detectors are only discussed via related work (CNN-built attacks transfer poorly to DETRs; surrogate rows in Table I sit at 12.7-28.6 mAP).

## Cost
Cheap per image: 10 PGD steps, white-box, one clean pass to build fixed targets. No training. Per-image (not universal), digital only, imperceptible L-inf (not a patch).

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Not a patch and not a person-specific attack, and the victims are DETR-family, not YOLO26. YOLO26 has no transformer encoder/decoder; its NMS-free behavior comes from a one-to-one assigned head, not query attention. So direct transfer is limited.
- Two transferable lessons for our YOLO26 problem:
  1. **Attack an intermediate representation that all heads share, not the output.** Our 11.6% one2one-targeted result may reflect fighting the head's score/assignment logic; a feature-level objective sidesteps the one2one vs one2many question entirely because both heads read the same neck features.
  2. **Optimize pre-activation logits, not post-sigmoid/softmax scores.** Table VI shows a 6-8× gap. If our YOLO26 loss uses sigmoid class probabilities (which saturate near 0/1), gradients may be vanishing — a plausible loss mismatch rather than genuine robustness.
- YOLO11/YOLO26 backbones include a C2PSA position-sensitive attention block (verify in the yolo26n yaml); that is a small, concrete attention map to target in the same spirit.

## Ideas to Try on YOLO26
1. **Logit-space loss check (CPU, minutes):** on 20 COCO person images, compare current loss vs the same loss on raw one2one class logits (pre-sigmoid), e.g. minimize max/top-k person logit, 10-step PGD ε=8/255 full-image. If logit loss suppresses much more, our patch loss is gradient-starved.
2. **Feature-dispersion objective (CPU check, Colab train):** hook the P3/P4/P5 neck outputs feeding the head; loss = MSE between features at person-box locations and a "dispersed" target (spatial mean of the clean feature map, analogous to dispersion), or negative cosine similarity to the clean feature. No detection loss. Train universal patch; compare suppression with current 16.3%.
3. **C2PSA attention corruption:** hook the attention logits inside YOLO26n's C2PSA block (if present); apply dispersion/re-ranking targets on tokens inside person boxes. Test digital PGD first, then a patch.
4. **Layer sweep:** as in Table IV, try the deepest neck/backbone layer alone vs all layers; paper found last layer before the decoder alone was best.
5. **Random-noise control:** always report a random patch/perturbation baseline (paper: 39.9 vs 42.1) to separate real effect from occlusion.
6. **Transfer probe:** craft feature-level perturbations on YOLOv8n and test on YOLO26n (and vice versa) to see whether feature-space attacks transfer better than our 14% output-loss transfer.

## Open Questions
- Does a feature/attention-level objective still work when constrained to a localized physical patch (paper is full-image L-inf only)?
- Would an adaptive defense (adversarial training on attention) close the gap? Untested.
- Baselines are copied from AFOG, not re-run under identical code; small-margin rows (DINO-EVA) are within plausible noise.
- No per-class (person) breakdown.

## Evidence Confidence
pdf_verified — full arXiv v1 text read (local PDF, extracted with pdftotext), Tables I-VI and Secs. III-IV. Read 2026-11-21.

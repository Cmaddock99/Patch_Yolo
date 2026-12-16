# Paper Review: LP-FT (Kumar et al. 2022) — Full fine-tuning from a random head distorts good pretrained features; fit the head first, then fine-tune

## Citation
- Title: Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution
- Authors: Ananya Kumar, Aditi Raghunathan, Robbie Jones, Tengyu Ma, Percy Liang (Stanford)
- Venue/year: the arXiv PDF (v1, 21 Feb 2022) has no venue line; "ICLR 2022" is from the task brief.
- arXiv: 2202.10054
- Code: not stated in the text I read.

## Problem
Full fine-tuning gets better in-distribution (ID) accuracy than linear probing but can get worse out-of-distribution (OOD) accuracy when pretrained features are good and the shift is large. Why, and how to get both.

## Method
- Theory (Sec. 3): overparameterised two-layer LINEAR network f = v^T B x, squared loss, gradient flow. Gradient to B is nonzero only along the span of the training inputs (Eq. 3.6), so features change for ID directions and stay put for orthogonal directions: "feature distortion". Theorem 3.3: if the head is initialised randomly or at zero (head alignment error large), fine-tuning has OOD error bounded away from zero at EVERY time step, so early stopping cannot fix it. Linear probing keeps B0 and has OOD error that goes to 0 as features approach optimal (Thm 3.5), but worse ID error when features are imperfect (Prop. 3.6).
- Proposition 3.7: with a linear-probed head init (LP-FT) and perfect features, OOD error stays 0; with random head it is >0. Proved only for perfect features; the imperfect-feature case is explicitly left open.
- LP-FT: (1) train the linear head on frozen features, (2) fine-tune everything starting from that head. Same compute as FT (ImageNet runs split epochs half/half to equalise compute).
- Empirical hypotheses tested: FT distorts ID features more than OOD; LP-FT moves features about 20x less.

## Experimental Setup
- Classification only. ResNet-50 (MoCo-v2, CLIP, MoCo-TP) and CLIP ViT-B/16; 10 shifts: Living-17, Entity-30, DomainNet, CIFAR-10 to STL, CIFAR-10.1, FMoW, and ImageNet to V2/R/Sketch/A. 6 learning rates swept (3 on ImageNet), cosine schedule, early stop on ID validation, 3 seeds. Fine-tune 20 epochs (CIFAR, Living-17, Entity-30), 50 (FMoW), 10 (ImageNet).
- No detectors, no adversarial examples, no BatchNorm discussion that I found; the Related Work cites Kanavati & Tsuneki 2021 ("trainable batch norm parameters", title only).

## Results
| Result | FT | LP | LP-FT | Source |
|---|---|---|---|---|
| ID average (6 ID sets) | 85.1 | 82.9 | 85.7 | Table 1 |
| OOD average (10 OOD sets) | 59.3 | 66.2 | 68.9 | Table 2 |
| Living-17 ID / OOD (MoCo-v2 R50) | 97.1 / 77.8 | 96.5 / 82.2 | 97.8 / 82.6 | Tables 1, 2 |
| CIFAR-10 to STL OOD | 82.4 | 85.1 | 90.7 | Table 2 |
| ImageNet-A OOD (CLIP ViT-B/16) | 27.8 | 45.7 | 49.1 | Table 2 |
| CIFAR-10.1 OOD (tiny shift) | 92.3 | 82.7 | 93.5 | Table 2 |
| Living-17 with 10x head LR / L2 to pretrained weights / side-tuning | OOD 80.4 / 80.0 / 81.0 vs FT 77.7; LP-FT 82.6 | | | Table 9 |
| Feature change (L2) FT vs LP-FT, Living-17 | 0.0188 ID / 0.0167 OOD vs 0.0011 / 0.0009 | | | Sec. 4.3 |
- Early stopping on OOD does not rescue FT: FT 61.3 vs LP 67.1 avg (Table 4).
- LP-FT also helps where FT is already best OOD (CIFAR-10.1) and on ID in 5 of 6 sets; on FMoW ID it is between LP and FT.
- Conditions: FT beats LP OOD when pretrained features are worse (MoCo-v1: FT 71 vs LP 66 OOD on Living-17) or the shift is small.
- On Living-17 the gains are partly capped: LP-FT closes 75-90% of the LP-FT gap OOD (Tables 7-8); LP-FT does not beat LP OOD on Entity-30 (62.3 vs 63.2) or FMoW by more than noise.

## Adaptive-Attack Evaluation
None. The paper contains no adversarial attacks of any kind (the "OOD" shifts are natural datasets).

## Cost
LP-FT ~ same compute as FT (linear probing is cheap; ImageNet runs split epochs equally). No inference cost. Sweeps: 6 learning rates x 3 seeds; fine-tune 10-50 epochs.

## Relevance to the Project
- Reframing: ID = patch-augmented fine-tune distribution; "OOD" = clean photos (our clean cost: -3.7 clean COCO AP50 vs -1.2 for the patch-free fine-tune). The paper's mechanism says fine-tuning changes features along the training distribution and leaves other directions alone, which is qualitatively what a patch-focused fine-tune could do to clean-image features. That is an analogy, not a result: the paper has no detectors, no adversarial data, no BN analysis, and the theory is for a linear regression network.
- The head issue does NOT map directly. LP-FT fixes the damage caused by a RANDOM or zero head. YOLO26n starts with a fully trained head. Per Theorem 3.3 the large-alignment-error term is small for us at initialisation, so the specific LP-FT remedy is largely already in place. The adversarial objective can still demand large head changes (suppress person score under a patch), which is our guess, not tested.
- Head-first or frozen-backbone variants: LP alone (frozen features) is best on large shifts in the paper, but a frozen backbone cannot change how patches are represented, and the damage cut requires changing features (patches corrupt backbone/neck activations). So freezing the backbone would likely forfeit most of the 30.8-point cut; a middle path is partial freezing (e.g. only later neck/head layers, or lower LR for early layers). The paper's own evidence for this: L2-to-pretrained-weights regularisation (+2.3 OOD over FT) and 10x head LR (+2.7) both help and cost almost nothing ID (Table 9); side-tuning (frozen features) costs ID (95.5 vs 97.1).
- Weight interpolation: the paper does NOT study interpolation beyond a one-sentence pointer to concurrent work (Wortsman et al. 2021, weight ensembling of the zero-shot and fine-tuned CLIP model) as a promising alternative. Relation: LP-FT keeps the endpoint near the pretrained weights during training (feature change 20x smaller); our blend 0.6*YOLO26n + 0.4*hardened does it after training. Both try to reduce movement away from pretrained features. They can be stacked.
- Combine with blending: yes, in principle; a lower-movement fine-tune (L2-SP or small LR on early layers) gives a hardened model closer to the base, so the blend weight can lean more toward it.

## Bad Triangle Plugin Fit
- Cheap controls rather than a full method: (a) lower the learning rate (or freeze) for backbone layers and keep neck/head at lr0 0.0003; (b) add an L2-SP penalty to the base weights (loss + lambda * ||theta - theta_base||^2), measured on the same 15-epoch recipe; (c) 10x LR ratio between head and backbone. These are code-trivial in Ultralytics (parameter groups / a loss hook).
- "LP" stage for our case is not needed (head is trained); skip it.
- Compute: no extra cost over the current run.

## Open Questions
- Does feature distortion explain our clean cost, or is it caused by the patches (the patch-free fine-tune only costs 1.2)? A feature-change measurement (L2 of neck features before/after on clean photos, ID patched vs clean) would test the theory directly.
- Which layers matter for the damage cut vs the clean cost? Partial freezing sweep.
- Does L2-SP interplay with BN: BN affine params and running stats are not weights in the paper's analysis, and our BN result says stats and weights are entangled.
- Theory covers only perfect features for LP-FT; no guarantee for imperfect features, and none for adversarial objectives.

## Evidence Confidence
pdf_verified for Sections 1-5, Tables 1-2, 4, 7-9 and Appendix B.1/B.4/B.5. NOT read: the proofs in Appendix A (not needed for conclusions); code not located; venue not printed in the PDF.

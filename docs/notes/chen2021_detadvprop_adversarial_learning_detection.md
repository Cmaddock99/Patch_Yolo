# Paper Review: Det-AdvProp (Chen et al. 2021) — Tiny, one-step adversarial examples with a separate BN, used as fine-tuning augmentation; clean mAP rises by 0.3-1.1 and robustness is to corruption, not to attacks

## Citation
- Title: Robust and Accurate Object Detection via Adversarial Learning
- Authors: Xiangning Chen, Cihang Xie, Mingxing Tan, Li Zhang, Cho-Jui Hsieh, Boqing Gong (Google, UCLA, UCSC)
- Venue/year: the arXiv PDF (v2, 26 Mar 2021) has no venue line; "CVPR 2021" is from the task brief (UDFA's reference list also cites it as CVPR 2021).
- arXiv: 2103.13886
- Code/models: https://github.com/google/automl/tree/master/efficientdet/Det-AdvProp.md

## Problem
Plain adversarial training of detectors costs clean accuracy (the paper cites a 12% mAP drop for Zhang et al.). Data augmentation gains from classifier pre-training fade after detector fine-tuning (Fig. 2). Goal: use adversarial examples as a model-dependent augmentation so that clean accuracy goes UP, with corruption and domain-shift robustness as bonuses.

## Method
- AdvProp recap: clean and adversarial images come from different distributions, so adversarial images get their own auxiliary BN (own running mean/var; possibly own affine params, not stated); clean images use the main BN. Adversarial examples are generated through the auxiliary BN. Loss = L_det(clean, main BN) + L_det(adv, aux BN). After training the aux BN is discarded and the **main BN is used for inference**, so latency and parameters equal vanilla.
- Detection issue: attacking L_det directly mixes cls and loc gradients that conflict. Fix ("max-max rule"): make two FGSM examples, one from L_cls, one from L_loc, keep whichever gives higher total L_det (Eq. 3-6). One adversarial image per clean image, ONE auxiliary BN.
- Ablation (Table 8): attack L_det only: in-between; two aux BNs (3BN: clean/cls/loc) gives highest corruption robustness but clean mAP drops below vanilla (46.7 vs 46.8 on D3, 49.2 vs 49.3 on D4) — authors call two aux BNs "overly strong regularization".
- Attack: FGSM with random init, strength eps=1 (up to 3 tested; reported as under 3/255 on a [-1,1] scaled input; exact units for eps=1 not fully clear to me), targeted for D0-D2 and non-targeted for D3-D5 (chosen by clean accuracy). Multi-step PGD performed "almost the same", so FGSM.

## Experimental Setup
- Detectors: EfficientDet D0-D5 (main), RetinaNet-R50. Data: COCO 2017 train, 300 epochs, batch 256, SGD, 32/128 TPUv3 cores; eval on COCO val, COCO-C (15 corruptions x 5 severities, averaged), PASCAL VOC 2012 (cross-dataset). Comparison to vanilla and AutoAugment. ImageNet pre-training by default; scratch runs in Table 2.

## Results
| Result | Vanilla | AutoAug | Det-AdvProp | Source |
|---|---|---|---|---|
| COCO mAP, D0 | 34.3 | 34.4 | 34.7 | Table 1 |
| COCO mAP, D3 | 46.8 | 47.0 | 47.6 (+0.8) | Table 1 |
| COCO mAP, D5 | 51.3 | 51.5 | 51.8 (+0.5) | Table 1 |
| COCO-C mAP, D4 | 30.1 | 31.5 | 32.8 (+2.7) | Table 4 |
| VOC12 transfer mAP, D5 | 67.4 | 67.6 | 68.2 | Table 5 |
| No ImageNet pre-training, D3 mAP | 41.7 | | 43.8 (+2.1) | Table 2 |
| Single-class "person", D3 | 58.2 | 58.0 | 58.5 (+0.3) | Table 3 |
| Variants D3 COCO mAP: LOC / CLS / DET / 3BN / full | 46.8 base; 47.1 / 47.2 / 47.1 / 46.7 / 47.6 | | | Table 8 |
| RetinaNet-R50 COCO / COCO-C | 35.6 / 17.8 | | 36.1 / 19.7 | text, Sec. 5.4 |
| 3x vanilla schedule (900 epochs), D1/D3 | 40.3 / 47.0 | | 40.5 / 47.6 (300 ep) | Appendix D |
- Clean accuracy: improves, but modestly (0.3-1.1 mAP; D0-D2 at most +0.4). Targeted attack is used for small models because non-targeted lowers D0-D2 clean mAP (Table 6: -0.3, -0.1, -0.1). Larger eps hurts small models (Table 7).
- Gains are against a baseline trained from scratch at 300 epochs (vanilla), not against a stronger pretrained detector being fine-tuned for a short time.

## Adaptive-Attack Evaluation
None. The paper never measures robustness against adversarial attacks on the final model; "robustness" means COCO-C corruptions and VOC domain shift. Appendix B shows a conventional adversarial-training baseline loses clean accuracy but reports no attack numbers for Det-AdvProp. Perturbations are tiny (eps about 1-3/255), nothing resembling a patch.

## Cost
About 3x vanilla training compute (extra forward/backward for the attack; Appendix D). Authors compare to 3x vanilla (900 epochs): the vanilla gain is 0.1-0.2 mAP, less than Det-AdvProp. 32-128 TPUv3 cores for 300 epochs. No inference cost.

## Relevance to the Project
- Mechanism: separate BN for adversarial inputs, shared conv weights, main BN at test time. Our finding is that BN re-estimation on clean photos made the hardened model worse by 5.5 clean COCO points (it prefers its own patch-mixed stats). Under AdvProp those statistics would live ONLY in the aux BN, which is thrown away; the main-BN path only sees clean data, so by construction the clean path never has to absorb patch statistics. Our result suggests the weights (not just BN stats) shifted; AdvProp tackles the stat side. If the cost sits in the weights, aux BN won't fix it, but it may reduce how much the shared weights must compromise (untested).
- Different regime: Det-AdvProp perturbations are small L-inf noise used as augmentation and give no adversarial robustness measurement. Patch attacks are large, localized, out-of-distribution; whether a separate BN would specialise on patch images is plausible but unexamined in the paper.
- Evidence that matters: 3BN (more separation) lowers clean accuracy, so the benefit is not "more BNs is better"; we have a single patch-pool domain so a single aux BN is the natural choice.
- Blend: Det-AdvProp's discarded aux BN means the final checkpoint is a clean-BN model, and the blend would be between two clean-BN models; that is architecturally clean (the blend combines conv weights; BN running stats also need blending, which is itself a problem for our current blend - we should check how blended BN buffers are handled).

## Bad Triangle Plugin Fit
- Implementation in Ultralytics is the hard part: YOLO26n uses nn.BatchNorm2d inside Conv modules; need a dual-BN wrapper (module with `bn_main`, `bn_aux`, a global flag per forward pass) swapped in at model load, then fold to a plain model at export. Roughly an M-effort refactor, not a flag.
- Loop: patched batch -> forward with aux BN; clean batch -> main BN; sum losses. Our patch pool already provides the "adversarial" examples, so the FGSM/max-max part is not needed (a patch is a different attack; one-to-one head has a combined loss, so the cls/loc split of Det-AdvProp has no direct analogue).
- Test-time: main BN only, exactly what the unmodified YOLO would use; the shipped weights carry no extra cost.
- Compute: one extra forward/backward already exists in our patched training; aux BN adds almost nothing to it.

## Open Questions
- Does an aux BN for patched images remove the "prefers patch-mixed stats" problem, or does the main-BN model lose the damage cut because the patch examples no longer train the main BN statistics? (At test time attacked images pass through the main BN.) This is the central unknown: AdvProp assumes test inputs look clean; ours are attacked at test time.
- Can the main BN generalise to patched inputs at all? Det-AdvProp never tests this (no attack evaluation).
- Gains of 0.3-1.1 mAP are small and over 300-epoch training; a 15-epoch fine-tune may show less.
- Affine params: shared or separate in aux BN? Not stated in the text I read.

## Evidence Confidence
pdf_verified for method, Tables 1-8 and Appendix B/D text. Not read in detail: Tables 9-12 appendix numbers, Figure 4 per-class chart, code. Venue is not printed in the PDF.

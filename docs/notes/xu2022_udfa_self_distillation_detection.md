# Paper Review: UDFA (Xu et al. 2021/2022) — Self-distillation of clean pretrained-detector features during adversarial fine-tuning; clean AP rises above the pretrained teacher

## Citation
- Title: Robust and Accurate Object Detection via Self-Knowledge Distillation
- Authors: Weipeng Xu, Pengzhi Chu, Renhao Xie, Xiongziyan Xiao, Hongcheng Huang (Shanghai Jiao Tong University)
- Venue/year: the arXiv PDF (v1, 14 Nov 2021) carries no venue line; "ICIP 2022" comes from the task brief, not from the text I read.
- arXiv: 2111.07239
- Code: https://github.com/grispeut/udfa (stated as "will be available"; not checked)

## Problem
Adversarial training for detectors (TOD-AT, class-wise AT, Vanilla-FA) loses clean AP versus standard fine-tuning; the best prior (Det-AdvProp) gets only a small clean gain, and in the authors' hands fails to beat the pretrained detector when corruption augmentation is added.

## Method
Fine-tune a pretrained detector (student, initialised from the teacher) where the **teacher is the frozen pretrained detector itself** (self-distillation), with three feature-alignment terms on FPN features (3 levels), using the L2 distance with fore/background decoupling (DeFeat-style masks M from GT boxes; weights alpha_fg=1, beta_bg=6 default):
- L_fea3 = ||S(x_clean) - T(x_clean)|| : student on CLEAN vs frozen teacher on CLEAN (the new term).
- L_fea1 = ||S(x_adv) - T(x_clean)|| : student on ADVERSARIAL vs teacher on clean (KDFA).
- L_fea2 = ||S(x_adv) - S(x_clean)|| : student adv vs student clean, stop-grad on the clean branch (SSFA, SimSiam style).
- L_fea = gamma*L_fea3 + L_fea1 + L_fea2; gamma=1 is UDFA, gamma=0 is Vanilla-FA.
- Total: L = lambda*(L_cls+L_loc)(x_clean) + (1-lambda)*(L_cls+L_loc)(x_adv) + mu*L_fea. Task losses on BOTH clean and adversarial inputs. Stated lambda,mu = 0.5, 1.0.
- Distillation is on **features only** (FPN maps), not on class scores or boxes. Authors argue L_fea1 <= L_fea2 + L_fea3 (triangle inequality) and that adding L_fea3 removes a conflict in Vanilla-FA because S(x_clean) drifts.
- Optionally "UDFA with AdvProp": auxiliary BN for adversarial inputs (adv batch, adv features, adv losses), main BN for clean inputs and for inference (Algorithm 1).

## Experimental Setup
- Detectors: GFLV1/GFLV2 (ResNet-18/34/50), Faster R-CNN (ResNet-18/34/50), via MMDetection; ImageNet-pretrained backbones, pretrained detector = teacher.
- Attack: PGD, L-inf eps=8/255, whole-image perturbation (NOT a patch), loss = cls+loc; training uses PGD-1 with step 2/255; testing PGD-1/2/4 (adv AP = mean of 1,2,4), plus steps up to 8 in Table 6.
- Data: PASCAL VOC 07+12 (test VOC07), COCO train2017 / minitrain2017 (25K), natural-corruption benchmark (15 corruptions x 5 severities). SGD lr 1e-2, 12 epochs (VOC, each image sampled 3x per epoch); COCO 36 epochs.

## Results
| Setting | Pretrained (PRE) | STD fine-tune | Det-AdvProp | UDFA | Source |
|---|---|---|---|---|---|
| VOC GFLV2-R18 clean AP / AP50 | 51.1 / 74.6 | 50.1 / 72.5 | 51.4 / 73.8 | 52.2 / 74.8 | Table 1 |
| VOC GFLV2-R18 adv AP (PGD mean) | 5.9 | 7.2 | 8.1 | 12.4 | Table 1 |
| VOC GFLV2-R34 clean AP / adv AP | 54.9 / 7.2 | 53.9 / 8.5 | 55.8 / 10.3 | 56.1 / 14.8 | Table 1 |
| Vanilla-AT / TOD-AT / Vanilla-FA clean AP (GFLV2-R18) | | | | 48.7 / 48.7 / 49.4 | Table 1 |
| With AdvProp aux-BN, GFLV2-R18 clean AP / adv AP | 51.1 / 5.9 | 50.1 / 7.2 | 51.4 / 8.1 | 52.9 / 9.1 | Table 3 |
| Same, GFLV2-R34 | 54.9 / 7.2 | 53.9 / 8.5 | 55.8 / 10.3 | 57.3 / 10.6 | Table 3 |
| Faster R-CNN R18 clean AP | 48.5 | 47.4 | 48.5 | 50.8 | Table 4 |
| COCO val2017 GFLV2-R34 AP (clean) | 39.7 | 38.6 | 40.1 | 41.8 | Table 5 |

- Clean accuracy: **yes, it improves over the pretrained teacher** (+1.0 to +2.2 AP in the main tables, +2.1 on COCO val AP). Plain STD fine-tuning *loses* 1.0-1.9 AP versus PRE, which mirrors our 1.2-point cost for the patch-free fine-tune.
- Ablation (Table 2; GFLV2-R18 Vanilla-FA 49.4 clean AP -> UDFA 52.2): decoupled fg/bg features add 1.0-1.4 clean AP; the gamma=1 clean-teacher branch adds a further 2.1-2.8 over Vanilla-FA.
- The abstract's "+2.2 AP over teacher" corresponds to GFLV2-R50 in Table 3 (55.8 vs 53.6, UDFA with aux BN).
- Robustness is still tiny in absolute terms (adv AP 6-15 vs clean 50+); robustness gains over Det-AdvProp are small (+0.3 to +1.0 AP in Table 3).

## Adaptive-Attack Evaluation
White-box PGD (1/2/4 steps, up to 8 in Table 6) against the final fine-tuned model, using the detector's own cls+loc loss, so it is adaptive in the sense of attacking the deployed weights. No multi-restart, no AutoAttack-style ensemble, no gradient-masking checks, no patch attack, no transfer evaluation. Only 1-8 steps is weak. Adversarial gains shrink as steps grow (Table 6).

## Cost
Per step: teacher forward (clean) + student forward on clean and adversarial inputs + one PGD-1 generation (one extra forward/backward) = roughly 3-4x a standard step; VOC images sampled 3x per epoch, 12 epochs; COCO 36 epochs. No GPU-hours reported in the text I read (the Appendix referenced for PGD-step tables was not in the arXiv text). Hardware not stated beyond "SJTU GPUs".

## Relevance to the Project
- Closest published match to our fallback: a frozen copy of the pre-trained detector distills into the student *on clean inputs while the student also trains on attacked inputs*, and the paper reports clean AP above the pretrained model, not below. Our hardened model loses 3.7 clean COCO AP50 vs 1.2 for patch-free fine-tune; UDFA's own STD baseline loses 1.0-1.9 AP, so the paper's "clean gain" is relative to a fine-tune that also drifts. That supports a distillation term as the cure for both the patch-specific and the generic fine-tune drift.
- The term that matters most for our drift is L_fea3 (student-clean vs teacher-clean). It is the only term acting on our clean cost; L_fea1/L_fea2 are about consistency under attack and may reduce robustness gain in our patch setting (untested).
- Distillation here is on features, not outputs. KDAT (our note) distils class outputs too; for a one-to-one head output distillation is the more natural fit (see below).
- Our model already uses patch-mixed BN statistics and reacts badly to clean BN re-estimation. UDFA's aux-BN variant (Table 3) is what they use to get the best clean AP; see AdvProp note for the interaction.
- Blend: UDFA pulls the student toward the teacher in function space; weight blending pulls toward it in weight space. They are complementary but redundant in direction; the blend should need a larger weight on the hardened model after UDFA (untested).

## Bad Triangle Plugin Fit
- Add to the patch fine-tune loop: frozen YOLO26n teacher (eval mode, no grad), loss = existing patched-batch detection loss + w_clean * det loss on clean batch + mu * feature MSE on neck outputs (the 3 P3/P4/P5 maps feeding the head) between student(clean) and teacher(clean), foreground-weighted via person-box masks (alpha_fg=1, beta_bg=6 as a start).
- YOLO26 one-to-one head: feature distillation does not touch the head's assignment, so it maps cleanly. For the output side, distill the one-to-one head's raw per-anchor class logits on the teacher's clean-input predictions (soft MSE/KL on person score at matched anchor locations; same grid, so no matching needed since the student and teacher share the architecture). Do NOT match boxes via NMS-style assignment; the shared grid makes per-location regression targets available.
- The adv branch maps to "student on patched image vs teacher on the clean version of the same image" (L_fea1), which is easy for us: same image with/without pasted patch. L_fea2 needs one extra student forward on the clean image (already needed for the clean loss).
- Cost: one frozen teacher forward and one extra clean student forward per step; about +50-80% over the current patched-only run. Within 3.5-5 units -> roughly 5.5-8 units per run (estimate, not measured).

## Open Questions
- Does feature distillation on clean inputs keep our -3.7 clean cost down without hurting the 30.8-point damage cut? The paper's whole-image L-inf attack is a different threat model from a universal patch.
- Which term does the work for us: L_fea3 alone, or all three? The paper ablates gamma but not removing L_fea1/2 individually.
- Is the benefit partly just that the teacher regularises a short fine-tune (their STD fine-tune also drops AP)? A "teacher-only, no patch" control would tell.
- Does UDFA's gain survive on a COCO-pretrained, already well-trained YOLO26n, versus ImageNet-pretrained GFL backbones fine-tuned from a weaker detector? The teacher there was trained with a 1x schedule while students got 3x (Table 5 setup) - more training compute for students, a confound for the clean gain.
- Aux-BN vs our patch-mixed single BN (see AdvProp).

## Evidence Confidence
pdf_verified for text, equations, Tables 1-7 (full text read). NOT read: Appendix A/B (PGD-step tables, per-class results) because they are not in the arXiv text; code not inspected; no cost numbers in the paper. The venue (ICIP 2022) is not stated in the PDF.

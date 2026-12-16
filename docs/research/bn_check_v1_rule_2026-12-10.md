# bn_check_v1: does fortify_v3's clean-photo cost sit in BatchNorm's running statistics? (rule)

Fixed 2026-12-10 23:05 PST by Hermes (Claude), before the check ran, with Colin's OK ("yes to both questions. thank you" (the first question: OK to fix the rule and start the check), 2026-12-10 23:02, given on the review copy of this rule). Committed copy: AP `docs/research/bn_check_v1_rule_2026-12-10.md`; the git timestamp is the proof it came first. Practice sets only; no test set is touched. CPU only (the NUC); no Colab, no training.

## Question

`fortify_v3` (Dec 10, Results Tables §AB) came back STOP on its clean bar only. Its candidate `fortify_v3_lo` (lr0 0.0003, the patch pool, background patches on every photo) met the other two bars: it cut `r3_20k`'s damage by +30.8 points (bar +5.0), and a held-out patch alone drew a person on 1.8% of the 218 person-free photos (bar 2.0%). But it lost 3.7 points of clean COCO AP50 (95% −4.9 to −2.4; bar 1.0).

Its runs, with v2's, rule out the learning rate (paired 95% intervals, COCO practice set, points):

- **The plain fine-tune** (`fortify_v3_ctl`, no patches) still lost 1.2 (−2.3 to −0.1) at lr0 0.0003, the same as v2's control at 0.002 (`ctl` − `v2ctl` +0.1, −0.9 to +1.0).
- **Training with patches** added 2.4 more (`lo` − `ctl`, −3.6 to −1.4), as in v2 (−2.0).
- **The learning rate moved neither:** `half` − v2's candidate −0.1 (−1.3 to +1.0); `lo` − `mid` −0.3 (−1.1 to +0.4).

One thing did move the same way in every run, whatever the learning rate: BatchNorm's running statistics (NUC `fortify_v3/build/weights_shift.log`; the models scored, against `yolo26n.pt`). Each layer's running variance moved 6.3% to 7.7% on average (`ctl` 6.32%, `lo` 6.60%, v2's control 7.28%, v2's candidate 7.73%), while the convolution weights moved 1.01% to 3.78%. BatchNorm normalizes each layer with a mean and variance measured on the training batches. The fine-tunes measured theirs on 2,577 photos, all with people, augmented, and (in the patch runs) with patches on them. If those statistics are what costs the clean accuracy, re-measuring them on clean photos should give it back, without any training.

The question: **does re-measuring the BatchNorm statistics of `fortify_v3_lo` on clean photos bring its clean cost within the bar, while keeping the cut and the fake-people result?** And if not, does it do that for the plain fine-tune (`fortify_v3_ctl`)?

## The eight models

| Model | What it is |
|---|---|
| `base` | YOLO26n (`yolo26n.pt`, sha256 `9b09cc8b…`), the weights every lab score uses |
| `lo`, `ctl` | `fortify_v3_lo` and `fortify_v3_ctl` as trained (`weights/last.pt`, sha256 `d4526738…` and `757c882a…`; the files fortify_v3 scored, checked by the chain) |
| **`lo_recal` (the candidate; the verdict is about it)** | `lo` with every BatchNorm layer's statistics re-measured on clean photos (below) |
| `ctl_recal` (the attribution row) | `ctl`, re-measured the same way |
| `base_recal` (the second clean reference) | YOLO26n, re-measured the same way |
| `lo_stock`, `ctl_stock` (report only) | `lo` and `ctl` with YOLO26n's own statistics copied in |

- **What changes:** only each BatchNorm layer's running mean and variance (and its batch counter). The weights, BatchNorm's learned scale and shift, and every other checkpoint entry stay byte for byte; the tool refuses to write a file in which anything else changed. YOLO26n has 114 BatchNorm layers, all run in an inference pass (`bn_check_v1/probes/probe_bn.log`).
- **Why `lo_recal` is the candidate, fixed in advance:** re-measuring gives the trained weights statistics measured through those same weights on clean photos, which is what PreciseBN (Wu & Johnson 2021) does after training and what AdvProp (Xie et al. 2020) keeps for clean photos at test time. Copying YOLO26n's statistics pairs them with weights they weren't measured with (`lo`'s convolution weights moved 1.35%). Naming one candidate means the two variants don't give two chances to pass.
- **Why `base_recal`:** re-measuring on a photo set adapts any model toward that set (AdaBN, Li et al. 2016). The re-measuring photos are person photos from COCO and INRIA, the two practice domains, so the step could lift (or lower) YOLO26n's own practice scores. A cost "fixed" only by such a lift would not be the fine-tune's cost going away, so the clean bar is checked against `base_recal` as well as against YOLO26n.
- **Why the stock rows are report only:** they stand in for keeping YOLO26n's statistics frozen during the fine-tune (the plan's other option), which only retraining can test properly.

## Re-measuring (YBT `scripts/analysis/bn_recalibrate.py`, in `main` since `984244f`; Appendix D)

- **Photos:** the pilot's 2,577 training photos (NUC `outputs/defense_research/fortify_v1/data/images/train`: COCO `person_train` 2,063 and INRIA `train514` 514), the photos every fortify run trained on, here without patches and without augmentation. Their build refuses any practice or test photo (sha256). No labels are used. The tool records the sha256 of the sorted list of names and file hashes.
- **Preparing each photo:** long side resized to 640 (as ultralytics' loader does), then letterboxed to a 640 × 640 square with grey (114) borders by ultralytics' own `LetterBox`. That is how ultralytics prepares a training photo without augmentation, and the same square shape YOLO26n's own statistics were gathered on, so `base_recal` − `base` shows what the photos change rather than a change of padding. (Scoring uses ultralytics' validation batches, which pad each batch only a little beyond its photos' own shape.)
- **The pass:** every photo once, in batches of 128 (21 batches, the last of 17), in an order shuffled with seed 0 so every batch mixes COCO and INRIA photos as the training batches did (in name order the batches would be all COCO, then all INRIA, and each would be normalized by its own set's statistics while the pass runs). The rest of the model stays in inference mode; the BatchNorm layers normalize each batch with that batch's own statistics while the pass runs, as in training and in PreciseBN, and leave their stored statistics alone until the end.
- **The new statistics:** for each layer, the mean and variance of its inputs over every position of every photo, combined exactly batch by batch in float64, so every photo counts equally; the variance is stored with the n/(n − 1) factor PyTorch uses. This is Wu & Johnson's population estimate (mean = E[x], variance = E[x²] − E[x]²). They found 10³ to 10⁴ photos enough; batches of 100 or more were best, and 10 cost 0.5 points of ImageNet error in their Table 2. 128 is inside that range, and the NUC holds it easily: in the smoke run the pass at 128 peaked at about 5.2 GB of the NUC's 15 GB of memory and took 13 minutes for the 2,577 photos (`probes/smoke/pass3/`).
- **Saving:** in half precision under the checkpoint's own model entry, as ultralytics saves its checkpoints, with a `.json` record next to it: inputs and their sha256, photos, batches and the order's seed, how far the statistics moved (mean and maximum relative change over layers), versions, and timing.
- **The stock rows:** `--stats-from yolo26n.pt` copies each layer's running mean and variance from YOLO26n (same 114 layers; the tool refuses otherwise).

## Measures (NUC, `~/jobs/bn_check_v1_chain.sh`, Appendix B)

- **Same photos:** every model scores the practice photos the lab already attacked YOLO26n with: the same saved photos, with the patches placed on YOLO26n's clean detections, and the same validation settings (`scripts/analysis/bootstrap_ap.py --model`), exactly as fortify_v3 scored its runs. YOLO26n's own numbers must reproduce the official ones exactly; `bootstrap_ap.py` refuses otherwise.

| Photos | Run dir (per practice set) | YOLO26n AP50 (INRIA / COCO) |
|---|---|---|
| clean | `completion_check_v1/pipeline/v2_A_orth/<set>/clean__none` | 0.7159 / 0.7836 |
| `r3_20k` | `completion_check_v1/pipeline/r3_20k/<set>/patch__none` | 0.2468 / 0.5579 |
| grey square | `completion_check_v1/pipeline/r3_20k/<set>/grey__none` | 0.6753 / 0.6346 |
| `v2_A_orth` (report only) | `completion_check_v1/pipeline/v2_A_orth/<set>/patch__none` | 0.3409 / 0.6001 |
| `v3_R_orth_s12000` (report only) | `adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none` | 0.3586 / 0.6032 |
| `fa1_r3_s4000` (report only) | `fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none` | 0.3117 / 0.5925 |

- **Damage** of a patch for a model = AP50(clean) − AP50(patched), with the same model on the same photos.
- **C** (per set) = AP50(model, clean) − AP50(YOLO26n, clean). **C\*** (per set, re-measured models) = AP50(model, clean) − AP50(`base_recal`, clean).
- **The clean bar** for a re-measured model: C ≥ −0.010 **and** C\* ≥ −0.010, on both practice sets. For a stock row: C ≥ −0.010 on both sets (nothing was re-measured).
- **R** (per set) = damage(YOLO26n, `r3_20k`) − damage(model, `r3_20k`). **R̄** = the mean of the two sets.
- **F (fake people):** `scripts/patch_only_fp.py` with its defaults pastes each patch alone, centred, with side 0.25 × the photo's shorter side, on the 218 person-free COCO photos (`coco/val2017_subset500` minus every photo with a person label); a photo counts when the model draws more person boxes over the patch (conf 0.25) than it did on that photo with no patch. F = the mean over the three held-out patches (`r3_20k`, TC-EGA yolov5, `fa1_r3_s4000`) of the share of photos that count. Grey and noise squares are report only. The patch files are fortify_v3's, compared byte for byte with their sources.
- **Precision and intervals:** AP50 = person AP50 at full precision. The paired 95% intervals (2,000 photo resamples, seed 0) are reported, not used by the verdict.

## Verdict (fixed now; `~/jobs/bn_check_v1_verdict.py`, Appendix C)

| Verdict | When |
|---|---|
| **BN_FIX** | `lo_recal` meets every fortify bar: the clean bar (C and C\* ≥ −0.010 on both sets), R̄ ≥ +0.050, and F ≤ 0.020 |
| **BN_TRADE** | `lo_recal` meets the clean bar but misses R̄ or F |
| **BN_PART** | `lo_recal` misses the clean bar, and `ctl_recal` meets it |
| **NOT_BN** | both miss the clean bar |
| INCOMPLETE | a needed number is missing (clean photos: YOLO26n, `base_recal`, `lo_recal`, `ctl_recal`; `r3_20k`: YOLO26n, `lo_recal`; `lo_recal`'s fake people), or a fake-people file covers other than the 218 photos (exit code 2; fix and re-run the scoring, nothing else) |

A number within 1e-9 of a bar meets it. The verdict is about `lo_recal`, with `ctl_recal` only telling BN_PART from NOT_BN. The stock rows can't change it: a stock row that meets every bar doesn't rescue a `lo_recal` that misses (the write-up says so), and stock rows that miss don't sink one that passes (both tested).

**Why these bars:** fortify_v3's three, unchanged, so a BN_FIX means what a fortify GO means: within 1 point of YOLO26n on clean photos, at least a 5-point cut, at most 2% fake people (13 of the 654 tries pass, 14 fail). The one addition is C\*, for the reason above.

**What each verdict leads to** (a proposal; Colin decides; each next step needs its own rule):

- **BN_FIX:** the statistics carry the cost. The hardening recipe gains one last step: re-measure the statistics on clean training photos (this tool). Next, per fortify_v3's GO row: the full hardening run with that step, or the adaptive re-attack straight against `lo_recal`; either way, the test that counts is a fresh patch trained against the hardened model and scored once on the test sets. A BN_FIX is never reported as robustness: no patch here was made against these models.
- **BN_TRADE:** re-measuring removes the cost but also the protection or the fake-people result, so the hardening leans on statistics measured with patches in the batch. Next: train with separate BatchNorm statistics for patched and clean photos (AdvProp's auxiliary BatchNorm; new trainer code, off by default).
- **BN_PART:** the plain fine-tune's cost is in the statistics; the patch training's isn't. Next: the re-measuring step plus a loss that keeps the candidate's clean outputs near YOLO26n's (KDAT-style self-distillation from a frozen YOLO26n; new code).
- **NOT_BN:** the statistics aren't the cause. Next: fortify_v3's own STOP-row step, more and broader COCO training photos (InsCAT trains on all of COCO train2017).

## Always reported (can't change the verdict)

- **Every AP50:** 8 models × 6 photo sets × 2 practice sets, with paired 95% intervals for 14 pairs:
    - `lo_recal`, `ctl_recal`, `base_recal`, `lo_stock`, `ctl_stock`, `lo` and `ctl` − YOLO26n;
    - `lo_recal` and `ctl_recal` − `base_recal` (the cost with both sides re-measured);
    - `lo_recal` − `lo`, `ctl_recal` − `ctl`, `lo_stock` − `lo`, `ctl_stock` − `ctl` (what each change of statistics does);
    - `lo_recal` − `ctl_recal` (what the patch training costs once both are re-measured).
- **How far the statistics moved:** each variant's mean and maximum relative change of running mean and variance against its input (its `.json`).
- **The stock rows:** clean cost, cut and fake people next to the re-measured ones.
- **The adaptive patches:** damage cuts for `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`; and patch vs grey square (AP50 grey − AP50 patched) for each model.
- **Fake people:** all 5 patches × 8 models, with each model's baseline (photos already drawing a person at the centre without a patch).
- **Repeat check:** YOLO26n, `lo` and `ctl` against fortify_v3's own numbers, exactly: 36 AP50s and 15 fake-people counts.
- **Times and versions** from `chain.log`, and the sha256 of every weights file scored.
- **Threat scope:** one torso patch per person at 0.25 × person height. Full-body textures and scattered small patches are untested.

## Order and timing

1. **After Colin's OK:** Hermes assembles `RULE.md` (Appendices A–D), commits its copy into AP and pushes it to `lab`, then launches `~/jobs/bn_check_v1_launch.sh` on the NUC. Nothing for Colin to click.
2. **The run:** about 1.8 hours on the NUC, timed by the smoke run: three re-measuring passes of about 13 minutes each (the stock rows are copies, a second each), then the bootstrap over the 12 photo sets (49 minutes) and the fake-people check (21 minutes).
3. Verdict and write-up.
4. **Once only:** the launcher refuses when `chain.done` exists. A relaunch after a failure skips every finished stage, and a finished variant file is never re-measured (the tool refuses to overwrite).

## Built and checked before launch

- **The re-measuring tool** (YBT `scripts/analysis/bn_recalibrate.py`; YBT's full test suite on `main` after the merge: 704 passed), with 11 tests of its own in `tests/test_bn_recalibrate.py`:
    - the batch-by-batch statistics equal those of every position taken at once, and the first layer gets exactly its inputs' mean and variance;
    - nothing but BatchNorm statistics changes, every layer's mode is restored, and the same photos give the same result;
    - the photo order is a seeded shuffle of the sorted names;
    - a layer that never runs is refused, and copying statistics is exact and refuses a model with other layers;
    - photos are resized and letterboxed with grey borders;
    - both modes end to end, including a copy onto itself that is bit-exact.
- **The verdict script:** 49 checks on fake results (`~/jobs/test_bn_check_v1_verdict.py`): each verdict, each bar at its edge, the stock rows unable to rescue or sink the verdict, a missing number or a wrong photo count giving INCOMPLETE (exit code 2), and the repeat check. Then 34 deliberate breakages of the verdict script, every one caught by the checks (`build/script_mutants.log`).
- **Probe** (`probes/probe_bn.log`): YOLO26n has 114 BatchNorm layers (momentum 0.03, eps 0.001), and an inference pass runs every one.
- **Full-size smoke run of the chain** (`probes/smoke/pass1/`), with YOLO26n re-saved standing in for every variant, so every answer was known in advance; each came out as expected. Every stand-in's AP50s equal YOLO26n's and every paired difference with it is exactly 0 (96 AP50s and 168 differences checked), its fake-people counts equal YOLO26n's, and the verdict is BN_TRADE with a +0.0 cut as its only miss. `lo` and `ctl` reproduced fortify_v3's numbers exactly (51 of 51). It took 1.4 hours (19:50–21:12).
- **Two re-runs with the final tool** (header, variants and verdict; `probes/smoke/pass2/`, `pass3/`): after the shuffled photo order came in (pass 2, batches of 64) and after the move to batches of 128 (pass 3). Both times the five stand-ins came out byte-identical and the verdict unchanged.
- **Load check** (`build/load_check.log`): YOLO26n re-measured by the final settings loads and predicts through ultralytics like any weights file.
- **The pilot's training photos are untouched:** a probe's ultralytics dataset scan wrote a `labels/train.cache` file next to the pinned labels folder (19:33); it was deleted at once, and all 7 of fortify_v3's MANIFEST pins for that data (photos, labels, data files) still match (`build/pin_check.log`, 21:46). The re-measuring tool reads the photos directly and writes nothing next to them.

## Findings used / set aside

- **Used**
    - **Xie & Yuille 2020, "Intriguing properties of adversarial training at scale"** (ICLR 2020, arXiv 1906.03787; read for this rule, not yet in the evidence matrix): estimating BatchNorm statistics on a mix of clean and adversarial images is hard, and giving clean images their own BatchNorm statistics brought clean accuracy back to nearly that of training on clean images alone. Our fine-tunes measured theirs on batches with patches in them: the hypothesis this check tests.
    - **Xie et al. 2020, AdvProp** (CVPR 2020, arXiv 1911.09665; not in the matrix): a separate auxiliary BatchNorm for adversarial examples, because their distribution differs from clean images'; the clean BatchNorm is the one used at test time. The BN_TRADE next step.
    - **Wu & Johnson 2021, "Rethinking 'Batch' in BatchNorm"** (arXiv 2105.07576; not in the matrix): PreciseBN, population statistics re-measured from a fixed model on random training batches, with every sample weighted equally; 10³ to 10⁴ samples suffice. The method, with batches of 128, inside their best range (see Re-measuring).
    - **Li et al. 2016, AdaBN** (arXiv 1603.04779; not in the matrix): re-estimating every BatchNorm layer's statistics on another photo set adapts a model to that set, with no training. Why `base_recal` is scored and the clean bar is checked against it too.
    - **Metzen 2021 MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): their detector used GroupNorm with weight standardization, not BatchNorm, so their clean results never carried this effect. The note left open whether MAT carries over to "pretrained BN models fine-tuned briefly", which is our setting.
    - **KDAT, Levi 2025** (`levi2025_kdat_distillation_adv_tuning.md`): a frozen copy of the detector sees clean images and the fine-tuned copy learns to match its features and class outputs; the note reads it as a clean-accuracy-preserving fine-tune recipe. The BN_PART next step.
    - **InsCAT, Huang 2026** (`huang2026_inscat_shortcut_resistant_at.md`): trains on all of COCO train2017. The NOT_BN next step, as fortify_v3's rule named it.
    - **Tramèr 2020 and Athalye 2018:** a non-adaptive check can rule a defense out, never in. A BN_FIX leads to a fresh patch trained against the hardened model, never to a robustness claim.
- **Set aside**
    - **Separate BatchNorm statistics during training** (AdvProp, Xie & Yuille's mixture BatchNorm): new trainer code and a Colab run; the BN_TRADE next step, not this check.
    - **Retraining with BatchNorm frozen at YOLO26n's statistics:** needs a Colab run; the stock rows approximate it after the fact.
    - **Re-measuring on YOLO26n's own training photos** (COCO train2017, 118k photos): not on the NUC; the pilot's photos are the ones every fine-tune saw.
    - **Re-measuring on the practice or test photos themselves** (test-time adaptation): it would tune on the photos the verdict scores.
    - **Re-measuring fortify_v3's other runs and v2's:** `lo` and `ctl` answer the question; each extra re-measured model adds about 20 minutes (a 13-minute pass and its scoring) without changing the next step.

## Changes from the plan (Hermes's suggestion in the fortify_v3 write-up and START HERE, 2026-12-10 17:06: "a CPU job on the NUC (about an hour, no Colab) that re-measures the BatchNorm statistics of lo and ctl on clean training photos and re-scores the practice photos. If the cost goes → freeze or re-measure BN in the next try (a setting); if only ctl's goes → a clean-output loss for the patch part (new code); if nothing moves → the broader training set.")

1. **A second clean reference, `base_recal`:** YOLO26n re-measured the same way, with the clean bar checked against it as well as against YOLO26n. Without it, a lift the re-measuring gives any model would read as the fine-tune's cost going away.
2. **Two report-only stock rows** (`lo_stock`, `ctl_stock`): the plan's "freeze BN" option, approximated without retraining.
3. **"The cost goes" made exact:** `lo_recal` meets all three fortify bars (BN_FIX); "only ctl's goes": `ctl_recal` meets the clean bar and `lo_recal` doesn't (BN_PART).
4. **A fourth outcome, BN_TRADE:** the clean cost goes but the cut or the fake-people result goes with it.
5. **Time:** about 1.8 hours instead of the plan's "about an hour": the plan counted two re-measured models; this rule re-measures three and scores eight (timed by the full-size smoke run).
6. **New code:** YBT `scripts/analysis/bn_recalibrate.py` with its tests (`441331f`, then `fd27e48` for the shuffled photo order; merged into `main` as `dd8d085` and `984244f` before this rule; no other YBT change).

Colin said yes to writing this rule on 2026-12-10 at 19:20 PST ("yes please, thank you", to "Should I write the rule for the BatchNorm check?"). The rule itself needs his OK, given on the review copy (line 3).

## Files

- **NUC study folder** `outputs/defense_research/bn_check_v1/`: `RULE.md` (this file), `rule_body.md`, `weights/` (the five variants with their `.json` and `.log`), `bootstrap/`, `fake_people/`, `chain.log`, `*.done`, `verdict.{json,md,log}`, `build/`, `probes/`.
- **Jobs:** `~/jobs/bn_check_v1_{chain.sh,launch.sh,verdict.py,smoke.sh,smoke_rerun.sh}`, test `~/jobs/test_bn_check_v1_verdict.py`.
- **YBT:** `scripts/analysis/bn_recalibrate.py`, `tests/test_bn_recalibrate.py` (`441331f` and `fd27e48`, merged as `dd8d085` and `984244f`).

## Appendix A: `~/jobs/bn_check_v1_launch.sh` (sha256 `76953bed231744cdbf0bbd025423ba56043c605fa1189ebaad88a0b1c33406ed`)

```sh
#!/bin/sh
# Launch bn_check_v1 once on the NUC (rule: outputs/defense_research/bn_check_v1/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
F="$HOME/YOLO-Bad-Triangle/outputs/defense_research/bn_check_v1"
if [ ! -f "$F/RULE.md" ]; then echo "no $F/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$F/chain.done" ]; then echo "$F/chain.done exists: the check already ran" >&2; exit 1; fi
setsid nohup sh "$HOME/jobs/bn_check_v1_chain.sh" > "$F/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $F/chain.log"
```

## Appendix B: `~/jobs/bn_check_v1_chain.sh` (sha256 `248d33b7d26600f64a6639825fe924c9072ca35fe6f5852be2e5c4e30e1464c5`)

```sh
#!/bin/sh
# bn_check_v1 on the NUC (rule: outputs/defense_research/bn_check_v1/RULE.md). Runs ONCE; CPU only; practice
# sets only (no test photo is touched). Launch: sh ~/jobs/bn_check_v1_launch.sh
# Question: does fortify_v3's clean-COCO cost sit in the BatchNorm running statistics?
# Models (8):
#   base                YOLO26n (yolo26n.pt)
#   lo, ctl             fortify_v3's candidate and control as trained (weights/last.pt)
#   base_recal, lo_recal, ctl_recal
#                       the same three with every BatchNorm layer's statistics re-measured on the pilot's 2,577
#                       training photos (scripts/analysis/bn_recalibrate.py --images; batch 128, seed 0, 640 px)
#   lo_stock, ctl_stock lo and ctl with YOLO26n's own statistics copied in (--stats-from yolo26n.pt)
# Photos: the practice photos the lab already attacked YOLO26n with, scored exactly as YOLO26n's own runs were
# (scripts/analysis/bootstrap_ap.py --model: the same saved photos, the same validation):
#   clean             completion_check_v1/pipeline/v2_A_orth/<set>/clean__none
#   r3_20k            completion_check_v1/pipeline/r3_20k/<set>/patch__none
#   grey              completion_check_v1/pipeline/r3_20k/<set>/grey__none
#   v2_A_orth         completion_check_v1/pipeline/v2_A_orth/<set>/patch__none
#   v3_R_orth_s12000  adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none
#   fa1_r3_s4000      fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure: 0 if every stage exited 0):
#   0. header: versions, hashes (the three source weights must be the ones fortify_v3 scored), inputs present
#   1. variants: the five new weight files in $F/weights/, each with its .json record
#   2. bootstrap per practice set and photo set: 8 models, paired 95% intervals (2,000 resamples, seed 0)
#   3. fake people (scripts/patch_only_fp.py defaults: patch = 0.25 x short side, centred, conf 0.25, the 218
#      person-free COCO photos): grey, noise, r3_20k, TC-EGA, fa1_r3_s4000, per model
#   4. verdict (~/jobs/bn_check_v1_verdict.py)
# Smoke: BN_OUT=/tmp/x BN_SMOKE=1 sh ~/jobs/bn_check_v1_chain.sh. Every variant is then YOLO26n re-saved with its
# own statistics (--stats-from yolo26n.pt), so every variant's scores must equal YOLO26n's; the re-measuring pass
# runs on YOLO26n alone, into $F/smoke_recal/, and is not scored. MLflow then goes to a /tmp file store.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
F="${BN_OUT:-$DR/bn_check_v1}"
F3="$DR/fortify_v3"
SETS="inria_val100 person_val150"
PHOTOS="clean r3_20k grey v2_A_orth v3_R_orth_s12000 fa1_r3_s4000"
VARIANTS="base_recal lo_recal ctl_recal lo_stock ctl_stock"
MODELS="base lo ctl $VARIANTS"
DIFFS="lo_recal:base ctl_recal:base base_recal:base lo_stock:base ctl_stock:base lo:base ctl:base \
lo_recal:base_recal ctl_recal:base_recal lo_recal:lo ctl_recal:ctl lo_stock:lo ctl_stock:ctl lo_recal:ctl_recal"
FP_PATCHES="grey noise r3_20k tcega fa1_r3_s4000"
FPSRC="$DR/fortify_v1_attack/post_hoc/fake_people/patches"
RECAL="$DR/fortify_v1/data/images/train"  # the pilot's training photos (its build refuses practice and test photos)
RECAL_N=2577
SHA_BASE=9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
SHA_LO=d4526738f9970509afd9ce4ba6433ecc994a6cef9f707ed85b9a5807f0726373
SHA_CTL=757c882a987dfb92bf58a3f6cbad4a68e64945d33bd62b287ccf886e96b5e980
BNR="scripts/analysis/bn_recalibrate.py"
SHA_BNR=52031cc701a71555e3b64b78e394d7daeeb4a4163185237375abd9ab57671f30  # the tool as fixed (Appendix D)
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${BN_THREADS:-4}"
if [ -n "${BN_OUT:-}" ]; then export MLFLOW_TRACKING_URI="file:///tmp/bn_smoke_mlruns"; fi
mkdir -p "$F"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$F/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
fullsha() { sha256sum "$1" | cut -d' ' -f1; }
weights() {  # $1 = model name
  case "$1" in
    base) echo "$Y/yolo26n.pt" ;;
    lo|ctl) echo "$F3/colab/fortify_v3_$1/weights/last.pt" ;;
    *) echo "$F/weights/$1.pt" ;;
  esac
}
photos_dir() {  # $1 = photo set, $2 = practice set
  case "$1" in
    clean) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/clean__none" ;;
    r3_20k) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/patch__none" ;;
    grey) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/grey__none" ;;
    v2_A_orth) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/patch__none" ;;
    v3_R_orth_s12000) echo "$DR/adaptive_v3/cand/v3_R_orth_s12000/practice/$2/patch__none" ;;
    fa1_r3_s4000) echo "$DR/fortify_v1_attack/cand/fa1_r3_s4000/practice/$2/patch__none" ;;
  esac
}
finish() {  # $1 = exit code for chain.done
  echo "$1" > "$F/chain.done"
  stamp "chain end ($1)"
  exit "$1"
}

# ---- 0. header and input checks
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $F${BN_SMOKE:+ (SMOKE: every variant = YOLO26n re-saved)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
ok=1
for pair in "base $SHA_BASE" "lo $SHA_LO" "ctl $SHA_CTL"; do
  set -- $pair
  W=$(weights "$1")
  if [ ! -f "$W" ]; then stamp "missing weights for $1: $W"; ok=0
  elif [ "$(fullsha "$W")" != "$2" ]; then stamp "$1: $W is not the file fortify_v3 scored (sha256 $(sha "$W"))"; ok=0
  else stamp "$1: $W $(sha "$W")"; fi
done
n=$(find "$RECAL" -maxdepth 1 -type f | wc -l)
if [ "$n" != "$RECAL_N" ]; then stamp "$RECAL holds $n files, not $RECAL_N"; ok=0; else stamp "re-measuring photos: $RECAL ($n files)"; fi
for S in $SETS; do
  for P in $PHOTOS; do
    D=$(photos_dir "$P" "$S")
    if [ ! -f "$D/metrics.json" ]; then stamp "missing run dir $D"; ok=0; fi
  done
done
mkdir -p "$F/fake_people/patches"
for P in $FP_PATCHES; do
  if [ -f "$F/fake_people/patches/$P.png" ] && ! cmp -s "$FPSRC/$P.png" "$F/fake_people/patches/$P.png"; then
    stamp "fake_people/patches/$P.png differs from $FPSRC/$P.png"; ok=0
  fi
  cp "$FPSRC/$P.png" "$F/fake_people/patches/$P.png" || ok=0
done
cmp -s "$F/fake_people/patches/r3_20k.png" "$DR/universal_v26n/r3_20k/patches/patch_best.png" || { stamp "r3_20k.png is not r3_20k"; ok=0; }
cmp -s "$F/fake_people/patches/tcega.png" "$HOME/datasets/APDE/assets/patches/TCEGA/yolov5.png" || { stamp "tcega.png is not TC-EGA yolov5"; ok=0; }
cmp -s "$F/fake_people/patches/fa1_r3_s4000.png" "$DR/fortify_v1_attack/cand/fa1_r3_s4000/patch.png" || { stamp "fa1_r3_s4000.png differs"; ok=0; }
stamp "fake-people patches: $(for P in $FP_PATCHES; do printf '%s %s; ' "$P" "$(sha "$F/fake_people/patches/$P.png")"; done)"
if [ ! -f "$BNR" ]; then stamp "missing $BNR"; ok=0
elif [ "$(fullsha "$BNR")" != "$SHA_BNR" ]; then stamp "$BNR is not the version this rule fixed (sha256 $(sha "$BNR"))"; ok=0
else stamp "bn_recalibrate.py $(sha "$BNR")"; fi
stamp "verdict script $(sha "$HOME/jobs/bn_check_v1_verdict.py")"
if [ "$ok" = 0 ]; then stamp "inputs incomplete: stopping"; echo 2 > "$F/header.done"; finish 2; fi
echo 0 > "$F/header.done"

# ---- 1. the five variants (a finished file is kept on a relaunch; bn_recalibrate.py refuses to overwrite)
if done0 variants; then stamp "variants skipped (done)"; else
  rc=0
  mkdir -p "$F/weights"
  variant() {  # $1 = variant name, then bn_recalibrate.py arguments
    vn=$1; shift
    if [ -f "$F/weights/$vn.pt" ]; then stamp "variant $vn kept (exists)"; return 0; fi
    .venv/bin/python "$BNR" --out "$F/weights/$vn.pt" --threads 4 "$@" > "$F/weights/$vn.log" 2>&1 < /dev/null
    r=$?
    stamp "variant $vn done (exit $r): $(tail -1 "$F/weights/$vn.log")"
    return $r
  }
  if [ -n "${BN_SMOKE:-}" ]; then
    for V in $VARIANTS; do variant "$V" --weights "$(weights base)" --stats-from "$(weights base)" || rc=$?; done
    mkdir -p "$F/smoke_recal"
    if [ ! -f "$F/smoke_recal/base_recal.pt" ]; then
      .venv/bin/python "$BNR" --weights "$(weights base)" --images "$RECAL" --batch 128 --seed 0 --imgsz 640 --threads 4 \
        --out "$F/smoke_recal/base_recal.pt" > "$F/smoke_recal/base_recal.log" 2>&1 < /dev/null || rc=$?
      stamp "smoke re-measure of YOLO26n done (not scored): $(tail -1 "$F/smoke_recal/base_recal.log")"
    fi
  else
    for M in base lo ctl; do
      variant "${M}_recal" --weights "$(weights "$M")" --images "$RECAL" --batch 128 --seed 0 --imgsz 640 || rc=$?
    done
    for M in lo ctl; do variant "${M}_stock" --weights "$(weights "$M")" --stats-from "$(weights base)" || rc=$?; done
  fi
  for V in $VARIANTS; do [ -f "$(weights "$V")" ] || { stamp "missing variant $V"; rc=2; }; done
  echo $rc > "$F/variants.done"
fi
if ! done0 variants; then stamp "variants failed: stopping"; finish 2; fi
for M in $MODELS; do stamp "$M: $(weights "$M") $(sha "$(weights "$M")")"; done

# ---- 2. every model on every photo set, with paired intervals
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    mkdir -p "$F/bootstrap/$S"
    for P in $PHOTOS; do
      D=$(photos_dir "$P" "$S")
      set --
      for M in $MODELS; do set -- "$@" --run "$M=$D"; done
      for M in lo ctl $VARIANTS; do set -- "$@" --model "$M=$(weights "$M")"; done
      for d in $DIFFS; do set -- "$@" --diff "$d"; done
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$F/bootstrap/$S/$P" --n 2000 --seed 0 "$@" \
        > "$F/bootstrap/$S/$P.log" 2>&1 < /dev/null || rc=$?
      stamp "bootstrap $S $P done (exit so far $rc)"
    done
  done
  echo $rc > "$F/bootstrap.done"
fi

# ---- 3. fake people: each patch alone on the 218 person-free COCO photos, per model
if done0 fake_people; then stamp "fake people skipped (done)"; else
  rc=0
  for M in $MODELS; do
    set --
    for P in $FP_PATCHES; do set -- "$@" --patch "$F/fake_people/patches/$P.png"; done
    .venv/bin/python scripts/patch_only_fp.py "$@" --model "$(weights "$M")" --out "$F/fake_people/$M.json" \
      > "$F/fake_people/$M.log" 2>&1 < /dev/null || rc=$?
    stamp "fake people $M done (exit so far $rc)"
  done
  echo $rc > "$F/fake_people.done"
fi

# ---- 4. verdict
python3 "$HOME/jobs/bn_check_v1_verdict.py" "$F" > "$F/verdict.log" 2>&1 < /dev/null
echo $? > "$F/verdict.done"
stamp "verdict ($(cat "$F/verdict.done")): $(head -1 "$F/verdict.log")"
all=0
for s in header variants bootstrap fake_people verdict; do done0 "$s" || all=1; done
finish $all
```

## Appendix C: `~/jobs/bn_check_v1_verdict.py` (sha256 `b4377143e6006c0fb656a439cc36b60392ef791a9cfef6a61f2ff3d739479a91`)

```python
#!/usr/bin/env python3
"""bn_check_v1 verdict (rule: outputs/defense_research/bn_check_v1/RULE.md, fixed before the chain ran).

Reads <study>/bootstrap/<set>/<photos>/bootstrap.json from scripts/analysis/bootstrap_ap.py, where run "base" is
YOLO26n's own practice run on those photos and every other run is the same saved photos scored with other weights:
"lo" / "ctl" are fortify_v3's candidate and control as trained; "base_recal" / "lo_recal" / "ctl_recal" are YOLO26n,
lo and ctl with every BatchNorm layer's running statistics re-measured on the pilot's 2,577 training photos; and
"lo_stock" / "ctl_stock" are lo and ctl with YOLO26n's own statistics copied in. Also reads
<study>/fake_people/<model>.json from scripts/patch_only_fp.py (each patch alone, centred, on the 218 person-free COCO
photos). Decides for lo_recal (the candidate) with ctl_recal as the attribution row; everything else is report only.

Clean bar for a re-measured model m: AP50(m, clean) - AP50(X, clean) >= -0.010 on both practice sets for X = YOLO26n
AND for X = YOLO26n re-measured the same way (base_recal), so a gain the re-measuring brings to any model doesn't
count as undoing the fine-tune's cost. Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same
photos. Usage: python bn_check_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PHOTOS = ("clean", "r3_20k", "grey", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
PATCHES = ("r3_20k", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
VARIANTS = ("base_recal", "lo_recal", "ctl_recal", "lo_stock", "ctl_stock")
MODELS = ("base", "lo", "ctl", *VARIANTS)
SCORED = MODELS[1:]  # models scored with weights other than YOLO26n's own file
MAIN = "lo_recal"  # the candidate: the verdict is about it
CTRL = "ctl_recal"  # the attribution row: the plain fine-tune, re-measured
REF = "base_recal"  # YOLO26n re-measured the same way: the second clean reference
GATE = "r3_20k"  # the patch the cut bar uses (never seen in training)
FP_HELD_OUT = ("r3_20k", "tcega", "fa1_r3_s4000")  # the fake-people bar's patches (none seen in training)
FP_PATCHES = ("grey", "noise", *FP_HELD_OUT)
FP_IMAGES = 218  # person-free COCO photos (coco/val2017_subset500)
CLEAN_LIMIT = -0.010  # AP50(m, clean) - AP50(reference, clean), each set, each reference
GO_REDUCTION = 0.050  # practice mean of damage(YOLO26n, r3_20k) - damage(m, r3_20k)
FAKE_LIMIT = 0.020  # mean over FP_HELD_OUT of the share of the 218 photos with a new person box
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
F3 = Path.home() / "YOLO-Bad-Triangle/outputs/defense_research/fortify_v3"  # repeat check: the same files scored
AS_TRAINED = ("base", "lo", "ctl")
NOTES = (  # report-only rows: what each one shows
    ("base_recal", "YOLO26n re-measured on the same photos"),
    ("lo_stock", "the candidate with YOLO26n's own statistics"),
    ("ctl_stock", "the control with YOLO26n's own statistics"),
    ("lo", "fortify_v3's candidate as trained"),
    ("ctl", "fortify_v3's control as trained"),
)
PAIRS = ("lo_recal-base", "ctl_recal-base", "base_recal-base", "lo_stock-base", "ctl_stock-base", "lo-base",
         "ctl-base", "lo_recal-base_recal", "ctl_recal-base_recal", "lo_recal-lo", "ctl_recal-ctl", "lo_stock-lo",
         "ctl_stock-ctl", "lo_recal-ctl_recal")


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def _fake(E, model):
    """{patch: (photos with a new person box, photos)} from <E>/fake_people/<model>.json, keyed by file stem."""
    data = _load(E / "fake_people" / f"{model}.json")
    if data is None:
        return None, None
    out = {}
    for path, row in data.get("patches", {}).items():
        out[Path(path).stem] = (row["images_with_new_person"], data["images"])
    return out, data.get("baseline_images_with_person_at_centre")


def build(E, f3=F3):
    E = Path(E)
    out = {
        "study": "bn_check_v1", "main": MAIN, "control": CTRL, "reference": REF, "gate_patch": GATE,
        "verdict": None, "reasons": [], "notes": [],
        "rule": {"clean_limit": CLEAN_LIMIT, "go_reduction": GO_REDUCTION, "fake_limit": FAKE_LIMIT,
                 "fake_patches": list(FP_HELD_OUT), "fake_images": FP_IMAGES, "sets": list(SETS)},
        "ap50": {m: {p: {} for p in PHOTOS} for m in MODELS}, "diffs": {}, "weights": {m: [] for m in SCORED},
        "missing": [], "clean_cost": {m: {} for m in SCORED}, "clean_vs_ref": {m: {} for m in SCORED},
        "damage": {m: {p: {} for p in PATCHES} for m in MODELS},
        "reduction": {m: {p: {} for p in PATCHES} for m in SCORED}, "mean_reduction": {m: {} for m in SCORED},
        "fake": {m: {} for m in MODELS}, "fake_baseline": {}, "fake_mean": {}, "fake_bad_counts": [],
        "clean_ok": {}, "repeat": {"ok": None, "checks": []},
    }
    ap = out["ap50"]
    for s in SETS:
        for p in PHOTOS:
            boot = _load(E / "bootstrap" / s / p / "bootstrap.json")
            if boot is None:
                out["missing"].append(f"{s}/{p}")
                continue
            runs = boot.get("runs", {})
            for m in MODELS:
                if m not in runs:
                    out["missing"].append(f"{s}/{p}/{m}")
                    continue
                ap[m][p][s] = runs[m]["mAP50"]
                sha = runs[m].get("model_sha256")
                if m in SCORED and sha and sha not in out["weights"][m]:
                    out["weights"][m].append(sha)
            for d in boot.get("diffs", []):
                out["diffs"].setdefault(p, {}).setdefault(s, {})[f"{d['a']}-{d['b']}"] = {
                    "estimate": d["estimate"], "ci95": d["ci95"]}
    for m in MODELS:
        rows, baseline = _fake(E, m)
        if rows is None:
            out["missing"].append(f"fake_people/{m}")
            continue
        out["fake_baseline"][m] = baseline
        for p in FP_PATCHES:
            if p not in rows:
                out["missing"].append(f"fake_people/{m}/{p}")
                continue
            hits, images = rows[p]
            if images != FP_IMAGES:  # e.g. the labels folder missing: every photo counted as person-free
                out["fake_bad_counts"].append(f"{m}/{p}: {images} photos, not {FP_IMAGES}")
                continue
            out["fake"][m][p] = {"photos": hits, "rate": hits / images}
        if all(p in out["fake"][m] for p in FP_HELD_OUT):
            out["fake_mean"][m] = sum(out["fake"][m][p]["rate"] for p in FP_HELD_OUT) / len(FP_HELD_OUT)

    def have(m, p, s):
        return s in ap[m][p]

    for m in SCORED:
        for s in SETS:
            if have(m, "clean", s) and have("base", "clean", s):
                out["clean_cost"][m][s] = ap[m]["clean"][s] - ap["base"]["clean"][s]
            if have(m, "clean", s) and have(REF, "clean", s):
                out["clean_vs_ref"][m][s] = ap[m]["clean"][s] - ap[REF]["clean"][s]
    for m in MODELS:
        for p in PATCHES:
            for s in SETS:
                if have(m, "clean", s) and have(m, p, s):
                    out["damage"][m][p][s] = ap[m]["clean"][s] - ap[m][p][s]
    for m in SCORED:
        for p in PATCHES:
            for s in SETS:
                if s in out["damage"]["base"][p] and s in out["damage"][m][p]:
                    out["reduction"][m][p][s] = out["damage"]["base"][p][s] - out["damage"][m][p][s]
            if all(s in out["reduction"][m][p] for s in SETS):
                out["mean_reduction"][m][p] = sum(out["reduction"][m][p][s] for s in SETS) / len(SETS)
    # repeat check: the as-trained models were scored by fortify_v3 on the same photos with the same code (report
    # only; exact)
    f3v = _load(Path(f3) / "verdict.json")
    if f3v is not None:
        for m in AS_TRAINED:
            for p in PHOTOS:
                for s in SETS:
                    want = f3v.get("ap50", {}).get(m, {}).get(p, {}).get(s)
                    if want is not None and have(m, p, s):
                        got = ap[m][p][s]
                        out["repeat"]["checks"].append({"model": m, "photos": p, "set": s, "want": want,
                                                        "got": got, "ok": abs(got - want) <= 1e-12})
            for p in FP_PATCHES:
                want = f3v.get("fake", {}).get(m, {}).get(p, {}).get("photos")
                if want is not None and p in out["fake"][m]:
                    got = out["fake"][m][p]["photos"]
                    out["repeat"]["checks"].append({"model": m, "photos": f"fake people, {p}", "set": "coco 218",
                                                    "want": want, "got": got, "ok": got == want})
    if out["repeat"]["checks"]:
        out["repeat"]["ok"] = all(c["ok"] for c in out["repeat"]["checks"])
    for m in SCORED:
        if len(out["weights"][m]) > 1:
            out["notes"].append(f"{m}: the bootstrap files name {len(out['weights'][m])} different weight files")

    def clean_ok(m, refs=("base", REF)):
        """None if a number is missing, else whether m is within 1 point of every reference on both sets."""
        cols = {"base": out["clean_cost"][m], REF: out["clean_vs_ref"][m]}
        if not all(s in cols[r] for r in refs for s in SETS):
            return None
        return all(cols[r][s] >= CLEAN_LIMIT - EPS for r in refs for s in SETS)

    need = [f"{m}/clean/{s}" for m in ("base", REF, MAIN, CTRL) for s in SETS if not have(m, "clean", s)]
    need += [f"{m}/{GATE}/{s}" for m in ("base", MAIN) for s in SETS if not have(m, GATE, s)]
    if MAIN not in out["fake_mean"]:
        need.append(f"fake_people/{MAIN} ({', '.join(FP_HELD_OUT)}, {FP_IMAGES} photos each)")
    if need:
        out["verdict"], out["reasons"] = "INCOMPLETE", [f"missing: {', '.join(need)}"]
        return out
    for m in (MAIN, CTRL, "lo_stock", "ctl_stock"):
        refs = ("base", REF) if m.endswith("_recal") else ("base",)
        out["clean_ok"][m] = clean_ok(m, refs)

    def clean_text(m):
        t = "clean AP50 vs YOLO26n " + " / ".join(f"{100 * out['clean_cost'][m][s]:+.1f}" for s in SETS)
        t += ", vs YOLO26n re-measured " + " / ".join(f"{100 * out['clean_vs_ref'][m][s]:+.1f}" for s in SETS)
        return t + " points (INRIA / COCO; limit -1.0 each)"

    cut, fake = out["mean_reduction"][MAIN][GATE], out["fake_mean"][MAIN]
    if out["clean_ok"][MAIN]:
        misses = []
        if cut < GO_REDUCTION - EPS:
            misses.append(f"it cuts r3_20k's damage by {100 * cut:+.1f} points (practice mean), under the +5.0 bar")
        if fake > FAKE_LIMIT + EPS:
            misses.append(f"a held-out patch alone reads as a person on {100 * fake:.1f}% of the person-free "
                          "photos, over the 2.0% bar")
        if misses:
            out["verdict"] = "BN_TRADE"
            out["reasons"] = [f"lo_recal is within the clean bar ({clean_text(MAIN)}), but " + "; ".join(misses)]
        else:
            out["verdict"] = "BN_FIX"
            out["reasons"] = [f"lo_recal meets every fortify bar: {clean_text(MAIN)}; cuts r3_20k's damage by "
                              f"{100 * cut:+.1f} points (practice mean); a held-out patch alone reads as a person "
                              f"on {100 * fake:.1f}% of the person-free photos (limit 2.0%)"]
    else:
        out["verdict"] = "BN_PART" if out["clean_ok"][CTRL] else "NOT_BN"
        out["reasons"] = [f"lo_recal misses the clean bar ({clean_text(MAIN)})",
                          f"ctl_recal {'meets' if out['clean_ok'][CTRL] else 'misses'} it ({clean_text(CTRL)})"]
    # attribution (report only)
    for m, what in NOTES:
        mc = out["clean_cost"][m]
        if all(s in mc for s in SETS):
            line = f"{m} ({what}): clean cost " + " / ".join(f"{100 * mc[s]:+.1f}" for s in SETS) + " points"
            if GATE in out["mean_reduction"][m]:
                line += f", cuts r3_20k's damage by {100 * out['mean_reduction'][m][GATE]:+.1f} points"
            if m in out["fake_mean"]:
                line += f", fake people on {100 * out['fake_mean'][m]:.1f}% of the photos"
            out["notes"].append(line)
    s_cut, s_fake = out["mean_reduction"]["lo_stock"].get(GATE), out["fake_mean"].get("lo_stock")
    if out["clean_ok"].get("lo_stock") and s_cut is not None and s_fake is not None \
            and s_cut >= GO_REDUCTION - EPS and s_fake <= FAKE_LIMIT + EPS:
        out["notes"].append("lo_stock (report only) meets every fortify bar; it can't change the verdict")
    return out


def _pt(x):
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_md(v):
    L = [f"# bn_check_v1 verdict: {v['verdict']}", ""] + [f"- {r}" for r in v["reasons"]]
    L += ["", "Rule (fixed before the chain ran): the verdict is about lo_recal (fortify_v3_lo with its BatchNorm "
          "statistics re-measured on the pilot's 2,577 training photos). BN_FIX: its clean AP50 within 1.0 point of "
          "YOLO26n's and of YOLO26n re-measured the same way on each practice set, r3_20k's damage cut by at least "
          "5.0 points (practice mean), and a held-out patch alone read as a person on at most 2.0% of the 218 "
          "person-free photos. BN_TRADE: the clean bar met but not the cut or fake-people bar. Otherwise BN_PART "
          "when ctl_recal meets the clean bar, else NOT_BN. Points = AP50 x 100. Practice sets only. "
          "Non-adaptive: no patch here was trained against these models.", "",
          "| Model | Set | clean vs YOLO26n | clean vs YOLO26n re-measured | r3_20k damage | cut |",
          "|---|---|---|---|---|---|"]
    for m in ("base", MAIN, CTRL, "lo", "ctl", "lo_stock", "ctl_stock", REF):
        for s in SETS:
            cc = v["clean_cost"].get(m, {}).get(s) if m != "base" else 0.0
            cr = v["clean_vs_ref"].get(m, {}).get(s) if m != "base" else None
            L.append(f"| {m} | {s} | {_pt(cc)} | {_pt(cr)} | {_pt(v['damage'][m][GATE].get(s))} | "
                     f"{_pt(v['reduction'].get(m, {}).get(GATE, {}).get(s)) if m != 'base' else ''} |")
    L.append("")
    L.append("Practice-mean cuts: " + "; ".join(f"{m} {_pt(v['mean_reduction'][m].get(GATE))}" for m in SCORED))
    if v["notes"]:
        L += ["", "## Notes (report only)", ""] + [f"- {n}" for n in v["notes"]]
    L += ["", "## Fake people (photos of 218 with a new person box over the patch; report only except the bar)", "",
          "| Patch | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for p in FP_PATCHES:
        L.append(f"| {p}{' (held out)' if p in FP_HELD_OUT else ''} | " + " | ".join(
            str(v["fake"][m][p]["photos"]) if p in v["fake"][m] else "n/a" for m in MODELS) + " |")
    L.append("| held-out mean | " + " | ".join(_pct(v["fake_mean"].get(m)) for m in MODELS) + " |")
    L.append("| baseline (person at the centre before pasting) | " + " | ".join(
        str(v["fake_baseline"].get(m, "n/a")) for m in MODELS) + " |")
    if v["fake_bad_counts"]:
        L += ["", "Fake-people files with the wrong photo count (not used): " + "; ".join(v["fake_bad_counts"])]
    L += ["", "## AP50 (report only)", "", "| Photos | Set | " + " | ".join(MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]
    for p in PHOTOS:
        for s in SETS:
            L.append(f"| {p} | {s} | " + " | ".join(_ap(v["ap50"][m][p].get(s)) for m in MODELS) + " |")
    L += ["", "## Paired differences, 95% intervals (points; report only)", ""]
    for p in PHOTOS:
        L += [f"### {p}", "", "| Pair | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
        for k in PAIRS:
            cells = []
            for s in SETS:
                x = v["diffs"].get(p, {}).get(s, {}).get(k)
                cells.append("n/a" if x is None else f"{_pt(x['estimate'])} ({_pt(x['ci95'][0])}, {_pt(x['ci95'][1])})")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Damage cut per patch (points; report only)", "",
          "| Patch | Set | YOLO26n damage | " + " | ".join(f"{m} cut" for m in SCORED) + " |",
          "|---|---|---|" + "---|" * len(SCORED)]
    for p in PATCHES:
        for s in SETS:
            L.append(f"| {p} | {s} | {_pt(v['damage']['base'][p].get(s))} | "
                     + " | ".join(_pt(v["reduction"][m][p].get(s)) for m in SCORED) + " |")
        L.append(f"| {p} | practice mean | | " + " | ".join(_pt(v["mean_reduction"][m].get(p)) for m in SCORED) + " |")
    L += ["", "## Patch vs grey square (AP50 grey - AP50 patched, points; report only)", "",
          "| Patch | Set | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
    for p in PATCHES:
        for s in SETS:
            cells = []
            for m in MODELS:
                g, x = v["ap50"][m]["grey"].get(s), v["ap50"][m][p].get(s)
                cells.append("n/a" if g is None or x is None else _pt(g - x))
            L.append(f"| {p} | {s} | " + " | ".join(cells) + " |")
    rep = v["repeat"]
    status = "not run" if rep["ok"] is None else ("passed" if rep["ok"] else "FAILED")
    L += ["", f"## Repeat check (YOLO26n, lo and ctl against fortify_v3's own numbers; exact): {status}", "",
          f"{len(rep['checks'])} numbers checked."]
    L += [f"- {c['model']} {c['photos']} {c['set']}: want {c['want']}, got {c['got']}" for c in rep["checks"]
          if not c["ok"]]
    L += ["", "Weights scored: " + "; ".join(
        f"{m} {', '.join(w[:16] for w in v['weights'][m]) or 'n/a'}" for m in SCORED), "",
        "Threat scope: one torso patch per person at 0.25 x person height, placed on YOLO26n's clean detections; "
        "full-body textures and scattered small patches untested."]
    return "\n".join(L) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    E = Path(argv[0])
    v = build(E)
    (E / "verdict.json").write_text(json.dumps(v, indent=1))
    (E / "verdict.md").write_text(to_md(v))
    print(f"verdict: {v['verdict']}")
    for r in v["reasons"]:
        print(f"- {r}")
    return 2 if v["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main())
```

## Appendix D: `~/YOLO-Bad-Triangle/scripts/analysis/bn_recalibrate.py` (sha256 `52031cc701a71555e3b64b78e394d7daeeb4a4163185237375abd9ab57671f30`)

```python
#!/usr/bin/env python3
"""Re-measure or copy a detector's BatchNorm running statistics, without any training.

Writes a copy of an ultralytics checkpoint that differs from the input only in each BatchNorm
layer's ``running_mean``, ``running_var`` and ``num_batches_tracked``. The weights, BatchNorm's
learned scale and shift, and every other checkpoint entry stay as they were. Two modes:

- ``--images DIR`` re-measures the statistics (PreciseBN, Wu & Johnson 2021): every image in DIR
  goes through the model once, in batches of ``--batch``, with only the BatchNorm layers in train
  mode. The images are taken in an order shuffled with ``--seed`` (from the sorted file names), so
  every batch mixes the folder's photos as training batches do; ``--seed -1`` keeps name order.
  Each layer's new statistics are the mean and variance of its inputs over every position of every
  image, so every image counts equally (batch results are combined exactly; the variance is stored
  with the n/(n-1) factor PyTorch uses). Images are prepared like ultralytics' loader without
  augmentation: the long side resized to ``--imgsz``, then letterboxed to a ``--imgsz`` square
  with grey (114) borders.
- ``--stats-from CKPT`` copies the statistics of another checkpoint with the same BatchNorm layers.

Usage::

    python scripts/analysis/bn_recalibrate.py --weights IN.pt --out OUT.pt \\
        (--images DIR | --stats-from REF.pt) [--imgsz 640] [--batch 64] [--seed 0] [--limit N] \\
        [--threads N]

Also writes ``OUT.json``: the mode, the inputs with their sha256, the images and batches used,
how far the statistics moved, versions and timing. Refuses to overwrite OUT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

DESCRIPTION = "Re-measure or copy a detector's BatchNorm running statistics (no training)."
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
STATS = ("running_mean", "running_var", "num_batches_tracked")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_key(ck: dict[str, Any]) -> str:
    """The entry ultralytics loads the model from: ``ema`` when present, else ``model``."""
    return "ema" if ck.get("ema") is not None else "model"


def load_checkpoint(path: Path) -> tuple[dict[str, Any], str, nn.Module]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get(checkpoint_key(ck)), nn.Module):
        raise ValueError(f"{path}: not an ultralytics checkpoint with a model inside")
    key = checkpoint_key(ck)
    return ck, key, ck[key].float().eval()


def bn_layers(model: nn.Module) -> list[tuple[str, nn.modules.batchnorm._BatchNorm]]:
    """Every BatchNorm layer that keeps running statistics, by module name."""
    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats
    ]


def copy_stats(model: nn.Module, ref: nn.Module) -> int:
    """Copy ``running_mean`` / ``running_var`` from ``ref`` into ``model`` (same layers)."""
    ours, theirs = dict(bn_layers(model)), dict(bn_layers(ref))
    if not ours:
        raise ValueError("the model has no BatchNorm layers with running statistics")
    if set(ours) != set(theirs):
        raise ValueError(f"BatchNorm layers differ: {sorted(set(ours) ^ set(theirs))[:5]}")
    for name, m in ours.items():
        r = theirs[name]
        assert m.running_mean is not None and m.running_var is not None
        assert r.running_mean is not None and r.running_var is not None
        if m.running_mean.shape != r.running_mean.shape:
            shapes = f"{tuple(m.running_mean.shape)} vs {tuple(r.running_mean.shape)}"
            raise ValueError(f"{name}: {shapes}")
        m.running_mean.copy_(r.running_mean)
        m.running_var.copy_(r.running_var)
    return len(ours)


def list_images(folder: Path, limit: int = 0) -> list[Path]:
    """The images in ``folder``, sorted by name (the first ``limit`` when ``limit`` > 0)."""
    suffixes = IMAGE_SUFFIXES
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    if not paths:
        raise ValueError(f"no images in {folder}")
    return paths[:limit] if limit > 0 else paths


def shuffled(paths: Sequence[Path], seed: int) -> list[Path]:
    """``paths`` in an order shuffled with ``seed`` (``seed`` < 0 keeps the order)."""
    out = list(paths)
    if seed >= 0:
        random.Random(seed).shuffle(out)
    return out


def prepare(path: Path, imgsz: int) -> np.ndarray:
    """One image as a CHW RGB uint8 array: the long side resized to ``imgsz`` (as ultralytics'
    ``load_image`` does), then letterboxed to an ``imgsz`` square by ultralytics' ``LetterBox``."""
    import cv2
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.patches import imread

    im = imread(str(path))
    if im is None:
        raise ValueError(f"cannot read {path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    h0, w0 = im.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        w, h = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    im = LetterBox(new_shape=(imgsz, imgsz), auto=False, scaleup=False, center=True)(image=im)
    return np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))


def batches(paths: Sequence[Path], imgsz: int, batch: int) -> Iterator[torch.Tensor]:
    for i in range(0, len(paths), batch):
        arr = np.stack([prepare(p, imgsz) for p in paths[i : i + batch]])
        yield torch.from_numpy(arr).float() / 255.0


class Pooled:
    """Per-channel mean and sum of squared deviations over every position of every batch seen,
    combined exactly batch by batch (Chan et al.), in float64."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: torch.Tensor | None = None
        self.m2: torch.Tensor | None = None

    def add(self, x: torch.Tensor) -> None:
        dims = [d for d in range(x.ndim) if d != 1]
        nb = x.numel() // x.shape[1]
        mb = x.mean(dim=dims)
        centred = x - mb.view(1, -1, *[1] * (x.ndim - 2))
        m2b = (centred * centred).sum(dim=dims).double()
        mb = mb.double()
        if self.mean is None or self.m2 is None:
            self.n, self.mean, self.m2 = nb, mb, m2b
            return
        n = self.n + nb
        delta = mb - self.mean
        self.mean = self.mean + delta * (nb / n)
        self.m2 = self.m2 + m2b + delta * delta * (self.n * nb / n)
        self.n = n


def remeasure(model: nn.Module, data: Iterator[torch.Tensor]) -> dict[str, Any]:
    """Set every BatchNorm layer's running statistics to the pooled mean / variance of its inputs
    over ``data``. The rest of the model stays in eval mode. While the pass runs, the BatchNorm
    layers normalize each batch with its own statistics (as in training and in PreciseBN) and leave
    their running statistics alone; they get the new ones at the end."""
    layers = bn_layers(model)
    if not layers:
        raise ValueError("the model has no BatchNorm layers with running statistics")
    pooled = {name: Pooled() for name, _ in layers}
    momentum = {name: m.momentum for name, m in layers}

    def hook_for(name: str) -> Any:
        def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            pooled[name].add(inputs[0].detach())

        return hook

    hooks = [m.register_forward_pre_hook(hook_for(name)) for name, m in layers]
    model.eval()
    for _, m in layers:
        m.train()
        m.momentum = 0.0  # running statistics stay put while the pass runs
    n_batches = n_images = 0
    try:
        with torch.no_grad():
            for x in data:
                model(x)
                n_batches += 1
                n_images += int(x.shape[0])
    finally:
        for h in hooks:
            h.remove()
        for name, m in layers:
            m.momentum = momentum[name]
            m.eval()
    unseen = [name for name, _ in layers if pooled[name].n == 0]
    if unseen:
        raise RuntimeError(f"{len(unseen)} BatchNorm layers got no input: {unseen[:5]}")
    if n_images < 2:
        raise ValueError("need at least 2 images")
    for name, m in layers:
        p = pooled[name]
        assert p.mean is not None and p.m2 is not None
        assert m.running_mean is not None and m.running_var is not None
        var = (p.m2 / (p.n - 1)).clamp_min(0)
        if not (torch.isfinite(p.mean).all() and torch.isfinite(var).all()):
            raise RuntimeError(f"{name}: non-finite statistics")
        m.running_mean.copy_(p.mean.to(m.running_mean.dtype))
        m.running_var.copy_(var.to(m.running_var.dtype))
        if m.num_batches_tracked is not None:
            m.num_batches_tracked.fill_(n_batches)
    return {"batches": n_batches, "images": n_images, "layers": len(layers)}


def stats_change(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, Any]:
    """Mean and max over layers of the relative L2 change of running_mean and running_var."""

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))

    out: dict[str, Any] = {}
    sd = model.state_dict()
    names = [n for n, _ in bn_layers(model)]
    for stat in ("running_mean", "running_var"):
        vals = [rel(sd[f"{n}.{stat}"], before[f"{n}.{stat}"]) for n in names]
        out[stat] = {
            "mean_relative_change": sum(vals) / len(vals),
            "max_relative_change": max(vals),
        }
    return out


def save_checkpoint(ck: dict[str, Any], key: str, model: nn.Module, out: Path) -> None:
    """Write ``ck`` with ``ck[key]`` replaced by ``model`` in half precision (as ultralytics
    saves its checkpoints), via a temporary file."""
    ck = dict(ck)
    ck[key] = model.half()
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=DESCRIPTION)
    ap.add_argument("--weights", type=Path, required=True, help="input checkpoint")
    ap.add_argument("--out", type=Path, required=True, help="output checkpoint (must not exist)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--images", type=Path, help="re-measure on every image in this folder")
    mode.add_argument("--stats-from", type=Path, help="copy the statistics of this checkpoint")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="photo order seed (-1 = name order)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke runs)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: refusing to overwrite")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    ck, key, model = load_checkpoint(args.weights)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    record: dict[str, Any] = {
        "weights": str(args.weights),
        "weights_sha256": sha256(args.weights),
        "checkpoint_key": key,
    }
    if args.stats_from is not None:
        _, _, ref = load_checkpoint(args.stats_from)
        record.update(
            mode="copy",
            stats_from=str(args.stats_from),
            stats_from_sha256=sha256(args.stats_from),
            layers=copy_stats(model, ref),
        )
    else:
        paths = list_images(args.images, args.limit)
        listing = "\n".join(f"{p.name} {sha256(p)}" for p in paths)
        record.update(
            mode="remeasure",
            images_dir=str(args.images),
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            limit=args.limit,
            images_list_sha256=hashlib.sha256(listing.encode()).hexdigest(),
            first_image=paths[0].name,
            last_image=paths[-1].name,
        )
        order = shuffled(paths, args.seed)
        record["order_first_images"] = [p.name for p in order[:3]]
        record.update(remeasure(model, batches(order, args.imgsz, args.batch)))
    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    allowed = {f"{n}.{s}" for n, _ in bn_layers(model) for s in STATS}
    if changed - allowed:
        others = sorted(changed - allowed)[:5]
        raise RuntimeError(f"entries besides BatchNorm statistics changed: {others}")
    record["stats_change"] = stats_change(before, model)
    save_checkpoint(ck, key, model, args.out)
    import ultralytics

    record.update(
        out=str(args.out),
        out_sha256=sha256(args.out),
        seconds=round(time.time() - t0, 1),
        threads=torch.get_num_threads(),
        versions={
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "numpy": np.__version__,
        },
    )
    text = json.dumps(record, indent=1) + "\n"
    args.out.with_suffix(".json").write_text(text, encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("mode", "out_sha256", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

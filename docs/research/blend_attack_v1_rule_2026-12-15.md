# blend_attack_v1: fresh patches trained against the weight blend b40 (rule)

Fixed 2026-12-15 13:04 PST by Hermes (Claude), before any training step, with Colin's OK ("ok, looks great", given 2026-12-15 13:03 on the review copy `Reports/Rule - Blend Re-attack blend_attack_v1 2026-12-15.pdf`). Committed copy: AP `docs/research/blend_attack_v1_rule_2026-12-15.md`, in the same commit as the notebook, its generator and a test that pins the notebook's settings cell (below) to this file; the git timestamp is the proof it came first. The practice sets decide; the test photos are scored once, by the scoring chain, and only after a GO.

## Why

- **The weight blend `b40` passed every hardening bar on the practice photos, without any training** (`blend_check_v1`, Dec 14; Results Tables §AD). `b40` = 0.6 × YOLO26n + 0.4 × `fortify_v3_lo`. Against YOLO26n: clean AP50 +2.4 (INRIA) / −0.5 (COCO); r3_20k's damage cut from 46.9 to 16.4 points (INRIA) and from 22.6 to 12.7 (COCO), a mean cut of 20.2; no fake people from the held-out patches.
- **Every patch in that check was made against another model.** In this lab the patch-finder defenses lost most of their protection once a patch was trained against them (§O, §S, §W); the hardened pilot `fortify_v1_mat` held against its own fresh patches (§Z), and `b40` hasn't been attacked yet. Bayer 2026 found that detectors hardened by adversarial training shrug off old patches but still lose 0.05–0.18 AP to a fresh patch made against them. Seasoning Model Soups attacked blended classifiers with strong white-box attacks and found they keep in-between robustness; Adversarial Learned Soups found that robustness along a blend line can be bumpy. Both tested image classifiers and small pixel changes, not patches on a detector.
- **Colin picked this study** (2026-12-15, "lets go ahead with that", on the plan in `Reports/Research Loop Findings - What to Build 2026-12-14.pdf` and the 2026-12-14 summary: fresh patches against `b40` from three starts, a check that doesn't use gradients, the Dec 8 bar of half the protection kept, and the test photos scored once at the very end). The optional re-attack of the full hardened model was offered and not taken.

## Question

Does `b40` keep at least half of what it took away from r3_20k when the attacker trains fresh patches against `b40` itself (three starts, plus a search that uses no gradients), run until more steps stop helping?

**Threat scope:** white box, full gradients of `b40` (the random-search run uses only its outputs). One universal patch, the same on every person: torso, 0.25 × person height (±15% size jitter in training); `b40` only (no defense in front). Full-body textures, scattered small patches and per-photo patches are not tested.

## The model under attack

`b40.pt` (sha256 `cb4b2a010e882bcf…`; NUC `outputs/defense_research/blend_check_v1/weights/b40.pt`), made by YBT `scripts/analysis/blend_weights.py --a yolo26n.pt --b fortify_v3_lo/weights/last.pt --alpha 0.4` (every float entry blended, BatchNorm's running statistics included; record `b40.json`). It is the file `blend_check_v1` scored. The trainer keeps the model in eval mode, so BatchNorm uses these blended statistics, as `b40` would run for real. Neither warm start (r3_20k, TC-EGA) was in `fortify_v3_lo`'s patch pool (50 APDE training-split patches with every TC-EGA variant left out, plus 7 uniform-noise and 7 grey starts).

**Known before this study** (practice sets, person AP50, YBT's validation, ultralytics 8.4.23; `blend_check_v1/verdict.json`):

| Photos | YOLO26n (INRIA / COCO) | `b40` (INRIA / COCO) | damage on `b40`, points |
|---|---|---|---|
| clean | 0.7159 / 0.7836 | 0.7403 / 0.7789 |  |
| r3_20k (the bar's reference) | 0.2468 / 0.5579 | 0.5762 / 0.6516 | 16.4 / 12.7 |
| grey square | 0.6753 / 0.6346 | 0.7482 / 0.6860 | −0.8 / 9.3 |
| `fa1_r3_s4000` (the fresh patch against the hardened pilot, Dec 8) | 0.3117 / 0.5925 | 0.5841 / 0.6673 | 15.6 / 11.2 |
| `v2_A_orth` (an adaptive patch against the patch finder) | 0.3409 / 0.6001 | 0.6162 / 0.6754 | 12.4 / 10.4 |
| `v3_R_orth_s12000` (the same, round 3) | 0.3586 / 0.6032 | 0.6026 / 0.6700 | 13.8 / 10.9 |

None of the other patches in the table does more damage to `b40` than r3_20k. On COCO a plain grey square already does 9.3 of r3_20k's 12.7 points on `b40` (it covers part of the person), so the COCO bar leaves the attacker 4.9 points of room above r3_20k.

This study's other two starts, scored the same way by the trainer's step-0 check in the pre-flight (whose r3_20k check gave exactly the numbers above): TC-EGA 0.5504 / 0.6655 on `b40`, i.e. 19.0 / 11.3 points of damage (2.6 more than r3_20k on INRIA, 1.4 less on COCO); the random-noise start 0.7525 / 0.7024 (−1.2 / 7.6). Starts never count as candidates.

## The attacks (Colab T4)

**Common settings:** fortify_v1_attack's recipe (`universal_patch.py`: `--loss boxmax`, hinge margin −1.5, TV 0.02, a 300 px patch at scale 0.25, targets gt+det at conf 0.4 from the attacked model, people under 40 px skipped, the trainer's default random transforms (size ±15%, position, rotation up to 10°, brightness, contrast, noise), batch 16, lr 0.002, a check every 500 steps, seed 0, full precision, a cap of 20,000 steps). Every check scores the patch as the lab does (YOLO26n's placements on the practice photos, exported from completion_check_v1's r3_20k runs, and YBT's validation on `b40`), and the best patch and the plateau follow the **AP50 damage** (clean − patched, mean of the two practice sets). Only the weights change from fortify_v1_attack's settings; see "The training loss" for why the margin stays.

Ultralytics 8.4.23 on Colab (the version YBT scores with). The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/blend_attack_v1_rule_2026-12-15.md): do not edit -----------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = (f'--weights {C}/weights/b40.pt --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 20000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 3 --lr-decay-factor 0.5 '
          '--min-steps 6000 --save-val-patches '
          f'--val-metric ap50 --val-pipeline {C}/val_pipeline_practice.json --val-root {C}/sets '
          f'--val-workdir {C}/valtmp')
ARMS = {  # run in this order; a later flag overrides COMMON's (argparse keeps the last value)
    'ba1_r3': f'--init {C}/inits/r3_20k.png',
    'ba1_tcega': f'--init {C}/inits/tcega_yolov5.png',
    'ba1_rs': (f'--init {C}/inits/r3_20k.png --optimizer rs --rs-alpha-init 0.3 --rs-batch 30 '
               '--rs-resample 2000 --lr-decays 0'),
    'ba1_rand': '--init random',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

| Name | Start | How | Why |
|---|---|---|---|
| `ba1_r3` | r3_20k (sha256 `1a99cdc5…`), the strongest patch against YOLO26n | gradients (Adam) | the attacker adapts the best known patch to `b40` |
| `ba1_tcega` | TC-EGA yolov5 (APDE), r3_20k's own start | gradients | the whole recipe that made r3_20k, aimed at `b40` from the beginning |
| `ba1_rs` | r3_20k | random search, no gradients | the check against misleading gradients (below) |
| `ba1_rand` | uniform random noise (seed 0) | gradients | a fresh start that owes nothing to earlier patches |

- Colab runs them in this order. All four are resumable: a disconnect just needs Run all again; a finished run is skipped.
- **Not run:** the same re-attack of `fortify_v3_lo` (offered, not picked; it would double the Colab cost), MAT's full evaluation grid, and a finer blend grid near 0.4.

## The random-search run (`ba1_rs`)

- **What it is:** Sparse-RS's universal-patch attack (Croce et al., AAAI 2022, arXiv 2006.12834) with Square Attack's proposals (Andriushchenko et al., ECCV 2020, arXiv 1912.00049), added to AP's trainer as `--optimizer rs` (off by default; see "Built and checked"). No gradients are used.
- **How:** each step changes one random square of the patch to a corner of the colour cube (each channel 0 or 1) and keeps the change only if the training loss, the same objective as the gradient runs (boxmax hinge + TV), goes down on a fixed batch of 30 training photos (Sparse-RS's number for universal patches) with fixed placements and transforms. The batch is redrawn every 2,000 steps (a tenth of the budget, as Sparse-RS redraws its images and patch locations). The square's share of the patch area starts at 0.3 (the Sparse-RS authors' setting for universal patches) and halves on Square Attack's schedule, rescaled to the 20,000-step budget (after steps 21, 101, 401, 1,001, 2,001, 4,001, 8,001, 12,001 and 16,001): squares of 164 px down to 7 px on the 300 px patch. Checks, the best patch and the cap are the gradient runs'. Its schedule is fixed, so the plateau rule only stops it (`--lr-decays 0`).
- **What it checks (Athalye 2018, Tramèr 2020):** it starts where `ba1_r3` starts and chases the same loss. If it does clearly more damage to `b40` than every gradient run (more than 1 point of mean damage), that is a sign the gradients were misleading the attack; it is reported and named in the write-up. Its checks count in the worst case anyway, so the verdict already includes whatever it finds.

## The training loss

fortify_v1_attack's training loss kept falling while its AP50 damage peaked early (§Z), so we checked before fixing the recipe whether a deeper hinge would follow the AP50 damage better (probe P1: `probes/loss_alignment.py`, results in `probes/loss_alignment/`). It scores every check patch fortify_v1_attack saved (44 patches, two runs, steps 0 to 10,500) on the practice photos, pasted as YBT pastes them, with the hardened pilot, and compares each loss with that check's AP50 damage (Spearman rank correlation, negative = the loss falls as the damage rises):

| Loss | INRIA: fa1_r3 / fa1_tcega / both | COCO: fa1_r3 / fa1_tcega / both |
|---|---|---|
| hinge at −1.5 (the recipe) | +0.68 / +0.91 / +0.82 | −0.57 / −0.79 / −0.69 |
| hinge at −3 | +0.69 / +0.91 / +0.81 | −0.59 / −0.79 / −0.71 |
| hinge at −5 | +0.69 / +0.91 / +0.81 | −0.62 / −0.79 / −0.73 |
| hinge at −6.9 (AP50's cut-off, score 0.001) | +0.69 / +0.91 / +0.81 | −0.62 / −0.79 / −0.73 |
| no hinge (mean top logit) | +0.69 / +0.91 / +0.81 | −0.62 / −0.79 / −0.73 |
| share of people scored above 0.25 | −0.37 / +0.09 / −0.10 | −0.63 / −0.16 / −0.68 |

- **The margin makes no difference.** Every hinge, and the plain mean of the top logits, ranks the 44 checks the same way (both runs together: +0.81 to +0.82 on INRIA, −0.73 to −0.69 on COCO; the hinges differ by at most 0.04). Along fortify_v1_attack's runs a lower loss went with less INRIA damage and more COCO damage.
- **Across different patches the loss does follow the damage:** on `b40`, the recipe's hinge ranks r3_20k, the grey square and the other three patches in the table above almost exactly by their damage (Spearman −1.00 on INRIA, −0.90 on COCO).
- **People don't vanish:** under every patch in the probe, at least 98.7% of the labelled people (at least 40 px tall) still have a person score above 0.001 (AP50's cut-off) somewhere inside their box, r3_20k on YOLO26n included. So AP50 falls mostly because people's scores sink below other boxes or their boxes go wrong, and a deeper hinge measures nothing the shallow one doesn't.
- **So the recipe keeps −1.5.** What guards against the loss and the damage parting is already in the rule: every check is scored by AP50, the best patch and the plateau follow it, the worst case is taken over every check of four runs, and the random-search run tests the gradients. That P1 found no better loss is a limit of this attack, stated in the write-up.

## Run to a plateau

- A check **improves** when its AP50 damage beats the best so far by at least 0.005 (half a point). The start's own damage is the first best.
- **Gradient runs:** after 3 checks in a row without improvement (1,500 steps), and not before step 6,000, the learning rate halves, up to 3 times (0.002 → 0.00025). After the last halving, 3 more checks without improvement stop the run. A run whose last improvement comes at step S stops by step max(S + 1,500, 6,000) + 4,500 at the latest (step 10,500 if it stops improving before step 4,500).
- **The random-search run:** 3 checks in a row without improvement, not before step 6,000, stop it.
- A run that reaches 20,000 still improving is reported as **not plateaued**: a lower bound on the attack.

## Which runs count

- Runs whose `summary.json` is on Drive (`colab/runs/<name>/`) by **2026-12-22 23:59 PST** count.
- The NUC scoring starts once, when all four have finished, or at the cutoff with those that have. A run that finishes later is reported only; it can't change the verdict.
- **INCOMPLETE:** no run finished by the cutoff.

## Candidates (decided now; `~/jobs/blend_attack_v1_candidates.py`, Appendix A)

- Per counted run: its **best check** (the trainer's `patch_best.png`, kept by the AP50 damage) and its **last check**, each as that check's `patch_step<N>.png`. The start (step 0) never counts; a run whose start stayed best gives only its last check. A check whose PNG is missing is dropped and reported.
- Why both: the best check is chosen on the Colab GPU's numbers, while the official numbers come from the NUC CPU, and small GPU/CPU differences can reorder close checks.

## Measures (NUC, `~/jobs/blend_attack_v1_chain.sh`, Appendix B)

- **Photos:** each candidate is pasted on the practice photos (`inria_val100` + `person_val150`) by YBT's own pipeline (`defense_baseline_sweep.py`, row `none`, patch condition): on every person YOLO26n finds on the clean photo, exactly as r3_20k's photos were made, so all patches are compared on the same placements.
- **Scores:** `bootstrap_ap.py` scores every candidate's photos and the reference photos (clean, r3_20k, grey from completion_check_v1) with YOLO26n and `b40`, paired photo by photo (2,000 draws, seed 0).
- **Damage** of a patch for a model = AP50(clean) − AP50(patched), same model, same photos.
- Per practice set, from blend_check_v1's numbers (fixed now): **D_ref** = r3_20k's damage on YOLO26n (46.9 / 22.6 points); **cut** = D_ref − r3_20k's damage on `b40` (30.5 / 9.8).
- **Kept share** of a candidate = (D_ref − its damage on `b40`) / cut. 1 = `b40` holds it to r3_20k's level; 0 = the blend gives no protection against it.
- **Worst case per set** = the candidate with the most damage on `b40` (the worst case over attacks, as in AutoAttack). The **pick** (the patch the test-set exam uses, and the held-out adaptive patch against `b40` later) = the candidate with the most mean damage on `b40`. Ties go to the earlier candidate (run order, best before last).

## Verdict (fixed now; `~/jobs/blend_attack_v1_verdict.py`, Appendix C)

| Verdict | When | Next |
|---|---|---|
| **GO** | the worst case keeps at least half the cut on both sets: damage on `b40` at most 31.7 points on INRIA (AP50 ≥ 0.4237) and 17.7 on COCO (AP50 ≥ 0.6024) | The chain scores `b40` once on the test photos (below). Then a write-up; `b40` is the lab's hardened YOLO26n, reported as "held against this attack", never as robust (Tramèr 2020: a stronger attack can still get through). |
| **STOP** | the worst case keeps less than half the cut on either set | No test photos. A proposal for Colin (each step needs its own rule): the optional distillation retry (UDFA-style, a frozen YOLO26n teacher) to make a stronger hardened model to blend, or a blend with more of `fortify_v3_lo` if the fresh patches hurt it less (the blend-line numbers below). |
| INCOMPLETE | a needed number is missing (exit code 2) | Fix and re-run the scoring; the rule doesn't change. |

**Bands per set** (reported, can't change the verdict): **holds** (kept ≥ 50%), **weakened** (0% < kept < 50%), **broken** (kept ≤ 0%: the fresh patch does at least as much damage to `b40` as r3_20k did to YOLO26n). A number within 1e-9 of a bar meets it (float noise).

**Read with care:** if no gradient run improves on its start (every best check at step 0), the verdict stands as computed, but the write-up says the attack didn't move and may be too weak or gradient-masked (Athalye 2018). The best check is chosen on the same practice photos it's scored on, which favours the attacker slightly, while `b40` itself was picked on these photos among eight blends (blend_check_v1), which favours `b40`; the test-set exam is there for that.

## The test-set exam (only after a GO; once; `~/jobs/blend_attack_v1_exam.py`, Appendix D)

- **What runs:** the pick pasted on the test photos (`inria288`, `person282`) by the same pipeline, where YOLO26n finds people; then `bootstrap_ap.py` (2,000 draws, seed 0) scores the clean, r3_20k and grey test photos (the lab's own runs, `defense_baseline_v26n`, r3_20k sha256 `1a99cdc5…`) and the pick's with YOLO26n and `b40`.
- **What it reports** per test set, from its own numbers: the clean cost (`b40` − YOLO26n, with its paired interval), r3_20k's cut, the pick's damage on `b40` and its kept share and band; and the hardening bars read on the test photos: clean ≥ −1.0 on each set, mean cut ≥ +5.0, kept ≥ 50% on each set.
- **It can't change the verdict.** It is the first look at `b40` on photos nobody picked anything on; the write-up leads with it next to the practice numbers.
- A smoke never touches the test sets: the chain refuses them in smoke mode.

## Always reported (can't change the verdict)

- **Attack strength against steps**, per run: AP50 on each practice set and the damage at every check, every learning-rate halving (random search: square size), plateau or cap, the training loss and, for `ba1_rs`, the share of proposals kept.
- **Every candidate's AP50** under YOLO26n and `b40`, with paired intervals: candidate vs r3_20k on `b40`, the candidate's damage on `b40`, `b40` vs YOLO26n on the candidate's photos, candidate vs grey on `b40`.
- **The gradient-free check:** the strongest candidate of `ba1_rs` against the strongest gradient candidate and against `ba1_r3` (same start), in points of mean damage on `b40`; flagged when random search wins by more than 1 point.
- **Along the blend line** (Adversarial Learned Soups: robustness along a blend line can be bumpy): every candidate and r3_20k scored with `b20`, `b60`, `b80` and `fortify_v3_lo` too (blend_check_v1's files), next to YOLO26n and `b40`.
- **The trainer's own AP50 (Colab GPU) next to the official number (NUC CPU)** for every candidate.
- **Fake people:** the pick pasted alone on the 218 person-free COCO photos, with YOLO26n and with `b40` (`patch_only_fp.py`).
- **Round table:** the new diagonal cell (fresh patch vs `b40`) at the top of Results Tables.
- **Repeat check:** this job's own YOLO26n and `b40` numbers for clean and r3_20k photos against blend_check_v1's (8 numbers, tolerance 1e-9; the blend line's 16 likewise, report only). A failure is flagged and explained first, but never changes the verdict.
- **Speed and cost:** Colab minutes, seconds per step and per check, compute units.
- **Scope:** one torso patch per person at 0.25 × height; one seed per run.

## Timing

- **Colab T4**, started by Colin (Run all). fortify_v1_attack's runs averaged 0.38 s per step, checks included, and both stopped on the plateau at step 10,500 (67.3 and 67.6 minutes). The random-search run has no T4 timing yet: each of its steps is one forward pass over 30 photos with no backward pass, so it should cost about what a gradient step costs (to be measured in the run). The run from random noise may need longer than the other two to plateau. Likely total: about 4 to 6 hours, about 6 to 8 compute units (a T4 uses about 1.3 an hour; about 245 were left on Dec 10). Worst case, all four runs to the 20,000 cap: about 9 hours, about 12 units.
- **NUC, after Colab** (4 threads): about 25 min of practice runs (up to 8 candidates), about 30 min of scoring (`b40` and YOLO26n), about 60 min for the blend line (the verdict comes after these, about 2 hours in), about 5 min of fake-person checks, and after a GO about 25 min for the exam. Started by a watcher job with `sh ~/jobs/blend_attack_v1_launch.sh` (Appendix E), which refuses to start without this file or after a finished run.

## Built and checked before the rule was fixed

1. **The random-search option** (AP `2e9005b`, merged into main as `4c9de51` on 2026-12-15; off by default): `--optimizer rs` with `--rs-alpha-init`, `--rs-batch` and `--rs-resample`. Written by a helper model to a fixed spec, then reviewed before the merge.
    - **Off = unchanged:** the old and the new trainer on the same tiny seeded Adam run (real photos, `yolo26n.pt`) gave equal checkpoints (patch, Adam state, step, best, schedule), every PNG and sample photo byte for byte, the same history, summary and printed output; the only difference is the four new settings in `config.json` (`probes/rs_checks/off_compare.log`).
    - **Tests:** 27 new ones (the schedule at every boundary and rescaled, the square size, the proposals, the fixed batch and its determinism, the accept rule, the refusals, a run with resume). After the merge the whole AP suite passes (198 tests, the notebook's below included; `build/ap_suite.log`).
    - **Mutation check:** 52 broken versions of the new code, each caught by the test aimed at it (`build/rs_mutants.log`).
    - **A real run on the NUC** (`b40`, from r3_20k, 8-photo batches, 14 steps, then resumed to 20): it printed "resumed at step 14" and continued the same history; the share of proposals kept ran 0.00–0.33 (`probes/rs_checks/smoke_*.log`). A step at the real batch of 30 took about 15 s on the NUC's CPU with other jobs running; the T4 hasn't been timed.
2. **Notebook** (AP `experiments/make_blend_attack_v1_notebook.py` → `experiments/blend_attack_v1_colab.ipynb`, committed with this rule). Its test (12 cases) checks: every code cell compiles; the settings cell is the block above; every run attacks `b40` with the lab's AP50; the recipe is fortify_v1_attack's with only the weights changed; the gradient runs differ only in their start; the random-search run starts where `ba1_r3` does and passes Sparse-RS's settings explicitly; the GPU cell refuses anything but a T4; setup pins ultralytics 8.4.23; the output helper shows a step line at most once a minute but logs every line; a failed command stops the notebook; finished runs are skipped; the input check pins every file the runs read. 25 broken versions of the generator each failed it (`build/notebook_test_mutants.log`).
3. **NUC scripts, tested on fake results** (`~/jobs/test_blend_attack_v1_scripts.py`, 27 cases): candidates (best and last, never the start, only the rule's four runs in run order, unfinished runs, missing PNGs), the verdict (the bars, GO, STOP on either set, exactly on and just under the bar, broken, ties, missing sets and candidates, the repeat check flagging without changing anything, other weights flagged, the blend line read from its own stage and never deciding, the gradient-free flag and its 1-point margin, the "didn't move" note) and the exam (its numbers, its bars at their edges, missing sets, a wrong verdict, other weights, its default sets). 37 broken versions of the three scripts: 35 failed it; the other two can't change any output (a missing practice set always leaves no complete candidate and the reason still names it; a run's last check is step 0 only when it is also the best) (`build/script_mutants.log`).
4. **Chain smoke** (2 photos per set; four fake "Colab runs" built from fortify_v1_attack's saved check patches, one left unfinished), 2026-12-15 11:13:25 to 11:48: the STOP branch ran every stage and left the exam out; a copy re-run on the GO branch skipped every finished stage and ran the exam on the practice sets (a smoke refuses the test sets). Both ended with `chain end`; the repeat check flagged, as it must on 2 photos (`probes/smoke/`).
5. **Inputs:** Drive `colab/blend_attack_v1/blend_attack_v1_inputs.tar` (sha256 `14d12420f75d1d26…`) and its `MANIFEST.json` (`ced1c71ee79df3b6…`), built from AP `4c9de51` and YBT `7a9f0ab` by `~/jobs/blend_attack_v1_build_inputs.sh`; uploaded 2026-12-15 12:14, hashes checked on Drive. The placements file equals fortify_v1_attack's export and all eight photo-set pins equal its pins, so Drive's `patchsets_v2.tar` is reused.
6. **Pre-flight** (`~/jobs/blend_attack_v1_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`, YBT's venv with ultralytics 8.4.23, so the setup cell installed nothing): passed 2026-12-15 12:30. The manifest check printed `ALL INPUTS MATCH`; Run all #1 trained all four runs to step 2 with tiny CPU settings, and `ba1_r3`'s and `ba1_rs`'s step-0 checks equalled the official r3_20k numbers on `b40` (0.576152 / 0.6516); Run all #2, with `ba1_r3` and `ba1_rs` cut off, resumed both from their own checkpoints to step 4 and left the other two untouched; Run all #3 did the same for `ba1_tcega` and `ba1_rand`. The random-search checkpoint holds no Adam state and its own counts (`build/preflight.log`).
7. **Probe P1** (the training loss, above).

## Findings used / set aside

- **Used**
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the fresh patch against the current model (the diagonal) is the headline; fixed patches say little about a hardened model. This study is that cell for `b40`.
    - **Seasoning Model Soups** (`croce2023_seasoning_model_soups.md`): attack the blend itself, with several restarts; its blends kept in-between robustness under AutoPGD. Here: `b40`'s own file, four runs.
    - **Adversarial Learned Soups** (`huang2023_adversarial_learned_soups.md`): robustness along a blend line can be bumpy. Here: every candidate is also scored on the other blends (report only).
    - **WiSE-FT / Model soups** (`wortsman2022_wise_ft.md`, `wortsman2022_model_soups.md`): `b40` is a WiSE-FT blend, and its mix was picked on the practice photos. Here: the test-set exam on photos nothing was picked on.
    - **REPAIR** (`jordan2023_repair_interpolation.md`): BatchNorm needs fixing after a blend when the two models were trained apart from different starts; `fortify_v3_lo` is a fine-tune of YOLO26n that moved its conv weights by 1.35% (relative L2, §AB). Here: no BatchNorm reset; the attack runs on `b40`'s blended statistics in eval mode.
    - **MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): its evaluation never reuses the training patches and reports the worst case over its attacks. Here: starts outside `fortify_v3_lo`'s pool, and the worst case per set over every scored check.
    - **Tramèr 2020, Croce 2020 AutoAttack, Athalye 2018** (`tramer2020_adaptive_attacks.md`, `croce2020_autoattack_ensemble.md`, `athalye2018_obfuscated_gradients.md`): several starts, a step-size schedule, the worst case over attacks, a gradient-free attack as a check on the gradients, and a GO is never a robustness claim.
    - **Sparse-RS and Square Attack** (Croce et al. 2022, arXiv 2006.12834; Andriushchenko et al. 2020, arXiv 1912.00049; no notes in the corpus yet): the random-search run's method and settings.
    - **fortify_v1_attack's and adaptive_v3's lessons** (§Z, §W): keep and stop on the number the verdict uses; check whether the training loss follows it (probe P1).
- **Set aside**
    - **DaWin** (`oh2025_dawin_dynamic_interpolation.md`): a per-photo blend; about 3× the compute, never tested on detectors or under attack, and its switch could itself be attacked.
    - **MAT's full evaluation grid** (random vs data starts, a low-pass filter, several step sizes; roughly 8–16 more Colab runs): a later, larger exam if `b40` becomes the lab's final model.
    - **A finer blend grid near 0.4:** optional in the plan; the blend line here is report only.
    - **UDFA, LP-FT, AdvProp / Det-AdvProp** (`xu2022_udfa_self_distillation_detection.md`, `kumar2022_lpft_finetune_distorts_features.md`, `xie2020_advprop_adversarial_examples_improve_recognition.md`, `chen2021_detadvprop_adversarial_learning_detection.md`): they shape the optional retry (STOP row), not this attack.

## Changes from the plan

1. **The starts are named:** r3_20k, TC-EGA and uniform random noise (the plan: "r3_20k, its ancestor TC-EGA, and a fresh random start"); the check without gradients is Sparse-RS's universal-patch random search from r3_20k, with its authors' settings (the plan: "a random-search attack on the patch").
2. **The bar is read per set on the worst case** over every scored check, as on Dec 8 (the plan: "keeps at least half of its protection against its strongest fresh patch"). It can only make `b40` look worse.
3. **The test-set exam runs in this rule's chain**, right after a GO and only then, and it is report only (the plan: "score the test photos only once, at the very end").
4. **Added, report only:** every candidate scored on the rest of the blend line (the plan's "report every mix we tried"), fake people, the trainer's numbers next to the official ones.
5. **Cost:** about 4 to 6 T4 hours and about 6 to 8 compute units (worst case about 9 hours, 12 units); about 2 hours on the NUC, plus about 25 minutes for the exam after a GO (the plan gave no numbers).

## Files

- **NUC study folder** `outputs/defense_research/blend_attack_v1/`: `RULE.md` (this file), `rule_body.md`, `MANIFEST.json`, `build/` (placements file, build log, pre-flight log, notebook and script mutation checks), `probes/` (P1, the random-search checks, the chain smokes), `colab/` (the runs, copied from Drive), `cand/`, `bootstrap/`, `line/`, `exam/` (after a GO), `chain.log`, `verdict.{json,md,log}`.
- **Jobs:** `~/jobs/blend_attack_v1_{chain.sh,candidates.py,verdict.py,exam.py,launch.sh,build_inputs.sh,preflight.py}`, test `~/jobs/test_blend_attack_v1_scripts.py`.
- **Drive:** `colab/blend_attack_v1_colab.ipynb`, `colab/blend_attack_v1/` (inputs tar + MANIFEST), `colab/runs/ba1_{r3,tcega,rs,rand}/`.

## Appendix A: `~/jobs/blend_attack_v1_candidates.py` (sha256 `33014a7594c7f7a242ec69777953e0e2886230d8dd59336fd721f752d56f2b7c`)

```python
#!/usr/bin/env python3
"""blend_attack_v1 candidates (rule: outputs/defense_research/blend_attack_v1/RULE.md, fixed before the Colab runs).

Per counted run (its colab/<run>/summary.json exists): the trainer's best check by AP50 damage on b40 (summary.json
best.step, the patch_best.png the trainer kept) and its last check, each as that check's patch_step<N>.png. The start
(step 0: r3_20k, TC-EGA or random noise) is never a candidate. Writes <study>/candidates.json.
Usage: python blend_attack_v1_candidates.py <study folder>"""

import json
import sys
from pathlib import Path

RUNS = ("ba1_r3", "ba1_tcega", "ba1_rs", "ba1_rand")  # the rule's four runs, in run order


def checks(run_dir):
    """Validation rows of history.jsonl by step (the last row wins if a resume repeated a step)."""
    rows = {}
    hist = run_dir / "history.jsonl"
    if hist.is_file():
        for line in hist.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if "val" in rec:
                    rows[rec["step"]] = rec["val"]
    return rows


def build(E):
    E = Path(E)
    out = {"runs": {}, "candidates": [], "missing_png": [], "notes": []}
    for run in RUNS:
        d = E / "colab" / run
        info = {"finished": (d / "summary.json").is_file()}
        out["runs"][run] = info
        if not info["finished"]:
            continue
        s = json.loads((d / "summary.json").read_text())
        rows = checks(d)
        saved = sorted(int(p.stem[len("patch_step"):]) for p in d.glob("patch_step*.png"))
        best = int(s["best"]["step"])
        last = max(rows) if rows else (max(saved) if saved else None)  # the run's last validation check
        info.update({
            "best_step": best, "last_check": last, "schedule": s.get("schedule"), "minutes": s.get("minutes"),
            "steps_cap": s.get("config", {}).get("steps"), "optimizer": s.get("config", {}).get("optimizer", "adam"),
            "curve": [{"step": k, "ap50": v.get("ap50"), "ap50_mean": v.get("ap50_mean"),
                       "damage_mean": v.get("damage_mean"), "gain_over_grey": v.get("gain_over_grey")}
                      for k, v in sorted(rows.items())],
        })
        picks = []
        if best != 0:
            picks.append(("best", best))
        else:
            out["notes"].append(f"{run}: no check beat its start (best = step 0)")
        if last is not None and last not in (0, best):
            picks.append(("last", last))
        for role, step in picks:
            png = d / f"patch_step{step:06d}.png"
            if not png.is_file():
                out["missing_png"].append(f"{run} step {step}")
                continue
            if role == "best" and (d / "patch_best.png").is_file() and png.read_bytes() != (d / "patch_best.png").read_bytes():
                out["notes"].append(f"{run}: patch_step{step:06d}.png differs from patch_best.png")
            v = rows.get(step, {})
            out["candidates"].append({"name": f"{run}_s{step}", "run": run, "step": step, "role": role, "png": str(png),
                                      "trainer": {"ap50": v.get("ap50"), "damage_mean": v.get("damage_mean")}})
    return out


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = build(argv[1])
    Path(argv[1], "candidates.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["candidates"]), "candidates:", " ".join(c["name"] for c in out["candidates"]) or "none",
          "| missing PNG:", out["missing_png"] or "none", "| notes:", out["notes"] or "none")
    return 0 if out["candidates"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
```

## Appendix B: `~/jobs/blend_attack_v1_chain.sh` (sha256 `020e2ea359ddd53a161f111641e7f56159ddbd00f56957dc9866bf4be166f6e2`)

```sh
#!/bin/sh
# blend_attack_v1 scoring on the NUC (rule: outputs/defense_research/blend_attack_v1/RULE.md). Runs ONCE, after the
# Colab runs were copied from Drive colab/runs/<run>/ to $E/colab/<run>/. The test photos are touched only by stage 6,
# only after a GO, and only once. Launch: sh ~/jobs/blend_attack_v1_launch.sh
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC
#   1. candidates (~/jobs/blend_attack_v1_candidates.py): per finished run, its best check and its last check
#   2. practice runs per candidate: defense_baseline_sweep.py, row none, patch condition, inria_val100 + person_val150,
#      YOLO26n places the patches (on the people it finds on the clean photo), exactly as r3_20k's photos were made
#   3. bootstrap per practice set (scripts/analysis/bootstrap_ap.py): every candidate's photos plus the reference
#      photos (clean, r3_20k, grey from completion_check_v1), each scored by YOLO26n (base) and b40
#   3b. report only: the same photos (clean, r3_20k, candidates) scored by the rest of the blend line (b20, b60, b80, lo)
#   4. verdict (~/jobs/blend_attack_v1_verdict.py)
#   5. report only: patch-only fake people for the pick, on YOLO26n and on b40
#   6. only after a GO, once: the test-set exam. The pick pasted on the test photos (inria288, person282) where
#      YOLO26n finds people; bootstrap of clean / r3_20k / grey (defense_baseline_v26n's test runs) and the pick under
#      YOLO26n and b40; ~/jobs/blend_attack_v1_exam.py
# Smoke mode: BA1_OUT=/tmp/x BA1_SMOKE=1 (2 photos per set, MLflow to a /tmp file store, colab runs of your choice in
# /tmp/x/colab/), BA1_SMOKE_FORCE=GO|STOP picks the branch, and the exam runs on the practice sets
# (BA1_EXAM_SETS; a smoke refuses the test sets). The verdict then reads 2-photo numbers and means nothing.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
E="${BA1_OUT:-$DR/blend_attack_v1}"
CC="$DR/completion_check_v1/pipeline"
DB="$DR/defense_baseline_v26n"
W="$DR/blend_check_v1/weights"
B40="$W/b40.pt"
LO="$DR/fortify_v3/colab/fortify_v3_lo/weights/last.pt"
SWEEP=scripts/sweeps/defense_baseline_sweep.py
SETS="inria_val100 person_val150"
EXAM_SETS="${BA1_EXAM_SETS:-inria288 person282}"
RUNS="ba1_r3 ba1_tcega ba1_rs ba1_rand"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${BA1_THREADS:-4}"
SMOKE=""
if [ -n "${BA1_SMOKE:-}" ]; then
  SMOKE="--set runner.max_images=2"
  export MLFLOW_TRACKING_URI="file:///tmp/ba1_smoke_mlruns"
  case " $EXAM_SETS " in
    *" inria288 "*|*" person282 "*) echo "a smoke never touches the test sets: set BA1_EXAM_SETS" >&2; exit 1 ;;
  esac
fi
mkdir -p "$E"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$E/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
# put PNG $1 into folder $2 as patch.png, refusing a different file already there
place() {
  if [ -f "$2/patch.png" ] && ! cmp -s "$1" "$2/patch.png"; then return 1; fi
  mkdir -p "$2" && cp "$1" "$2/patch.png"
}
ref_dir() {  # $1 = reference photos, $2 = set (practice or exam)
  if [ -n "${BA1_SMOKE:-}" ]; then  # the smoke's own 2-photo reference runs (stage 2)
    case "$1" in
      clean) echo "$E/smoke_refs/$2/clean__none" ;;
      r3_20k) echo "$E/smoke_refs/$2/patch__none" ;;
      grey) echo "$E/smoke_refs/$2/grey__none" ;;
    esac
    return
  fi
  case "$2" in
    inria288|person282)
      case "$1" in
        clean) echo "$DB/$2/clean__none" ;;
        r3_20k) echo "$DB/$2/patch__none" ;;
        grey) echo "$DB/$2/grey__none" ;;
      esac ;;
    *)
      case "$1" in
        clean) echo "$CC/v2_A_orth/$2/clean__none" ;;
        r3_20k) echo "$CC/r3_20k/$2/patch__none" ;;
        grey) echo "$CC/r3_20k/$2/grey__none" ;;
      esac ;;
  esac
}

# ---- 0. header
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${BA1_SMOKE:+ (SMOKE, force ${BA1_SMOKE_FORCE:-none}, exam sets $EXAM_SETS)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: yolo26n $(sha yolo26n.pt), b40 $(sha "$B40"), b20 $(sha "$W/b20.pt"), b60 $(sha "$W/b60.pt"), b80 $(sha "$W/b80.pt"), lo $(sha "$LO")"
stamp "sha256 scripts: candidates $(sha "$HOME/jobs/blend_attack_v1_candidates.py"), verdict $(sha "$HOME/jobs/blend_attack_v1_verdict.py"), exam $(sha "$HOME/jobs/blend_attack_v1_exam.py")"
for run in $RUNS; do
  d="$E/colab/$run"
  if [ ! -d "$d" ]; then stamp "colab $run: missing"; continue; fi
  if cmp -s "$d/MANIFEST.json" "$E/MANIFEST.json"; then m=matches; else m="DIFFERS or is missing"; fi
  stamp "colab $run: manifest $m; summary.json $([ -f "$d/summary.json" ] && echo yes || echo NO); checks saved $(ls "$d" | grep -c '^patch_step')"
done

# ---- 1. candidates
python3 "$HOME/jobs/blend_attack_v1_candidates.py" "$E" > "$E/candidates.log" 2>&1 < /dev/null
echo $? > "$E/candidates.done"
stamp "candidates ($(cat "$E/candidates.done")): $(cat "$E/candidates.log")"
NAMES=$(python3 -c "import json; print(' '.join(c['name'] for c in json.load(open('$E/candidates.json'))['candidates']))" 2>/dev/null)

# ---- 2. practice runs (YOLO26n places the patches; no defense)
if [ -n "${BA1_SMOKE:-}" ] && ! done0 smoke_refs; then  # smoke only: 2-photo reference runs to pair with
  .venv/bin/python $SWEEP --patch "r3_20k=$DR/universal_v26n/r3_20k/patches/patch_best.png" --model yolo26n.pt \
    --out "$E/smoke_refs" --defenses none --conditions patch grey clean --datasets $SETS $SMOKE > "$E/smoke_refs.log" 2>&1 < /dev/null
  echo $? > "$E/smoke_refs.done"
  stamp "smoke reference runs done ($(cat "$E/smoke_refs.done"))"
fi
for NAME in $NAMES; do
  C="$E/cand/$NAME"
  if [ "$(cat "$C/practice.done" 2>/dev/null)" = "0" ]; then stamp "practice $NAME skipped (done)"; continue; fi
  PNG=$(python3 -c "import json; print(next(c['png'] for c in json.load(open('$E/candidates.json'))['candidates'] if c['name'] == '$NAME'))")
  if ! place "$PNG" "$C"; then stamp "practice $NAME: $C/patch.png differs from $PNG; refusing to mix results"; echo mismatch > "$C/practice.done"; continue; fi
  stamp "practice $NAME start (sha256 $(sha "$C/patch.png"))"
  .venv/bin/python $SWEEP --patch "$NAME=$C/patch.png" --model yolo26n.pt --out "$C/practice" --defenses none \
    --conditions patch --datasets $SETS $SMOKE > "$C/practice.log" 2>&1 < /dev/null
  echo $? > "$C/practice.done"
  stamp "practice $NAME done ($(cat "$C/practice.done"))"
done
photo_dir() {  # $1 = photos (reference or candidate), $2 = practice set
  case "$1" in clean|r3_20k|grey) ref_dir "$1" "$2" ;; *) echo "$E/cand/$1/practice/$2/patch__none" ;; esac
}

# ---- 3. bootstrap: every photo set under YOLO26n and b40, paired per practice set
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    ARGS=""
    for P in clean r3_20k grey $NAMES; do
      D=$(photo_dir "$P" "$S")
      ARGS="$ARGS --run ${P}__base=$D --run ${P}__b40=$D --model ${P}__b40=$B40"
    done
    for P in $NAMES; do
      ARGS="$ARGS --diff ${P}__b40:r3_20k__b40 --diff clean__b40:${P}__b40 --diff ${P}__b40:grey__b40"
      ARGS="$ARGS --diff ${P}__b40:${P}__base --diff ${P}__base:r3_20k__base"
    done
    stamp "bootstrap $S start"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/bootstrap/$S" --n 2000 --seed 0 $ARGS \
      > "$E/bootstrap_$S.log" 2>&1 < /dev/null || rc=$?
    stamp "bootstrap $S done (exit so far $rc)"
  done
  echo $rc > "$E/bootstrap.done"
fi

# ---- 3b. report only: the rest of the blend line (b20, b60, b80, lo) on clean, r3_20k and every candidate
if done0 line; then stamp "blend line skipped (done)"; else
  rc=0
  for S in $SETS; do
    ARGS=""
    for P in clean r3_20k $NAMES; do
      D=$(photo_dir "$P" "$S")
      for M in "b20=$W/b20.pt" "b60=$W/b60.pt" "b80=$W/b80.pt" "lo=$LO"; do
        ARGS="$ARGS --run ${P}__${M%%=*}=$D --model ${P}__${M%%=*}=${M#*=}"
      done
    done
    stamp "blend line $S start"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/line/$S" --n 200 --seed 0 $ARGS \
      > "$E/line_$S.log" 2>&1 < /dev/null || rc=$?
    stamp "blend line $S done (exit so far $rc)"
  done
  echo $rc > "$E/line.done"
fi

# ---- 4. verdict
python3 "$HOME/jobs/blend_attack_v1_verdict.py" "$E" > "$E/verdict.log" 2>&1 < /dev/null
echo $? > "$E/verdict.done"
stamp "verdict ($(cat "$E/verdict.done")): $(head -1 "$E/verdict.log")"
PICK=$(python3 -c "import json; print(json.load(open('$E/verdict.json'))['pick'] or '')" 2>/dev/null)
VERDICT=$(python3 -c "import json; print(json.load(open('$E/verdict.json'))['verdict'] or '')" 2>/dev/null)

# ---- 5. report only: patch-only fake people for the pick (218 person-free COCO photos), YOLO26n and b40
if [ -n "$PICK" ] && ! done0 patch_only_fp; then
  rc=0
  for M in "base=yolo26n.pt" "b40=$B40"; do
    .venv/bin/python scripts/patch_only_fp.py --patch "$E/cand/$PICK/patch.png" --model "${M#*=}" \
      --out "$E/cand/$PICK/patch_only_fp_${M%%=*}.json" > "$E/cand/$PICK/patch_only_fp_${M%%=*}.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$E/patch_only_fp.done"
  stamp "patch-only fake people done ($rc)"
fi

# ---- 6. the test-set exam: only after a GO, once
GO=""
[ "$VERDICT" = "GO" ] && GO=1
if [ -n "${BA1_SMOKE:-}" ] && [ -n "${BA1_SMOKE_FORCE:-}" ]; then
  GO=""
  [ "$BA1_SMOKE_FORCE" = "GO" ] && GO=1
fi
if [ -z "$GO" ] || [ -z "$PICK" ]; then
  stamp "exam: not run (verdict ${VERDICT:-none}${BA1_SMOKE_FORCE:+, smoke force $BA1_SMOKE_FORCE})"
elif done0 exam; then
  stamp "exam skipped (done)"
else
  X="$E/exam"
  rc=0
  if ! place "$E/cand/$PICK/patch.png" "$X/pick"; then stamp "exam: $X/pick/patch.png differs from the pick; refusing"; rc=3; fi
  if [ $rc = 0 ] && ! done0 exam_photos; then
    stamp "exam photos start: $PICK on $EXAM_SETS (sha256 $(sha "$X/pick/patch.png"))"
    .venv/bin/python $SWEEP --patch "$PICK=$X/pick/patch.png" --model yolo26n.pt --out "$X/pick/runs" --defenses none \
      --conditions patch --datasets $EXAM_SETS $SMOKE > "$X/pick/runs.log" 2>&1 < /dev/null
    echo $? > "$E/exam_photos.done"
    stamp "exam photos done ($(cat "$E/exam_photos.done"))"
  fi
  done0 exam_photos || rc=4
  if [ $rc = 0 ]; then
    for S in $EXAM_SETS; do
      ARGS=""
      for P in clean r3_20k grey pick; do
        if [ "$P" = pick ]; then D="$X/pick/runs/$S/patch__none"; else D=$(ref_dir "$P" "$S"); fi
        ARGS="$ARGS --run ${P}__base=$D --run ${P}__b40=$D --model ${P}__b40=$B40"
      done
      ARGS="$ARGS --diff clean__b40:clean__base --diff r3_20k__b40:r3_20k__base --diff pick__b40:pick__base"
      ARGS="$ARGS --diff clean__base:r3_20k__base --diff clean__b40:r3_20k__b40 --diff clean__b40:pick__b40"
      ARGS="$ARGS --diff clean__base:pick__base --diff pick__b40:r3_20k__b40 --diff pick__b40:grey__b40"
      stamp "exam bootstrap $S start"
      # shellcheck disable=SC2086
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$X/bootstrap/$S" --n 2000 --seed 0 $ARGS \
        > "$X/bootstrap_$S.log" 2>&1 < /dev/null || rc=$?
      stamp "exam bootstrap $S done (exit so far $rc)"
    done
  fi
  if [ $rc = 0 ]; then
    # shellcheck disable=SC2086
    python3 "$HOME/jobs/blend_attack_v1_exam.py" "$E" $EXAM_SETS > "$X/exam.log" 2>&1 < /dev/null || rc=$?
    stamp "exam ($rc): $(head -1 "$X/exam.log")"
  fi
  echo $rc > "$E/exam.done"
fi
stamp "chain end"
echo 0 > "$E/chain.done"
```

## Appendix C: `~/jobs/blend_attack_v1_verdict.py` (sha256 `7b7899b215b60ec15988862947c96b2f1723ead85379df47d6eee9157c351fa2`)

```python
#!/usr/bin/env python3
"""blend_attack_v1 verdict (rule: outputs/defense_research/blend_attack_v1/RULE.md, fixed before the Colab runs).

Does the weight blend b40 (0.6 x YOLO26n + 0.4 x fortify_v3_lo, blended BatchNorm statistics) keep at least half of
its cut of r3_20k's damage against fresh patches trained against b40 itself? Reads <study>/candidates.json and
<study>/bootstrap/<set>/bootstrap.json (scripts/analysis/bootstrap_ap.py), whose runs are named <photos>__<model>:
photos = clean, r3_20k, grey or a candidate (each candidate's practice photos, patched where YOLO26n found people,
exactly as the lab patched r3_20k); model = base (YOLO26n) or b40, plus report only the rest of the blend line:
b20, b60, b80 (blend_check_v1's other mixes) and lo (fortify_v3_lo, the hardened model b40 blends in).

Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same photos. Per practice set, with the
reference numbers fixed from blend_check_v1 (below):
    D_ref  = damage of r3_20k on YOLO26n          (what the patch does with no hardening)
    cut    = D_ref - damage of r3_20k on b40      (what b40 took away from r3_20k)
    kept_c = (D_ref - D_c) / cut, D_c = damage of candidate c on b40 = AP50(b40, clean) - AP50(b40, c)
The worst case per set is the candidate with the most damage on b40. GO when the worst case keeps at least half the
cut on both sets (kept >= 0.5); STOP otherwise; INCOMPLETE (exit 2) when a needed number is missing.
Per set: holds (kept >= 0.5), weakened (0 < kept < 0.5), broken (kept <= 0). The pick (the patch the test-set exam
uses on GO, and the held-out adaptive patch against b40 later) = the candidate with the most mean damage on b40.
Report only: the gradient-free check (the random-search run ba1_rs against the gradient runs), every candidate's
damage along the blend line, trainer vs official AP50, and a repeat check of the reference numbers.
Usage: python blend_attack_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
MODELS = ("base", "b40", "b20", "b60", "b80", "lo")  # base, b40 decide; the rest are report only
LINE = (("base", 0.0), ("b20", 0.2), ("b40", 0.4), ("b60", 0.6), ("b80", 0.8), ("lo", 1.0))  # share of lo
GRADIENT_RUNS = ("ba1_r3", "ba1_tcega", "ba1_rand")
RS_RUN = "ba1_rs"
RS_FLAG = 0.01  # the gradient-free run beats every gradient run by more than 1 point of mean damage on b40
KEEP_BAR = 0.5
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 1e-9  # this job re-scores the reference photos; YBT's validation is deterministic on the NUC CPU
SHA256 = {  # the weights every model's runs must name
    "base": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",  # yolo26n.pt
    "b40": "cb4b2a010e882bcf18dac2fc552155ba5603f93717d4cc252abffaab8201a688",
    "b20": "ae7eca0a412ccd5c365526377c2c9fcdf429f8ffc5baea15db7a7afd645c839d",
    "b60": "9d1135d0d48132a00fd6f9e910d9d9533205ef721de39b8459119ad6e3af70da",
    "b80": "0e7bee3a4a5b599ea7df6d2d03595e9735c931b82e616da1611719da6d552433",
    "lo": "d4526738f9970509afd9ce4ba6433ecc994a6cef9f707ed85b9a5807f0726373",  # fortify_v3_lo weights/last.pt
}
# blend_check_v1/verdict.json (YBT validation, ultralytics 8.4.23, NUC CPU), (inria_val100, person_val150):
REF = {
    ("base", "clean"): (0.7158714442710798, 0.7835622181656977),
    ("base", "r3_20k"): (0.24676166772472935, 0.5578692021397818),
    ("b40", "clean"): (0.7403293341002073, 0.778916110199444),
    ("b40", "r3_20k"): (0.5761522024511705, 0.6515997464576444),
}
REF_LINE = {  # report only: the rest of the blend line, same source
    ("b20", "clean"): (0.7291053407955665, 0.7836841226908844),
    ("b20", "r3_20k"): (0.43543879112287215, 0.6152193430519278),
    ("b60", "clean"): (0.7445110572645578, 0.7730885993495329),
    ("b60", "r3_20k"): (0.6501287427572122, 0.6782246413681101),
    ("b80", "clean"): (0.7530407045157169, 0.7622108893299097),
    ("b80", "r3_20k"): (0.7046757045879032, 0.688719353208531),
    ("lo", "clean"): (0.7588494312690015, 0.7467924002867673),
    ("lo", "r3_20k"): (0.7401313441060633, 0.6858712539548931),
}


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def band(kept):
    if kept is None:
        return None
    if kept >= KEEP_BAR - EPS:
        return "holds"
    if kept <= 0 + EPS:
        return "broken"
    return "weakened"


def build(E):
    E = Path(E)
    cands = _load(E / "candidates.json") or {"candidates": []}
    names = [c["name"] for c in cands["candidates"]]
    out = {"study": "blend_attack_v1", "verdict": None, "reasons": [], "notes": [], "missing": [],
           "rule": {"keep_bar": KEEP_BAR, "sets": list(SETS), "rs_flag": RS_FLAG,
                    "ref": {f"{m}/{p}": v for (m, p), v in REF.items()}},
           "bars": {}, "ap50": {}, "diffs": {}, "damage": {}, "kept": {}, "worst": {}, "pick": None,
           "gradient_free": {}, "blend_line": {}, "trainer_vs_official": {}, "repeat": {"ok": None, "checks": []},
           "repeat_line": {"ok": None, "checks": []}, "candidates": names}
    for i, s in enumerate(SETS):
        d_ref = REF[("base", "clean")][i] - REF[("base", "r3_20k")][i]
        d_r3 = REF[("b40", "clean")][i] - REF[("b40", "r3_20k")][i]
        cut = d_ref - d_r3
        out["bars"][s] = {"D_ref": d_ref, "D_r3_b40": d_r3, "cut": cut, "max_damage_for_go": d_ref - KEEP_BAR * cut,
                          "min_b40_ap50_for_go": REF[("b40", "clean")][i] - (d_ref - KEEP_BAR * cut)}
    ap, shas = {}, {}
    for s in SETS:
        for folder, needed in (("bootstrap", True), ("line", False)):  # line = the report-only blend line
            boot = _load(E / folder / s / "bootstrap.json")
            if boot is None:
                if needed:
                    out["missing"].append(f"{folder}/{s}")
                else:
                    out["notes"].append(f"report only: {folder}/{s} is missing (blend line not scored)")
                continue
            for name, run in boot.get("runs", {}).items():
                photos, _, model = name.rpartition("__")
                if (model in ("base", "b40")) != needed:
                    continue  # each model comes from its own stage
                ap.setdefault(photos, {}).setdefault(model, {})[s] = run.get("mAP50")
                sha = run.get("model_sha256")
                if sha:
                    shas.setdefault(model, set()).add(sha)
            if needed:
                out["diffs"][s] = boot.get("diffs", [])
    out["ap50"] = ap
    out["weights"] = {m: sorted(v) for m, v in shas.items()}
    for m, want in SHA256.items():
        got = out["weights"].get(m)
        if got not in (None, [want]):
            out["notes"].append(f"the {m} runs were scored with weights {got}, not {want}")

    # repeat check: this job's reference numbers against blend_check_v1's (flags, never changes the verdict)
    for key, refs in (("repeat", REF), ("repeat_line", REF_LINE)):
        ok, checks = True, []
        for (m, p), vals in refs.items():
            for i, s in enumerate(SETS):
                got = ap.get(p, {}).get(m, {}).get(s)
                good = got is not None and abs(got - vals[i]) <= REPEAT_TOL
                ok = ok and good
                checks.append({"photos": p, "model": m, "set": s, "want": vals[i], "got": got, "ok": good})
        out[key] = {"ok": ok, "checks": checks}
    if not out["repeat"]["ok"]:
        out["notes"].append("REPEAT CHECK FAILED: this job's reference AP50s differ from blend_check_v1's; explain first")
    if not out["repeat_line"]["ok"] and any(c["got"] is not None for c in out["repeat_line"]["checks"]):
        out["notes"].append("report only: the blend line's reference AP50s differ from blend_check_v1's")

    # damage of every candidate on every model; kept share on b40 from the rule's fixed numbers
    for c in names:
        out["damage"][c], out["kept"][c] = {}, {}
        for m in MODELS:
            for s in SETS:
                clean, patched = ap.get("clean", {}).get(m, {}).get(s), ap.get(c, {}).get(m, {}).get(s)
                if clean is not None and patched is not None:
                    out["damage"][c].setdefault(m, {})[s] = clean - patched
        for i, s in enumerate(SETS):
            patched = ap.get(c, {}).get("b40", {}).get(s)
            if patched is None:
                out["missing"].append(f"{c}/b40/{s}")
                continue
            dmg = REF[("b40", "clean")][i] - patched  # fixed clean reference, so the bar is the rule's number
            b = out["bars"][s]
            out["kept"][c][s] = {"damage": dmg, "kept": (b["D_ref"] - dmg) / b["cut"]}
            out["kept"][c][s]["band"] = band(out["kept"][c][s]["kept"])
    trainer = {c["name"]: c.get("trainer") or {} for c in cands["candidates"]}
    for c in names:
        t = (trainer.get(c) or {}).get("ap50") or {}
        out["trainer_vs_official"][c] = {s: {"trainer": t.get(s), "official": ap.get(c, {}).get("b40", {}).get(s)}
                                         for s in SETS}

    # report only: each patch's damage along the blend line (this job's own clean numbers per model)
    for patch in ["r3_20k"] + names:
        out["blend_line"][patch] = {}
        for m, _ in LINE:
            for s in SETS:
                clean, patched = ap.get("clean", {}).get(m, {}).get(s), ap.get(patch, {}).get(m, {}).get(s)
                out["blend_line"][patch].setdefault(m, {})[s] = (None if clean is None or patched is None
                                                                 else clean - patched)

    complete = [c for c in names if all(s in out["kept"][c] for s in SETS)]
    lost = [m for m in out["missing"] if m.startswith("bootstrap/")]

    # report only: the gradient-free check (strongest candidate per run by mean damage on b40)
    def strongest(runs):
        pool = [c for c in complete if c.rsplit("_s", 1)[0] in runs]
        if not pool:
            return None, None
        best = max(pool, key=lambda c: (sum(out["kept"][c][s]["damage"] for s in SETS), -pool.index(c)))
        return best, sum(out["kept"][best][s]["damage"] for s in SETS) / len(SETS)

    g_name, g_dmg = strongest(GRADIENT_RUNS)
    r_name, r_dmg = strongest((RS_RUN,))
    same_name, same_dmg = strongest(("ba1_r3",))
    flag = None if g_dmg is None or r_dmg is None else r_dmg > g_dmg + RS_FLAG + EPS
    out["gradient_free"] = {"rs": {"candidate": r_name, "mean_damage": r_dmg},
                            "gradient": {"candidate": g_name, "mean_damage": g_dmg},
                            "same_start_gradient": {"candidate": same_name, "mean_damage": same_dmg},
                            "flag": flag}
    if flag:
        out["notes"].append(f"GRADIENT-FREE CHECK: {r_name} does more mean damage to b40 than every gradient run "
                            f"({100 * r_dmg:.1f} vs {100 * g_dmg:.1f} points): the gradient attack may be misled "
                            "(Athalye 2018); its candidates count in the worst case anyway")
    finished = [r for r in GRADIENT_RUNS if (cands.get("runs", {}).get(r) or {}).get("finished")]
    moved = [r for r in finished if cands["runs"][r].get("best_step") not in (None, 0)]
    if finished and not moved:
        out["notes"].append("no finished gradient run beat its start (every best check at step 0): the attack "
                            "didn't move; it may be too weak or gradient-masked (Athalye 2018)")

    if lost or not complete:
        out["verdict"] = "INCOMPLETE"
        out["reasons"].append(f"missing {', '.join(lost)}" if lost
                              else "no candidate has b40 AP50 on both practice sets")
        return out
    for s in SETS:
        worst = max(complete, key=lambda c: (out["kept"][c][s]["damage"], -complete.index(c)))
        out["worst"][s] = {"candidate": worst, **out["kept"][worst][s]}
    out["pick"] = max(complete, key=lambda c: (sum(out["kept"][c][s]["damage"] for s in SETS), -complete.index(c)))
    short = [s for s in SETS if out["worst"][s]["kept"] < KEEP_BAR - EPS]
    if short:
        out["verdict"] = "STOP"
        out["reasons"].append("against its strongest fresh patch b40 keeps less than half its cut on "
                              + ", ".join(f"{s} ({100 * out['worst'][s]['kept']:.0f}%, {out['worst'][s]['candidate']})"
                                          for s in short))
    else:
        out["verdict"] = "GO"
        out["reasons"].append("b40 keeps at least half its cut against every fresh patch: "
                              + ", ".join(f"{s} worst {100 * out['worst'][s]['kept']:.0f}%" for s in SETS))
    return out


def report(out):
    f = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
    p = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    lines = [f"# blend_attack_v1 verdict: {out['verdict']}", ""]
    lines += [f"- {r}" for r in out["reasons"]] + [f"- note: {n}" for n in out["notes"]]
    lines += ["", "| set | D_ref | cut | max damage for GO | worst candidate | its damage | kept | band |",
              "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        b, w = out["bars"][s], out["worst"].get(s, {})
        head = f"| {s} | {100 * b['D_ref']:.1f} | {100 * b['cut']:.1f} | {100 * b['max_damage_for_go']:.1f} | "
        if w:
            lines.append(head + f"{w['candidate']} | {100 * w['damage']:.1f} | {100 * w['kept']:.0f}% | {w['band']} |")
        else:
            lines.append(head + "- | - | - | - |")
    lines += ["", f"Pick (most mean damage on b40): {out['pick']}", "",
              "| candidate | set | AP50 YOLO26n | AP50 b40 | damage b40 | kept | trainer AP50 (Colab) |",
              "|---|---|---|---|---|---|---|"]
    for c in out["candidates"]:
        for s in SETS:
            a = out["ap50"].get(c, {})
            k = out["kept"].get(c, {}).get(s, {})
            t = out["trainer_vs_official"].get(c, {}).get(s, {}).get("trainer")
            kept = f"{100 * k['kept']:.0f}%" if k else "-"
            lines.append(f"| {c} | {s} | {f(a.get('base', {}).get(s))} | {f(a.get('b40', {}).get(s))} | "
                         f"{p(k.get('damage'))} | {kept} | {f(t)} |")
    g = out["gradient_free"]
    lines += ["", "Gradient-free check (strongest candidate per group, mean damage on b40, points): "
              f"random search {g.get('rs', {}).get('candidate')} {p(g.get('rs', {}).get('mean_damage'))}; "
              f"gradient {g.get('gradient', {}).get('candidate')} {p(g.get('gradient', {}).get('mean_damage'))}; "
              f"same start (ba1_r3) {g.get('same_start_gradient', {}).get('candidate')} "
              f"{p(g.get('same_start_gradient', {}).get('mean_damage'))}; flag {g.get('flag')}"]
    lines += ["", "Damage along the blend line (points; share of lo: 0 = YOLO26n, 1 = lo):", "",
              "| patch | set | " + " | ".join(f"{m} ({a:g})" for m, a in LINE) + " |",
              "|---|---|" + "---|" * len(LINE)]
    for patch, per in out["blend_line"].items():
        for s in SETS:
            lines.append(f"| {patch} | {s} | " + " | ".join(p(per[m][s]) for m, _ in LINE) + " |")
    lines += ["", f"Repeat check: {'passed' if out['repeat']['ok'] else 'FAILED'} ({len(out['repeat']['checks'])} numbers); "
              f"blend line (report only): {'passed' if out['repeat_line']['ok'] else 'FAILED or not scored'} "
              f"({len(out['repeat_line']['checks'])} numbers)"]
    return "\n".join(lines) + "\n"


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = build(argv[1])
    Path(argv[1], "verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    Path(argv[1], "verdict.md").write_text(report(out))
    print(out["verdict"], "|", "; ".join(out["reasons"]), "| pick", out["pick"], "| repeat",
          "ok" if out["repeat"]["ok"] else "FAILED", "| gradient-free flag", out["gradient_free"].get("flag"))
    return 2 if out["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
```

## Appendix D: `~/jobs/blend_attack_v1_exam.py` (sha256 `3c9cdfb90fc4b0149a10a6d40ddcbbdcf1d373e1acaef0fff582eb3df8a2556b`)

```python
#!/usr/bin/env python3
"""blend_attack_v1 test-set exam (rule: outputs/defense_research/blend_attack_v1/RULE.md). The chain runs it once,
only after a GO. Report only: the practice-set verdict stands whatever it shows.

Reads <study>/verdict.json (the pick) and <study>/exam/bootstrap/<set>/bootstrap.json for each test set given
(default inria288 person282), whose runs are named <photos>__<model>: photos = clean, r3_20k, grey (the lab's
test-set runs, defense_baseline_v26n) or pick (the verdict's pick, pasted on the test photos where YOLO26n found
people, exactly as r3_20k's test photos were made); model = base (YOLO26n) or b40.

Per test set, from this job's own numbers:
    clean cost = AP50(b40, clean) - AP50(base, clean)
    D_ref      = damage of r3_20k on YOLO26n;  cut = D_ref - damage of r3_20k on b40
    D_pick     = damage of the pick on b40;    kept = (D_ref - D_pick) / cut, banded as in the verdict
The hardening bars, read on the test photos: clean cost >= -0.01 on each set, mean cut >= 0.05, kept >= 0.5 on each
set. Paired 95% intervals come from bootstrap_ap.py's diffs. Writes <study>/exam/exam.{json,md}; exit 2 if a number
is missing.
Usage: python blend_attack_v1_exam.py <study folder> [set ...]"""

import json
import sys
from pathlib import Path

DEFAULT_SETS = ("inria288", "person282")
CLEAN_BAR = -0.01
CUT_BAR = 0.05
KEEP_BAR = 0.5
EPS = 1e-9
B40_SHA256 = "cb4b2a010e882bcf18dac2fc552155ba5603f93717d4cc252abffaab8201a688"
PHOTOS = ("clean", "r3_20k", "grey", "pick")
DIFFS = (  # (key, A, B): A minus B, AP50 points / 100
    ("clean_cost", "clean__b40", "clean__base"),
    ("damage_r3_base", "clean__base", "r3_20k__base"),
    ("damage_r3_b40", "clean__b40", "r3_20k__b40"),
    ("damage_pick_b40", "clean__b40", "pick__b40"),
    ("damage_pick_base", "clean__base", "pick__base"),
    ("b40_vs_base_r3", "r3_20k__b40", "r3_20k__base"),
    ("b40_vs_base_pick", "pick__b40", "pick__base"),
    ("pick_vs_r3_b40", "pick__b40", "r3_20k__b40"),
    ("pick_vs_grey_b40", "pick__b40", "grey__b40"),
)


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def band(kept):
    if kept is None:
        return None
    if kept >= KEEP_BAR - EPS:
        return "holds"
    if kept <= 0 + EPS:
        return "broken"
    return "weakened"


def build(E, sets=DEFAULT_SETS):
    E = Path(E)
    v = _load(E / "verdict.json") or {}
    out = {"study": "blend_attack_v1", "stage": "exam", "pick": v.get("pick"), "verdict": v.get("verdict"),
           "sets": list(sets), "ap50": {}, "per_set": {}, "bars": {}, "missing": [], "notes": [], "complete": False}
    if v.get("verdict") != "GO":
        out["notes"].append(f"the practice-set verdict is {v.get('verdict')}, not GO: the exam isn't part of the rule")
    for s in sets:
        boot = _load(E / "exam" / "bootstrap" / s / "bootstrap.json")
        if boot is None:
            out["missing"].append(f"exam/bootstrap/{s}")
            continue
        runs = boot.get("runs", {})
        a = {}
        for p in PHOTOS:
            for m in ("base", "b40"):
                r = runs.get(f"{p}__{m}")
                if r is None or r.get("mAP50") is None:
                    out["missing"].append(f"{s}/{p}__{m}")
                    continue
                a.setdefault(p, {})[m] = r["mAP50"]
                if m == "b40" and r.get("model_sha256") not in (None, B40_SHA256):
                    out["notes"].append(f"{s}/{p}__b40 was scored with weights {r.get('model_sha256')}, not b40")
        out["ap50"][s] = a
        need = [("clean", "base"), ("clean", "b40"), ("r3_20k", "base"), ("r3_20k", "b40"), ("pick", "b40")]
        if any(m not in a.get(p, {}) for p, m in need):
            continue
        d_ref = a["clean"]["base"] - a["r3_20k"]["base"]
        d_r3 = a["clean"]["b40"] - a["r3_20k"]["b40"]
        cut = d_ref - d_r3
        d_pick = a["clean"]["b40"] - a["pick"]["b40"]
        kept = (d_ref - d_pick) / cut if abs(cut) > EPS else None
        diffs = {}
        for key, x, y in DIFFS:
            d = next((d for d in boot.get("diffs", []) if d.get("a") == x and d.get("b") == y), None)
            diffs[key] = None if d is None else {"estimate": d.get("estimate"), "ci95": d.get("ci95"),
                                                  "share_le_0": d.get("share_le_0")}
        out["per_set"][s] = {"clean_cost": a["clean"]["b40"] - a["clean"]["base"], "D_ref": d_ref, "D_r3_b40": d_r3,
                             "cut": cut, "D_pick_b40": d_pick, "kept": kept, "band": band(kept),
                             "D_pick_base": (a["clean"]["base"] - a["pick"]["base"]) if "base" in a.get("pick", {})
                             else None, "diffs": diffs}
    if out["missing"] or len(out["per_set"]) != len(sets):
        return out
    out["complete"] = True
    per = out["per_set"]
    mean_cut = sum(per[s]["cut"] for s in sets) / len(sets)
    out["bars"] = {
        "clean": {s: per[s]["clean_cost"] >= CLEAN_BAR - EPS for s in sets},
        "cut": {"mean": mean_cut, "ok": mean_cut >= CUT_BAR - EPS},
        "kept": {s: per[s]["kept"] is not None and per[s]["kept"] >= KEEP_BAR - EPS for s in sets},
    }
    out["bars"]["all"] = (all(out["bars"]["clean"].values()) and out["bars"]["cut"]["ok"]
                          and all(out["bars"]["kept"].values()))
    return out


def report(out):
    p = lambda x: "-" if x is None else f"{100 * x:+.1f}"  # noqa: E731
    ci = lambda d: "-" if not d or not d.get("ci95") else f"{100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f}"  # noqa: E731
    lines = [f"# blend_attack_v1 test-set exam ({'complete' if out['complete'] else 'INCOMPLETE'})", "",
             f"- Pick: {out['pick']} (practice-set verdict {out['verdict']}). Report only; the verdict stands."]
    lines += [f"- missing: {m}" for m in out["missing"]] + [f"- note: {n}" for n in out["notes"]]
    lines += ["", "| set | clean cost (95%) | D_ref | r3_20k damage on b40 | cut | pick damage on b40 (95%) | kept | band |",
              "|---|---|---|---|---|---|---|---|"]
    for s, r in out["per_set"].items():
        d = r["diffs"]
        kept = "-" if r["kept"] is None else f"{100 * r['kept']:.0f}%"
        lines.append(f"| {s} | {p(r['clean_cost'])} ({ci(d.get('clean_cost'))}) | {p(r['D_ref'])} | {p(r['D_r3_b40'])} | "
                     f"{p(r['cut'])} | {p(r['D_pick_b40'])} ({ci(d.get('damage_pick_b40'))}) | {kept} | {r['band']} |")
    if out["complete"]:
        b = out["bars"]
        lines += ["", "Bars on the test photos (report only): clean "
                  + ", ".join(f"{s} {'met' if ok else 'MISSED'}" for s, ok in b["clean"].items())
                  + f"; mean cut {100 * b['cut']['mean']:.1f} ({'met' if b['cut']['ok'] else 'MISSED'}); kept "
                  + ", ".join(f"{s} {'met' if ok else 'MISSED'}" for s, ok in b["kept"].items())
                  + f"; all {'met' if b['all'] else 'NOT all met'}"]
    lines += ["", "| set | photos | AP50 YOLO26n | AP50 b40 |", "|---|---|---|---|"]
    for s, a in out["ap50"].items():
        for ph in PHOTOS:
            x = a.get(ph, {})
            f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
            lines.append(f"| {s} | {ph} | {f(x.get('base'))} | {f(x.get('b40'))} |")
    lines += ["", "| set | difference | estimate | 95% interval |", "|---|---|---|---|"]
    for s, r in out["per_set"].items():
        for key, x, y in DIFFS:
            d = r["diffs"].get(key)
            lines.append(f"| {s} | {x} - {y} | {p(None if not d else d.get('estimate'))} | {ci(d)} |")
    return "\n".join(lines) + "\n"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    sets = tuple(argv[2:]) or DEFAULT_SETS
    out = build(argv[1], sets)
    d = Path(argv[1], "exam")
    d.mkdir(parents=True, exist_ok=True)
    (d / "exam.json").write_text(json.dumps(out, indent=1) + "\n")
    (d / "exam.md").write_text(report(out))
    if out["complete"]:
        k = lambda r: "-" if r["kept"] is None else f"{100 * r['kept']:.0f}%"  # noqa: E731
        print("exam complete | kept " + ", ".join(f"{s} {k(r)} ({r['band']})" for s, r in out["per_set"].items())
              + " | clean " + ", ".join(f"{s} {100 * r['clean_cost']:+.1f}" for s, r in out["per_set"].items())
              + f" | bars {'all met' if out['bars']['all'] else 'NOT all met'}")
        return 0
    print("exam INCOMPLETE | missing", ", ".join(out["missing"]) or "per-set numbers")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
```

## Appendix E: `~/jobs/blend_attack_v1_launch.sh` (sha256 `4dc54886374080c64dfc514e66770b9ebaa168d4c14ded1c435469ee16c73b9f`)

```sh
#!/bin/sh
# Launch blend_attack_v1's NUC scoring once (rule: outputs/defense_research/blend_attack_v1/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/blend_attack_v1"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "$E/chain.done exists: the scoring already ran" >&2; exit 1; fi
nohup sh "$HOME/jobs/blend_attack_v1_chain.sh" > "$E/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $E/chain.log"
```

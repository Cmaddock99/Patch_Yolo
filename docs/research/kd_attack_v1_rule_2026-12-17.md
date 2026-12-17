# kd_attack_v1: fresh patches trained against kd_v1's pick w30_b80 (rule)

Fixed 2026-12-17 10:23 PST by Hermes (Claude), before any training step, with Colin's OK ("ok to all. im not against a 5th starting patch but if you feel its not needed then its up to you", 2026-12-17 10:23 (read time; session index not yet updated), given on the review copy `Reports/Rule - Distilled Blend Re-attack kd_attack_v1 2026-12-17.pdf` (the 5th start left to Hermes: not added)). Committed copy: AP `docs/research/kd_attack_v1_rule_2026-12-17.md`, in the same commit as the notebook, its generator and a test that pins the notebook's settings cell (below) to this file; the git timestamp is the proof it came first. The practice sets decide; the test photos are scored once, by the scoring chain, and only after a GO.

## Why

- **The distillation study's pick `w30_b80` passed every hardening bar on the practice photos** (`kd_v1`, Dec 16; Results Tables §AF). `w30_b80` = 0.2 × YOLO26n + 0.8 × `kd_v1_w30`, where `kd_v1_w30` is `fortify_v3_lo`'s recipe (a fine-tune against a pool of patches) plus a clean-teacher feature loss at weight 30 (a frozen YOLO26n sees each photo; the student learns to match its features). Against YOLO26n: clean AP50 −0.6 (INRIA) / −0.9 (COCO); r3_20k's damage cut from 46.9 to −2.2 points (INRIA: on `w30_b80` the patched photos score higher than the clean ones) and from 22.6 to 8.1 (COCO), a mean cut of 31.8 (`b40`: 20.2); held-out patches alone read as a person on 0.5% of the person-free photos (bar 2.0%).
- **Every patch in that check was made against another model.** `b40`, the earlier hardened blend, held against four fresh patches trained against it (`blend_attack_v1`, Dec 15–16, §AE: kept at least 76% / 83% of its cut on the practice sets, 80% / 94% on the test photos). `w30_b80` hasn't been attacked yet. Bayer 2026 found that detectors hardened by adversarial training shrug off old patches but still lose 0.05–0.18 AP to a fresh patch made against them. Distillation-based defenses also have a history of hiding their gradients rather than becoming robust (defensive distillation was broken by Carlini & Wagner 2017); `kd_v1`'s loss is different (feature matching to a clean teacher, no temperature), but the gradient-free run below checks for it.
- **Colin picked this study** (2026-12-17, "build a fresh patch aimed at w30_b80, as we did for b40. If it holds up, score it once on the test photos. lets get started on this"; the KD_BETTER row of `kd_v1`'s rule and `Reports/Distillation Results 2026-12-16.pdf`). So this rule is `blend_attack_v1`'s with only the model under attack changed.

## Question

Does `w30_b80` keep at least half of what it took away from r3_20k when the attacker trains fresh patches against `w30_b80` itself (three starts, plus a search that uses no gradients), run until more steps stop helping?

**Threat scope:** white box, full gradients of `w30_b80` (the random-search run uses only its outputs). One universal patch, the same on every person: torso, 0.25 × person height (±15% size jitter in training); `w30_b80` only (no defense in front). Full-body textures, scattered small patches and per-photo patches are not tested.

## The model under attack

`w30_b80.pt` (sha256 `ab7d58af8249d0eb…`; NUC `outputs/defense_research/kd_v1/weights/w30_b80.pt`), made by YBT `scripts/analysis/blend_weights.py --a yolo26n.pt --b kd_v1/colab/kd_v1_w30/weights/last.pt --alpha 0.8` (every float entry blended, BatchNorm's running statistics included; record `w30_b80.json`). It is the file `kd_v1` scored. The trainer keeps the model in eval mode, so BatchNorm uses these blended statistics, as `w30_b80` would run for real. Neither warm start (r3_20k, TC-EGA) was in `kd_v1_w30`'s patch pool (`fortify_v3_lo`'s: 50 APDE training-split patches with every TC-EGA variant left out, plus 7 uniform-noise and 7 grey starts).

**Known before this study** (practice sets, person AP50, YBT's validation, ultralytics 8.4.23; `kd_v1/verdict.json`):

| Photos | YOLO26n (INRIA / COCO) | `w30_b80` (INRIA / COCO) | damage on `w30_b80`, points | kept |
|---|---|---|---|---|
| clean | 0.7159 / 0.7836 | 0.7103 / 0.7745 | | |
| r3_20k (the bar's reference) | 0.2468 / 0.5579 | 0.7320 / 0.6931 | −2.2 / 8.1 | 100% / 100% |
| grey square | 0.6753 / 0.6346 | 0.7373 / 0.6949 | −2.7 / 8.0 | 101% / 101% |
| `fa1_r3_s4000` (the fresh patch against the hardened pilot, Dec 8) | 0.3117 / 0.5925 | 0.7194 / 0.6969 | −0.9 / 7.8 | 97% / 103% |
| `v2_A_orth` (an adaptive patch against the patch finder) | 0.3409 / 0.6001 | 0.7393 / 0.7032 | −2.9 / 7.1 | 101% / 107% |
| `v3_R_orth_s12000` (the same, round 3) | 0.3586 / 0.6032 | 0.7276 / 0.6943 | −1.7 / 8.0 | 99% / 101% |
| `ba1_r3_s8000` (the fresh patch against `b40`, Dec 15) | 0.1971 / 0.5524 | 0.7186 / 0.6851 | −0.8 / 8.9 | 97% / 94% |

On INRIA every one of these patches raises `w30_b80`'s AP50 above its clean number. On COCO only `ba1_r3_s8000`, made against `b40`, does more damage than r3_20k (8.9 vs 8.1 points); by this rule's measure every old patch keeps at least 94% of the cut.

This study's other two starts, scored the same way by the trainer's step-0 check in the pre-flight (whose r3_20k check gave exactly the numbers above): TC-EGA 0.7022 / 0.6858 on `w30_b80`, i.e. 0.8 / 8.9 points of damage (kept 94% / 95%); the random-noise start 0.7371 / 0.7126 (−2.7 / 6.2). Starts never count as candidates.

## The attacks (Colab T4)

**Common settings:** `blend_attack_v1`'s recipe, itself fortify_v1_attack's (`universal_patch.py`: `--loss boxmax`, hinge margin −1.5, TV 0.02, a 300 px patch at scale 0.25, targets gt+det at conf 0.4 from the attacked model, people under 40 px skipped, the trainer's default random transforms (size ±15%, position, rotation up to 10°, brightness, contrast, noise), batch 16, lr 0.002, a check every 500 steps, seed 0, full precision, a cap of 20,000 steps). Every check scores the patch as the lab does (YOLO26n's placements on the practice photos, exported from completion_check_v1's r3_20k runs, and YBT's validation on `w30_b80`), and the best patch and the plateau follow the **AP50 damage** (clean − patched, mean of the two practice sets). Only the weights change from `blend_attack_v1`'s settings (a test checks it), plus a fixed `PYTHONHASHSEED=0` for the trainer (`kd_v1` found that patch-pool fine-tunes repeat only with it fixed; no setting changes). The trainer file is byte-identical to `blend_attack_v1`'s (same sha256 in both MANIFESTs).

Ultralytics 8.4.23 on Colab (the version YBT scores with). The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/kd_attack_v1_rule_2026-12-17.md): do not edit -----------
TRAINER = f'cd {C} && PYTHONHASHSEED=0 python {C}/universal_patch.py'
COMMON = (f'--weights {C}/weights/w30_b80.pt --device cuda --seed 0 --resume '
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
    'ka1_r3': f'--init {C}/inits/r3_20k.png',
    'ka1_tcega': f'--init {C}/inits/tcega_yolov5.png',
    'ka1_rs': (f'--init {C}/inits/r3_20k.png --optimizer rs --rs-alpha-init 0.3 --rs-batch 30 '
               '--rs-resample 2000 --lr-decays 0'),
    'ka1_rand': '--init random',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

| Name | Start | How | Why |
|---|---|---|---|
| `ka1_r3` | r3_20k (sha256 `1a99cdc5…`), the strongest patch against YOLO26n | gradients (Adam) | the attacker adapts the best known patch to `w30_b80` |
| `ka1_tcega` | TC-EGA yolov5 (APDE), r3_20k's own start | gradients | the whole recipe that made r3_20k, aimed at `w30_b80` from the beginning |
| `ka1_rs` | r3_20k | random search, no gradients | the check against misleading gradients (below) |
| `ka1_rand` | uniform random noise (seed 0) | gradients | a fresh start that owes nothing to earlier patches |

- Colab runs them in this order. All four are resumable: a disconnect just needs Run all again; a finished run is skipped.
- **Not run** (each a possible later study): the same re-attack of `w10_b80` (offered in `kd_v1`'s KD_BETTER row; it would double the Colab cost, so here its numbers are only reported), a warm start from `blend_attack_v1`'s pick `ba1_r3_s8000`, MAT's full evaluation grid, and a finer blend grid near 0.8.

## The random-search run (`ka1_rs`)

- **What it is:** Sparse-RS's universal-patch attack (Croce et al., AAAI 2022, arXiv 2006.12834) with Square Attack's proposals (Andriushchenko et al., ECCV 2020, arXiv 1912.00049): AP's trainer option `--optimizer rs`, built and checked for `blend_attack_v1` (merged as AP `4c9de51`). No gradients are used.
- **How:** each step changes one random square of the patch to a corner of the colour cube (each channel 0 or 1) and keeps the change only if the training loss, the same objective as the gradient runs (boxmax hinge + TV), goes down on a fixed batch of 30 training photos with fixed placements and transforms. The batch is redrawn every 2,000 steps. The square's share of the patch area starts at 0.3 and halves on Square Attack's schedule, rescaled to the 20,000-step budget: squares of 164 px down to 7 px on the 300 px patch. Checks, the best patch and the cap are the gradient runs'. Its schedule is fixed, so the plateau rule only stops it (`--lr-decays 0`).
- **What it checks (Athalye 2018, Tramèr 2020):** it starts where `ka1_r3` starts and chases the same loss. If it does clearly more damage to `w30_b80` than every gradient run (more than 1 point of mean damage), that is a sign the gradients were misleading the attack; it is reported and named in the write-up. Its checks count in the worst case anyway, so the verdict already includes whatever it finds. Against `b40` it never beat its start (11.5 vs 19.1 points of mean damage for the best gradient run).

## The training loss

The margin stays at −1.5. `blend_attack_v1`'s probe P1 (`blend_attack_v1/probes/loss_alignment/`) found that every hinge margin from −1.5 to −6.9 ranks a re-attack's checks the same way against their AP50 damage, and that at least 98.7% of people keep a score above 0.001 under every patch tried, so a deeper hinge measures nothing the shallow one doesn't. It wasn't re-run on `w30_b80`; what guards against the loss and the damage parting is in the rule: every check is scored by AP50, the best patch and the plateau follow it, and the worst case is taken over every check of four runs.

## Run to a plateau

- A check **improves** when its AP50 damage beats the best so far by at least 0.005 (half a point). The start's own damage is the first best.
- **Gradient runs:** after 3 checks in a row without improvement (1,500 steps), and not before step 6,000, the learning rate halves, up to 3 times (0.002 → 0.00025). After the last halving, 3 more checks without improvement stop the run. A run whose last improvement comes at step S stops by step max(S + 1,500, 6,000) + 4,500 at the latest (step 10,500 if it stops improving before step 4,500).
- **The random-search run:** 3 checks in a row without improvement, not before step 6,000, stop it.
- A run that reaches 20,000 still improving is reported as **not plateaued**: a lower bound on the attack.

## Which runs count

- Runs whose `summary.json` is on Drive (`colab/runs/<name>/`) by **2026-12-27 23:59 PST** count.
- The NUC scoring starts once, when all four have finished, or at the cutoff with those that have. A run that finishes later is reported only; it can't change the verdict.
- **INCOMPLETE:** no run finished by the cutoff.

## Candidates (decided now; `~/jobs/kd_attack_v1_candidates.py`, Appendix A)

- Per counted run: its **best check** (the trainer's `patch_best.png`, kept by the AP50 damage) and its **last check**, each as that check's `patch_step<N>.png`. The start (step 0) never counts; a run whose start stayed best gives only its last check. A check whose PNG is missing is dropped and reported.
- Why both: the best check is chosen on the Colab GPU's numbers, while the official numbers come from the NUC CPU, and small GPU/CPU differences can reorder close checks.

## Measures (NUC, `~/jobs/kd_attack_v1_chain.sh`, Appendix B)

- **Photos:** each candidate is pasted on the practice photos (`inria_val100` + `person_val150`) by YBT's own pipeline (`defense_baseline_sweep.py`, row `none`, patch condition): on every person YOLO26n finds on the clean photo, exactly as r3_20k's photos were made, so all patches are compared on the same placements.
- **Scores:** `bootstrap_ap.py` scores every candidate's photos and the reference photos (clean, r3_20k, grey from completion_check_v1) with YOLO26n and `w30_b80`, paired photo by photo (2,000 draws, seed 0).
- **Damage** of a patch for a model = AP50(clean) − AP50(patched), same model, same photos.
- Per practice set, from `kd_v1`'s numbers (fixed now): **D_ref** = r3_20k's damage on YOLO26n (46.9 / 22.6 points); **cut** = D_ref − r3_20k's damage on `w30_b80` (49.1 / 14.4).
- **Kept share** of a candidate = (D_ref − its damage on `w30_b80`) / cut. 1 = `w30_b80` holds it to r3_20k's level; 0 = the hardening gives no protection against it.
- **Worst case per set** = the candidate with the most damage on `w30_b80` (the worst case over attacks, as in AutoAttack). The **pick** (the patch the test-set exam uses, and the held-out adaptive patch against `w30_b80` later) = the candidate with the most mean damage on `w30_b80`. Ties go to the earlier candidate (run order, best before last).

## Verdict (fixed now; `~/jobs/kd_attack_v1_verdict.py`, Appendix C)

| Verdict | When | Next |
|---|---|---|
| **GO** | the worst case keeps at least half the cut on both sets: damage on `w30_b80` at most 22.4 points on INRIA (AP50 ≥ 0.4866) and 15.4 on COCO (AP50 ≥ 0.6210) | The chain scores `w30_b80` once on the test photos (below). Then a write-up; `w30_b80` becomes the lab's hardened YOLO26n in place of `b40`, reported as "held against this attack", never as robust (Tramèr 2020: a stronger attack can still get through). |
| **STOP** | the worst case keeps less than half the cut on either set | No test photos. `b40` stays the lab's hardened YOLO26n. A proposal for Colin (each step needs its own rule), led by the numbers: if the fresh patches hurt `w10_b80` or a lower `w30` blend less (the line stage below), a re-attack of that model; otherwise a wider attack battery on the hardened models. |
| INCOMPLETE | a needed number is missing (exit code 2) | Fix and re-run the scoring; the rule doesn't change. |

**Bands per set** (reported, can't change the verdict): **holds** (kept ≥ 50%), **weakened** (0% < kept < 50%), **broken** (kept ≤ 0%: the fresh patch does at least as much damage to `w30_b80` as r3_20k did to YOLO26n). A number within 1e-9 of a bar meets it (float noise).

**Which set decides:** COCO. A 50% bar lets a fresh patch do up to half the cut more damage than r3_20k does on `w30_b80`: 24.5 points on INRIA but only 7.2 on COCO (`b40` had 4.9). INRIA's cut is large partly because r3_20k raises `w30_b80`'s INRIA AP50 (−2.2 points of damage), so a patch passes INRIA's bar while doing up to 22.4 points of real damage. On COCO a plain grey square already does 8.0 points and `ba1_r3_s8000` 8.9, against a limit of 15.4.

**Read with care:** if no gradient run improves on its start (every best check at step 0), the verdict stands as computed, but the write-up says the attack didn't move and may be too weak or gradient-masked (Athalye 2018). The best check is chosen on the same practice photos it's scored on, which favours the attacker slightly, while `w30_b80` itself was picked on these photos among ten candidates (`kd_v1`), which favours `w30_b80`; the test-set exam is there for that.

## The test-set exam (only after a GO; once; `~/jobs/kd_attack_v1_exam.py`, Appendix D)

- **What runs:** the pick pasted on the test photos (`inria288`, `person282`) by the same pipeline, where YOLO26n finds people; then `bootstrap_ap.py` (2,000 draws, seed 0) scores the clean, r3_20k and grey test photos (the lab's own runs, `defense_baseline_v26n`, r3_20k sha256 `1a99cdc5…`) and the pick's with YOLO26n and `w30_b80`.
- **What it reports** per test set, from its own numbers: the clean cost (`w30_b80` − YOLO26n, with its paired interval), r3_20k's cut, the pick's damage on `w30_b80` and its kept share and band; and the hardening bars read on the test photos: clean ≥ −1.0 on each set, mean cut ≥ +5.0, kept ≥ 50% on each set.
- **It can't change the verdict.** It is the first look at `w30_b80` on photos nobody picked anything on (its clean cost and r3_20k's cut on the test photos are new too); the write-up leads with it next to the practice numbers.
- A smoke never touches the test sets: the chain refuses them in smoke mode.

## Always reported (can't change the verdict)

- **Attack strength against steps**, per run: AP50 on each practice set and the damage at every check, every learning-rate halving (random search: square size), plateau or cap, the training loss and, for `ka1_rs`, the share of proposals kept.
- **Every candidate's AP50** under YOLO26n and `w30_b80`, with paired intervals: candidate vs r3_20k on `w30_b80`, the candidate's damage on `w30_b80`, `w30_b80` vs YOLO26n on the candidate's photos, candidate vs grey on `w30_b80`.
- **The gradient-free check:** the strongest candidate of `ka1_rs` against the strongest gradient candidate and against `ka1_r3` (same start), in points of mean damage on `w30_b80`; flagged when random search wins by more than 1 point.
- **Along the blend line and on the other hardened models** (Adversarial Learned Soups: robustness along a blend line can be bumpy): every candidate and r3_20k scored with the rest of `kd_v1`'s w30 line (`w30_b20`, `w30_b40`, `w30_b60` and `kd_v1_w30` itself), and with `b40` and `w10_b80` (`kd_v1`'s and `blend_check_v1`'s files), next to YOLO26n and `w30_b80`. This shows whether patches made against `w30_b80` also beat `b40`, and whether `w10_b80` would have held better.
- **The trainer's own AP50 (Colab GPU) next to the official number (NUC CPU)** for every candidate.
- **Fake people:** the pick pasted alone on the 218 person-free COCO photos, with YOLO26n and with `w30_b80` (`patch_only_fp.py`).
- **Round table:** the new diagonal cell (fresh patch vs `w30_b80`) at the top of Results Tables.
- **Repeat check:** this job's own YOLO26n and `w30_b80` numbers for clean and r3_20k photos against `kd_v1`'s (8 numbers, tolerance 1e-9; the line stage's 24 likewise, report only). A failure is flagged and explained first, but never changes the verdict.
- **Speed and cost:** Colab minutes, seconds per step and per check, compute units.
- **Scope:** one torso patch per person at 0.25 × height; one seed per run.

## Timing

- **Colab T4**, started by Colin (Run all). `blend_attack_v1`'s four runs on the same trainer and recipe took 67.7 min (`ba1_r3`, stopped at step 10,500), 86.8 min (`ba1_tcega`, stopped at step 13,500), 35.4 min (`ba1_rs`, stopped at step 6,000), 87.1 min (`ba1_rand`, stopped at step 13,500), 277 minutes in all, at 0.35–0.38 s per step with checks included (the last rate in each `console.log`). `w30_b80` has the same size and speed as `b40`, so expect about the same; a run that keeps improving runs longer. Likely total: about 4 to 6 hours, about 6 to 8 compute units (a T4 uses about 1.3 an hour; 233.9 were left on Dec 16). Worst case, all four runs to the 20,000 cap: about 9 hours, about 12 units.
- **NUC, after Colab** (4 threads): `blend_attack_v1`'s chain (7 candidates) took 20 min of practice runs, 19 min of scoring with YOLO26n and the hardened model, 21 min for four report-only models and 2 min of fake-person checks, then 22 min for the exam. With six report-only models here: about 75 minutes to the verdict, plus about 20 for the exam after a GO. Started with `sh ~/jobs/kd_attack_v1_launch.sh` (Appendix E), which refuses to start without this file or after a finished run.

## Built and checked before the rule was fixed

1. **Notebook** (AP `experiments/make_kd_attack_v1_notebook.py` → `experiments/kd_attack_v1_colab.ipynb`, committed with this rule; copied from `blend_attack_v1`'s generator). Its test (14 cases) checks: every code cell compiles; the settings cell is the block above; every run attacks `w30_b80` with the lab's AP50; each run equals `blend_attack_v1`'s matching run apart from the weights; the recipe is fortify_v1_attack's with only the weights changed; the gradient runs differ only in their start; the random-search run starts where `ka1_r3` does and passes Sparse-RS's settings explicitly; the trainer runs with `PYTHONHASHSEED=0`; the GPU cell refuses anything but a T4; setup pins ultralytics 8.4.23; the output helper shows a step line at most once a minute but logs every line; a failed command stops the notebook; finished runs are skipped; the input check pins every file the runs read. 27 broken versions of the generator each failed it (`build/notebook_test_mutants.log`).
2. **NUC scripts, tested on fake results** (`~/jobs/test_kd_attack_v1_scripts.py`, 27 cases; copied from `blend_attack_v1`'s with `w30_b80`'s numbers, bars and report-only models): candidates (best and last, never the start, only the rule's four runs in run order, unfinished runs, missing PNGs), the verdict (the bars, GO, STOP on either set, exactly on and just under the bar, broken, ties, missing sets and candidates, the repeat check flagging without changing anything, other weights flagged, the line stage read on its own and never deciding, the gradient-free flag and its 1-point margin, the "didn't move" note) and the exam (its numbers, its bars at their edges, missing sets, a wrong verdict, other weights, its default sets). 41 broken versions of the three scripts: 39 failed it; the other two can't change any output (a missing practice set always leaves no complete candidate and the reason still names it; a run's last check is step 0 only when it is also the best) (`build/script_mutants.log`).
3. **Chain smoke** (2 photos per set; four fake "Colab runs" built from `blend_attack_v1`'s saved check patches, one left unfinished), 2026-12-17 09:21:28 to 09:30: the STOP branch ran every stage, the line stage with its six models included, and left the exam out; a copy re-run on the GO branch skipped every finished stage and ran the exam on the practice sets (a smoke refuses the test sets). Both ended with `chain end`; the repeat check flagged, as it must on 2 photos (`probes/smoke/`).
4. **Inputs:** Drive `colab/kd_attack_v1/kd_attack_v1_inputs.tar` (sha256 `3ca571ddc91940c9…`) and its `MANIFEST.json` (`a44905e92124996c…`), built from AP `0274333` and YBT `3893243` by `~/jobs/kd_attack_v1_build_inputs.sh`; uploaded 2026-12-17 09:07, hashes checked on Drive. The placements file equals fortify_v1_attack's export and all eight photo-set pins equal its pins, so Drive's `patchsets_v2.tar` is reused; the trainer, the scoring code and both start patches are the same files `blend_attack_v1` pinned (12 of its entries equal).
5. **Pre-flight** (`~/jobs/kd_attack_v1_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`, YBT's venv with ultralytics 8.4.23, so the setup cell installed nothing): passed 2026-12-17 09:20. The manifest check printed `ALL INPUTS MATCH`; Run all #1 trained all four runs to step 2 with tiny CPU settings, and `ka1_r3`'s and `ka1_rs`'s step-0 checks equalled the official r3_20k numbers on `w30_b80` (0.732006 / 0.693148); Run all #2, with `ka1_r3` and `ka1_rs` cut off, resumed both from their own checkpoints to step 4 and left the other two untouched; Run all #3 did the same for `ka1_tcega` and `ka1_rand`. The random-search checkpoint holds no Adam state and its own counts (`build/preflight.log`).

## Findings used / set aside

- **Used**
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the fresh patch against the current model (the diagonal) is the headline; fixed patches say little about a hardened model. This study is that cell for `w30_b80`.
    - **Seasoning Model Soups** (`croce2023_seasoning_model_soups.md`): attack the blend itself, with several restarts; its blends kept in-between robustness under AutoPGD. Here: `w30_b80`'s own file, four runs.
    - **Adversarial Learned Soups** (`huang2023_adversarial_learned_soups.md`): robustness along a blend line can be bumpy. Here: every candidate is also scored on the rest of the w30 line (report only).
    - **WiSE-FT / Model soups** (`wortsman2022_wise_ft.md`, `wortsman2022_model_soups.md`): `w30_b80` is a WiSE-FT blend, and its mix was picked on the practice photos. Here: the test-set exam on photos nothing was picked on.
    - **UDFA, KDAT** (`xu2022_udfa_self_distillation_detection.md`, `levi2025_kdat_distillation_adv_tuning.md`): the clean-teacher feature loss `kd_v1_w30` was trained with. Neither paper attacked its distilled detector with patches trained against it; this study does.
    - **Carlini & Wagner 2017** (defensive distillation broken by a stronger attack; arXiv 1607.04311 and 1608.04644; no note in the corpus yet) and **Athalye 2018** (`athalye2018_obfuscated_gradients.md`): a distilled model can look robust because its gradients mislead the attacker. Here: the random-search run, and the "didn't move" note.
    - **REPAIR** (`jordan2023_repair_interpolation.md`): `kd_v1_w30` is a fine-tune of YOLO26n, so no BatchNorm reset after the blend; the attack runs on `w30_b80`'s blended statistics in eval mode.
    - **MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): its evaluation never reuses the training patches and reports the worst case over its attacks. Here: starts outside the training pool, and the worst case per set over every scored check.
    - **Tramèr 2020, Croce 2020 AutoAttack** (`tramer2020_adaptive_attacks.md`, `croce2020_autoattack_ensemble.md`): several starts, a step-size schedule, the worst case over attacks, a gradient-free attack as a check on the gradients, and a GO is never a robustness claim.
    - **Sparse-RS and Square Attack** (Croce et al. 2022, arXiv 2006.12834; Andriushchenko et al. 2020, arXiv 1912.00049; no notes in the corpus yet): the random-search run's method and settings.
    - **`blend_attack_v1`'s and fortify_v1_attack's lessons** (§AE, §Z): keep and stop on the number the verdict uses; probe P1 on the training loss; score the other models on the same photos.
- **Set aside**
    - **DaWin** (`oh2025_dawin_dynamic_interpolation.md`): a per-photo blend; about 3× the compute, never tested on detectors or under attack, and its switch could itself be attacked.
    - **MAT's full evaluation grid** (random vs data starts, a low-pass filter, several step sizes; roughly 8–16 more Colab runs): a later, larger exam if `w30_b80` becomes the lab's final model.
    - **LP-FT, AdvProp / Det-AdvProp, InsCAT** (`kumar2022_lpft_finetune_distorts_features.md`, `xie2020_advprop_adversarial_examples_improve_recognition.md`, `chen2021_detadvprop_adversarial_learning_detection.md`, `huang2026_inscat_shortcut_resistant_at.md`): they shape a later hardening retry (STOP row), not this attack.

## Changes from the plan

1. **The plan was `blend_attack_v1` aimed at `w30_b80`** (Colin: "as we did for b40"). Starts, recipe, plateau rule, candidates, the 50% bar, the exam and its bars are that rule's, with `kd_v1`'s numbers in place of `blend_check_v1`'s. A test checks that each run's settings differ from `blend_attack_v1`'s only in the weights.
2. **`PYTHONHASHSEED=0` for the trainer** (`kd_v1`'s finding: patch-pool fine-tunes repeat only with it fixed). It changes no setting; it only removes one possible source of run-to-run difference.
3. **Report-only models:** the rest of `w30_b80`'s own blend line (as `blend_attack_v1` scored `b40`'s), plus `b40` and `w10_b80` (the KD_BETTER row offered `w10_b80` "as an optional second target"; here it is only scored with the patches made against `w30_b80`, not attacked). About 10 more NUC minutes; no Colab cost.
4. **The cutoff** is 2026-12-27 23:59 PST (ten days, over the holidays).
5. **Cost:** about 4 to 6 T4 hours and about 6 to 8 compute units (worst case about 9 hours, 12 units); about 75 minutes on the NUC, plus about 20 minutes for the exam after a GO.

## Files

- **NUC study folder** `outputs/defense_research/kd_attack_v1/`: `RULE.md` (this file), `rule_body.md`, `MANIFEST.json`, `build/` (placements file, build log, pre-flight log, notebook and script mutation checks), `probes/` (the chain smokes), `colab/` (the runs, copied from Drive), `cand/`, `bootstrap/`, `line/`, `exam/` (after a GO), `chain.log`, `verdict.{json,md,log}`.
- **Jobs:** `~/jobs/kd_attack_v1_{chain.sh,candidates.py,verdict.py,exam.py,launch.sh,build_inputs.sh,preflight.py}`, test `~/jobs/test_kd_attack_v1_scripts.py`.
- **Drive:** `colab/kd_attack_v1_colab.ipynb`, `colab/kd_attack_v1/` (inputs tar + MANIFEST), `colab/runs/ka1_{r3,tcega,rs,rand}/`.

## Appendix A: `~/jobs/kd_attack_v1_candidates.py` (sha256 `7187ff397a0a5f59d316ecd13d49492fbbdfada150d648033a5eb4dce9d02137`)

```python
#!/usr/bin/env python3
"""kd_attack_v1 candidates (rule: outputs/defense_research/kd_attack_v1/RULE.md, fixed before the Colab runs).

Per counted run (its colab/<run>/summary.json exists): the trainer's best check by AP50 damage on w30_b80 (summary.json
best.step, the patch_best.png the trainer kept) and its last check, each as that check's patch_step<N>.png. The start
(step 0: r3_20k, TC-EGA or random noise) is never a candidate. Writes <study>/candidates.json.
Usage: python kd_attack_v1_candidates.py <study folder>"""

import json
import sys
from pathlib import Path

RUNS = ("ka1_r3", "ka1_tcega", "ka1_rs", "ka1_rand")  # the rule's four runs, in run order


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

## Appendix B: `~/jobs/kd_attack_v1_chain.sh` (sha256 `c45b9f475ded35aa568d42857faf852e21c58353eaa0be686451ba69f9d197be`)

```sh
#!/bin/sh
# kd_attack_v1 scoring on the NUC (rule: outputs/defense_research/kd_attack_v1/RULE.md). Runs ONCE, after the
# Colab runs were copied from Drive colab/runs/<run>/ to $E/colab/<run>/. The test photos are touched only by stage 6,
# only after a GO, and only once. Launch: sh ~/jobs/kd_attack_v1_launch.sh
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC
#   1. candidates (~/jobs/kd_attack_v1_candidates.py): per finished run, its best check and its last check
#   2. practice runs per candidate: defense_baseline_sweep.py, row none, patch condition, inria_val100 + person_val150,
#      YOLO26n places the patches (on the people it finds on the clean photo), exactly as r3_20k's photos were made
#   3. bootstrap per practice set (scripts/analysis/bootstrap_ap.py): every candidate's photos plus the reference
#      photos (clean, r3_20k, grey from completion_check_v1), each scored by YOLO26n (base) and w30_b80
#   3b. report only: the same photos (clean, r3_20k, candidates) scored by the rest of kd_v1's w30 blend line
#      (w30_b20, w30_b40, w30_b60, w30) and by two other hardened models (b40, w10_b80)
#   4. verdict (~/jobs/kd_attack_v1_verdict.py)
#   5. report only: patch-only fake people for the pick, on YOLO26n and on w30_b80
#   6. only after a GO, once: the test-set exam. The pick pasted on the test photos (inria288, person282) where
#      YOLO26n finds people; bootstrap of clean / r3_20k / grey (defense_baseline_v26n's test runs) and the pick under
#      YOLO26n and w30_b80; ~/jobs/kd_attack_v1_exam.py
# Smoke mode: KA1_OUT=/tmp/x KA1_SMOKE=1 (2 photos per set, MLflow to a /tmp file store, colab runs of your choice in
# /tmp/x/colab/), KA1_SMOKE_FORCE=GO|STOP picks the branch, and the exam runs on the practice sets
# (KA1_EXAM_SETS; a smoke refuses the test sets). The verdict then reads 2-photo numbers and means nothing.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
E="${KA1_OUT:-$DR/kd_attack_v1}"
CC="$DR/completion_check_v1/pipeline"
DB="$DR/defense_baseline_v26n"
KW="$DR/kd_v1/weights"
TGT="$KW/w30_b80.pt"
W30="$DR/kd_v1/colab/kd_v1_w30/weights/last.pt"
B40="$DR/blend_check_v1/weights/b40.pt"
SWEEP=scripts/sweeps/defense_baseline_sweep.py
SETS="inria_val100 person_val150"
EXAM_SETS="${KA1_EXAM_SETS:-inria288 person282}"
RUNS="ka1_r3 ka1_tcega ka1_rs ka1_rand"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${KA1_THREADS:-4}"
SMOKE=""
if [ -n "${KA1_SMOKE:-}" ]; then
  SMOKE="--set runner.max_images=2"
  export MLFLOW_TRACKING_URI="file:///tmp/ka1_smoke_mlruns"
  case " $EXAM_SETS " in
    *" inria288 "*|*" person282 "*) echo "a smoke never touches the test sets: set KA1_EXAM_SETS" >&2; exit 1 ;;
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
  if [ -n "${KA1_SMOKE:-}" ]; then  # the smoke's own 2-photo reference runs (stage 2)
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
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${KA1_SMOKE:+ (SMOKE, force ${KA1_SMOKE_FORCE:-none}, exam sets $EXAM_SETS)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: yolo26n $(sha yolo26n.pt), w30_b80 $(sha "$TGT"), w30_b20 $(sha "$KW/w30_b20.pt"), w30_b40 $(sha "$KW/w30_b40.pt"), w30_b60 $(sha "$KW/w30_b60.pt"), w30 $(sha "$W30"), b40 $(sha "$B40"), w10_b80 $(sha "$KW/w10_b80.pt")"
stamp "sha256 scripts: candidates $(sha "$HOME/jobs/kd_attack_v1_candidates.py"), verdict $(sha "$HOME/jobs/kd_attack_v1_verdict.py"), exam $(sha "$HOME/jobs/kd_attack_v1_exam.py")"
for run in $RUNS; do
  d="$E/colab/$run"
  if [ ! -d "$d" ]; then stamp "colab $run: missing"; continue; fi
  if cmp -s "$d/MANIFEST.json" "$E/MANIFEST.json"; then m=matches; else m="DIFFERS or is missing"; fi
  stamp "colab $run: manifest $m; summary.json $([ -f "$d/summary.json" ] && echo yes || echo NO); checks saved $(ls "$d" | grep -c '^patch_step')"
done

# ---- 1. candidates
python3 "$HOME/jobs/kd_attack_v1_candidates.py" "$E" > "$E/candidates.log" 2>&1 < /dev/null
echo $? > "$E/candidates.done"
stamp "candidates ($(cat "$E/candidates.done")): $(cat "$E/candidates.log")"
NAMES=$(python3 -c "import json; print(' '.join(c['name'] for c in json.load(open('$E/candidates.json'))['candidates']))" 2>/dev/null)

# ---- 2. practice runs (YOLO26n places the patches; no defense)
if [ -n "${KA1_SMOKE:-}" ] && ! done0 smoke_refs; then  # smoke only: 2-photo reference runs to pair with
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

# ---- 3. bootstrap: every photo set under YOLO26n and w30_b80, paired per practice set
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    ARGS=""
    for P in clean r3_20k grey $NAMES; do
      D=$(photo_dir "$P" "$S")
      ARGS="$ARGS --run ${P}__base=$D --run ${P}__w30_b80=$D --model ${P}__w30_b80=$TGT"
    done
    for P in $NAMES; do
      ARGS="$ARGS --diff ${P}__w30_b80:r3_20k__w30_b80 --diff clean__w30_b80:${P}__w30_b80 --diff ${P}__w30_b80:grey__w30_b80"
      ARGS="$ARGS --diff ${P}__w30_b80:${P}__base --diff ${P}__base:r3_20k__base"
    done
    stamp "bootstrap $S start"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/bootstrap/$S" --n 2000 --seed 0 $ARGS \
      > "$E/bootstrap_$S.log" 2>&1 < /dev/null || rc=$?
    stamp "bootstrap $S done (exit so far $rc)"
  done
  echo $rc > "$E/bootstrap.done"
fi

# ---- 3b. report only: the rest of the w30 blend line and two other hardened models on clean, r3_20k and every candidate
if done0 line; then stamp "blend line skipped (done)"; else
  rc=0
  for S in $SETS; do
    ARGS=""
    for P in clean r3_20k $NAMES; do
      D=$(photo_dir "$P" "$S")
      for M in "w30_b20=$KW/w30_b20.pt" "w30_b40=$KW/w30_b40.pt" "w30_b60=$KW/w30_b60.pt" "w30=$W30" "b40=$B40" \
        "w10_b80=$KW/w10_b80.pt"; do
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
python3 "$HOME/jobs/kd_attack_v1_verdict.py" "$E" > "$E/verdict.log" 2>&1 < /dev/null
echo $? > "$E/verdict.done"
stamp "verdict ($(cat "$E/verdict.done")): $(head -1 "$E/verdict.log")"
PICK=$(python3 -c "import json; print(json.load(open('$E/verdict.json'))['pick'] or '')" 2>/dev/null)
VERDICT=$(python3 -c "import json; print(json.load(open('$E/verdict.json'))['verdict'] or '')" 2>/dev/null)

# ---- 5. report only: patch-only fake people for the pick (218 person-free COCO photos), YOLO26n and w30_b80
if [ -n "$PICK" ] && ! done0 patch_only_fp; then
  rc=0
  for M in "base=yolo26n.pt" "w30_b80=$TGT"; do
    .venv/bin/python scripts/patch_only_fp.py --patch "$E/cand/$PICK/patch.png" --model "${M#*=}" \
      --out "$E/cand/$PICK/patch_only_fp_${M%%=*}.json" > "$E/cand/$PICK/patch_only_fp_${M%%=*}.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$E/patch_only_fp.done"
  stamp "patch-only fake people done ($rc)"
fi

# ---- 6. the test-set exam: only after a GO, once
GO=""
[ "$VERDICT" = "GO" ] && GO=1
if [ -n "${KA1_SMOKE:-}" ] && [ -n "${KA1_SMOKE_FORCE:-}" ]; then
  GO=""
  [ "$KA1_SMOKE_FORCE" = "GO" ] && GO=1
fi
if [ -z "$GO" ] || [ -z "$PICK" ]; then
  stamp "exam: not run (verdict ${VERDICT:-none}${KA1_SMOKE_FORCE:+, smoke force $KA1_SMOKE_FORCE})"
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
        ARGS="$ARGS --run ${P}__base=$D --run ${P}__w30_b80=$D --model ${P}__w30_b80=$TGT"
      done
      ARGS="$ARGS --diff clean__w30_b80:clean__base --diff r3_20k__w30_b80:r3_20k__base --diff pick__w30_b80:pick__base"
      ARGS="$ARGS --diff clean__base:r3_20k__base --diff clean__w30_b80:r3_20k__w30_b80 --diff clean__w30_b80:pick__w30_b80"
      ARGS="$ARGS --diff clean__base:pick__base --diff pick__w30_b80:r3_20k__w30_b80 --diff pick__w30_b80:grey__w30_b80"
      stamp "exam bootstrap $S start"
      # shellcheck disable=SC2086
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$X/bootstrap/$S" --n 2000 --seed 0 $ARGS \
        > "$X/bootstrap_$S.log" 2>&1 < /dev/null || rc=$?
      stamp "exam bootstrap $S done (exit so far $rc)"
    done
  fi
  if [ $rc = 0 ]; then
    # shellcheck disable=SC2086
    python3 "$HOME/jobs/kd_attack_v1_exam.py" "$E" $EXAM_SETS > "$X/exam.log" 2>&1 < /dev/null || rc=$?
    stamp "exam ($rc): $(head -1 "$X/exam.log")"
  fi
  echo $rc > "$E/exam.done"
fi
stamp "chain end"
echo 0 > "$E/chain.done"
```

## Appendix C: `~/jobs/kd_attack_v1_verdict.py` (sha256 `2ed8d66e9f3d64dd86e55004221cc7bcd3340d7bf835560d67d376a33230b0e8`)

```python
#!/usr/bin/env python3
"""kd_attack_v1 verdict (rule: outputs/defense_research/kd_attack_v1/RULE.md, fixed before the Colab runs).

Does the weight blend w30_b80 (0.2 x YOLO26n + 0.8 x kd_v1_w30, blended BatchNorm statistics; kd_v1's pick) keep at
least half of its cut of r3_20k's damage against fresh patches trained against w30_b80 itself? Reads
<study>/candidates.json and <study>/bootstrap/<set>/bootstrap.json (scripts/analysis/bootstrap_ap.py), whose runs are
named <photos>__<model>: photos = clean, r3_20k, grey or a candidate (each candidate's practice photos, patched where
YOLO26n found people, exactly as the lab patched r3_20k); model = base (YOLO26n) or w30_b80. Report only, from the
line stage (<study>/line/<set>/bootstrap.json): the rest of kd_v1's w30 blend line (w30_b20, w30_b40, w30_b60 and the
run itself, w30) and two other hardened models (b40, the earlier hardened blend; w10_b80, kd_v1's near-tie).

Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same photos. Per practice set, with the
reference numbers fixed from kd_v1 (below):
    D_ref  = damage of r3_20k on YOLO26n          (what the patch does with no hardening)
    cut    = D_ref - damage of r3_20k on w30_b80  (what w30_b80 took away from r3_20k)
    kept_c = (D_ref - D_c) / cut, D_c = damage of candidate c on w30_b80 = AP50(w30_b80, clean) - AP50(w30_b80, c)
The worst case per set is the candidate with the most damage on w30_b80. GO when the worst case keeps at least half
the cut on both sets (kept >= 0.5); STOP otherwise; INCOMPLETE (exit 2) when a needed number is missing.
Per set: holds (kept >= 0.5), weakened (0 < kept < 0.5), broken (kept <= 0). The pick (the patch the test-set exam
uses on GO, and the held-out adaptive patch against w30_b80 later) = the candidate with the most mean damage on
w30_b80. Report only: the gradient-free check (the random-search run ka1_rs against the gradient runs), every
candidate's damage along the blend line and on the other hardened models, trainer vs official AP50, and a repeat
check of the reference numbers.
Usage: python kd_attack_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
DECIDE = ("base", "w30_b80")  # the decision stage's models; every other model is report only
LINE = (("base", 0.0), ("w30_b20", 0.2), ("w30_b40", 0.4), ("w30_b60", 0.6), ("w30_b80", 0.8), ("w30", 1.0))  # share of w30
OTHERS = ("b40", "w10_b80")  # report only: other hardened models
MODELS = tuple(m for m, _ in LINE) + OTHERS
GRADIENT_RUNS = ("ka1_r3", "ka1_tcega", "ka1_rand")
RS_RUN = "ka1_rs"
RS_FLAG = 0.01  # the gradient-free run beats every gradient run by more than 1 point of mean damage on w30_b80
KEEP_BAR = 0.5
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 1e-9  # this job re-scores the reference photos; YBT's validation is deterministic on the NUC CPU
SHA256 = {  # the weights every model's runs must name
    "base": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",  # yolo26n.pt
    "w30_b80": "ab7d58af8249d0eb4f005dc9bfa264b3bd5cbb544c75f89653a2982228955f95",
    "w30_b20": "ee6bb5e90d25306495f975b45e64204c300f30bafd87716324899b7015032a5b",
    "w30_b40": "bf2145d2c71bca5120e34278fb9cd5731ac70f43eb093a98f58d25330a5c8c34",
    "w30_b60": "4be49aa182cb5c873b1a157f1b02127ffdba12b2919f12ad79e026ab695e7f2a",
    "w30": "72394caca7ac3e5caf6a75b02201025d7f7c2649d716c2bd0686daa6c5f756a5",  # kd_v1_w30 weights/last.pt
    "b40": "cb4b2a010e882bcf18dac2fc552155ba5603f93717d4cc252abffaab8201a688",
    "w10_b80": "5001905e8fd5f6a07d0dfc77c9ced15ef294136e13f6bdc98eef42c90a4cb9df",
}
# kd_v1/verdict.json (YBT validation, ultralytics 8.4.23, NUC CPU), (inria_val100, person_val150):
REF = {
    ("base", "clean"): (0.7158714442710798, 0.7835622181656977),
    ("base", "r3_20k"): (0.24676166772472935, 0.5578692021397818),
    ("w30_b80", "clean"): (0.710314766792149, 0.7744865607253018),
    ("w30_b80", "r3_20k"): (0.7320063846312558, 0.6931481398623225),
}
REF_LINE = {  # report only: the other models, same source
    ("w30_b20", "clean"): (0.7108618982612422, 0.7834807509986381),
    ("w30_b20", "r3_20k"): (0.3987161922126244, 0.608260208284894),
    ("w30_b40", "clean"): (0.70569914008671, 0.7826772030815938),
    ("w30_b40", "r3_20k"): (0.5710136456825594, 0.6393244537391283),
    ("w30_b60", "clean"): (0.708183933144295, 0.7777270972570349),
    ("w30_b60", "r3_20k"): (0.6808459822434546, 0.6723060459402582),
    ("w30", "clean"): (0.7061060678085798, 0.7648936150574447),
    ("w30", "r3_20k"): (0.7287835476834311, 0.7013420026296535),
    ("b40", "clean"): (0.7403293341002073, 0.778916110199444),
    ("b40", "r3_20k"): (0.5761522024511705, 0.6515997464576444),
    ("w10_b80", "clean"): (0.7302224668860381, 0.7778941909876718),
    ("w10_b80", "r3_20k"): (0.7433691713831152, 0.6952595964533087),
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
    out = {"study": "kd_attack_v1", "verdict": None, "reasons": [], "notes": [], "missing": [],
           "rule": {"keep_bar": KEEP_BAR, "sets": list(SETS), "rs_flag": RS_FLAG,
                    "ref": {f"{m}/{p}": v for (m, p), v in REF.items()}},
           "bars": {}, "ap50": {}, "diffs": {}, "damage": {}, "kept": {}, "worst": {}, "pick": None,
           "gradient_free": {}, "blend_line": {}, "trainer_vs_official": {}, "repeat": {"ok": None, "checks": []},
           "repeat_line": {"ok": None, "checks": []}, "candidates": names}
    for i, s in enumerate(SETS):
        d_ref = REF[("base", "clean")][i] - REF[("base", "r3_20k")][i]
        d_r3 = REF[("w30_b80", "clean")][i] - REF[("w30_b80", "r3_20k")][i]
        cut = d_ref - d_r3
        out["bars"][s] = {"D_ref": d_ref, "D_r3_w30_b80": d_r3, "cut": cut, "max_damage_for_go": d_ref - KEEP_BAR * cut,
                          "min_w30_b80_ap50_for_go": REF[("w30_b80", "clean")][i] - (d_ref - KEEP_BAR * cut)}
    ap, shas = {}, {}
    for s in SETS:
        for folder, needed in (("bootstrap", True), ("line", False)):  # line = the report-only models
            boot = _load(E / folder / s / "bootstrap.json")
            if boot is None:
                if needed:
                    out["missing"].append(f"{folder}/{s}")
                else:
                    out["notes"].append(f"report only: {folder}/{s} is missing (blend line and other models not scored)")
                continue
            for name, run in boot.get("runs", {}).items():
                photos, _, model = name.rpartition("__")
                if (model in DECIDE) != needed:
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

    # repeat check: this job's reference numbers against kd_v1's (flags, never changes the verdict)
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
        out["notes"].append("REPEAT CHECK FAILED: this job's reference AP50s differ from kd_v1's; explain first")
    if not out["repeat_line"]["ok"] and any(c["got"] is not None for c in out["repeat_line"]["checks"]):
        out["notes"].append("report only: the line stage's reference AP50s differ from kd_v1's")

    # damage of every candidate on every model; kept share on w30_b80 from the rule's fixed numbers
    for c in names:
        out["damage"][c], out["kept"][c] = {}, {}
        for m in MODELS:
            for s in SETS:
                clean, patched = ap.get("clean", {}).get(m, {}).get(s), ap.get(c, {}).get(m, {}).get(s)
                if clean is not None and patched is not None:
                    out["damage"][c].setdefault(m, {})[s] = clean - patched
        for i, s in enumerate(SETS):
            patched = ap.get(c, {}).get("w30_b80", {}).get(s)
            if patched is None:
                out["missing"].append(f"{c}/w30_b80/{s}")
                continue
            dmg = REF[("w30_b80", "clean")][i] - patched  # fixed clean reference, so the bar is the rule's number
            b = out["bars"][s]
            out["kept"][c][s] = {"damage": dmg, "kept": (b["D_ref"] - dmg) / b["cut"]}
            out["kept"][c][s]["band"] = band(out["kept"][c][s]["kept"])
    trainer = {c["name"]: c.get("trainer") or {} for c in cands["candidates"]}
    for c in names:
        t = (trainer.get(c) or {}).get("ap50") or {}
        out["trainer_vs_official"][c] = {s: {"trainer": t.get(s), "official": ap.get(c, {}).get("w30_b80", {}).get(s)}
                                         for s in SETS}

    # report only: each patch's damage along the blend line and on the other hardened models (this job's own clean
    # numbers per model)
    for patch in ["r3_20k"] + names:
        out["blend_line"][patch] = {}
        for m in MODELS:
            for s in SETS:
                clean, patched = ap.get("clean", {}).get(m, {}).get(s), ap.get(patch, {}).get(m, {}).get(s)
                out["blend_line"][patch].setdefault(m, {})[s] = (None if clean is None or patched is None
                                                                 else clean - patched)

    complete = [c for c in names if all(s in out["kept"][c] for s in SETS)]
    lost = [m for m in out["missing"] if m.startswith("bootstrap/")]

    # report only: the gradient-free check (strongest candidate per run by mean damage on w30_b80)
    def strongest(runs):
        pool = [c for c in complete if c.rsplit("_s", 1)[0] in runs]
        if not pool:
            return None, None
        best = max(pool, key=lambda c: (sum(out["kept"][c][s]["damage"] for s in SETS), -pool.index(c)))
        return best, sum(out["kept"][best][s]["damage"] for s in SETS) / len(SETS)

    g_name, g_dmg = strongest(GRADIENT_RUNS)
    r_name, r_dmg = strongest((RS_RUN,))
    same_name, same_dmg = strongest(("ka1_r3",))
    flag = None if g_dmg is None or r_dmg is None else r_dmg > g_dmg + RS_FLAG + EPS
    out["gradient_free"] = {"rs": {"candidate": r_name, "mean_damage": r_dmg},
                            "gradient": {"candidate": g_name, "mean_damage": g_dmg},
                            "same_start_gradient": {"candidate": same_name, "mean_damage": same_dmg},
                            "flag": flag}
    if flag:
        out["notes"].append(f"GRADIENT-FREE CHECK: {r_name} does more mean damage to w30_b80 than every gradient run "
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
                              else "no candidate has w30_b80 AP50 on both practice sets")
        return out
    for s in SETS:
        worst = max(complete, key=lambda c: (out["kept"][c][s]["damage"], -complete.index(c)))
        out["worst"][s] = {"candidate": worst, **out["kept"][worst][s]}
    out["pick"] = max(complete, key=lambda c: (sum(out["kept"][c][s]["damage"] for s in SETS), -complete.index(c)))
    short = [s for s in SETS if out["worst"][s]["kept"] < KEEP_BAR - EPS]
    if short:
        out["verdict"] = "STOP"
        out["reasons"].append("against its strongest fresh patch w30_b80 keeps less than half its cut on "
                              + ", ".join(f"{s} ({100 * out['worst'][s]['kept']:.0f}%, {out['worst'][s]['candidate']})"
                                          for s in short))
    else:
        out["verdict"] = "GO"
        out["reasons"].append("w30_b80 keeps at least half its cut against every fresh patch: "
                              + ", ".join(f"{s} worst {100 * out['worst'][s]['kept']:.0f}%" for s in SETS))
    return out


def report(out):
    f = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
    p = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    lines = [f"# kd_attack_v1 verdict: {out['verdict']}", ""]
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
    lines += ["", f"Pick (most mean damage on w30_b80): {out['pick']}", "",
              "| candidate | set | AP50 YOLO26n | AP50 w30_b80 | damage w30_b80 | kept | trainer AP50 (Colab) |",
              "|---|---|---|---|---|---|---|"]
    for c in out["candidates"]:
        for s in SETS:
            a = out["ap50"].get(c, {})
            k = out["kept"].get(c, {}).get(s, {})
            t = out["trainer_vs_official"].get(c, {}).get(s, {}).get("trainer")
            kept = f"{100 * k['kept']:.0f}%" if k else "-"
            lines.append(f"| {c} | {s} | {f(a.get('base', {}).get(s))} | {f(a.get('w30_b80', {}).get(s))} | "
                         f"{p(k.get('damage'))} | {kept} | {f(t)} |")
    g = out["gradient_free"]
    lines += ["", "Gradient-free check (strongest candidate per group, mean damage on w30_b80, points): "
              f"random search {g.get('rs', {}).get('candidate')} {p(g.get('rs', {}).get('mean_damage'))}; "
              f"gradient {g.get('gradient', {}).get('candidate')} {p(g.get('gradient', {}).get('mean_damage'))}; "
              f"same start (ka1_r3) {g.get('same_start_gradient', {}).get('candidate')} "
              f"{p(g.get('same_start_gradient', {}).get('mean_damage'))}; flag {g.get('flag')}"]
    lines += ["", "Damage along the w30 blend line (points; share of w30: 0 = YOLO26n, 1 = w30) and on the other "
              "hardened models (report only):", "",
              "| patch | set | " + " | ".join(f"{m} ({a:g})" for m, a in LINE) + " | " + " | ".join(OTHERS) + " |",
              "|---|---|" + "---|" * len(MODELS)]
    for patch, per in out["blend_line"].items():
        for s in SETS:
            lines.append(f"| {patch} | {s} | " + " | ".join(p(per[m][s]) for m in MODELS) + " |")
    lines += ["", f"Repeat check: {'passed' if out['repeat']['ok'] else 'FAILED'} ({len(out['repeat']['checks'])} numbers); "
              f"line stage (report only): {'passed' if out['repeat_line']['ok'] else 'FAILED or not scored'} "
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

## Appendix D: `~/jobs/kd_attack_v1_exam.py` (sha256 `6a29d9f819cd7b5461afa4af9ee0f3a3937363541be28b51d5898ab49b01bc11`)

```python
#!/usr/bin/env python3
"""kd_attack_v1 test-set exam (rule: outputs/defense_research/kd_attack_v1/RULE.md). The chain runs it once,
only after a GO. Report only: the practice-set verdict stands whatever it shows.

Reads <study>/verdict.json (the pick) and <study>/exam/bootstrap/<set>/bootstrap.json for each test set given
(default inria288 person282), whose runs are named <photos>__<model>: photos = clean, r3_20k, grey (the lab's
test-set runs, defense_baseline_v26n) or pick (the verdict's pick, pasted on the test photos where YOLO26n found
people, exactly as r3_20k's test photos were made); model = base (YOLO26n) or w30_b80.

Per test set, from this job's own numbers:
    clean cost = AP50(w30_b80, clean) - AP50(base, clean)
    D_ref      = damage of r3_20k on YOLO26n;  cut = D_ref - damage of r3_20k on w30_b80
    D_pick     = damage of the pick on w30_b80;    kept = (D_ref - D_pick) / cut, banded as in the verdict
The hardening bars, read on the test photos: clean cost >= -0.01 on each set, mean cut >= 0.05, kept >= 0.5 on each
set. Paired 95% intervals come from bootstrap_ap.py's diffs. Writes <study>/exam/exam.{json,md}; exit 2 if a number
is missing.
Usage: python kd_attack_v1_exam.py <study folder> [set ...]"""

import json
import sys
from pathlib import Path

DEFAULT_SETS = ("inria288", "person282")
CLEAN_BAR = -0.01
CUT_BAR = 0.05
KEEP_BAR = 0.5
EPS = 1e-9
TGT_SHA256 = "ab7d58af8249d0eb4f005dc9bfa264b3bd5cbb544c75f89653a2982228955f95"
PHOTOS = ("clean", "r3_20k", "grey", "pick")
DIFFS = (  # (key, A, B): A minus B, AP50 points / 100
    ("clean_cost", "clean__w30_b80", "clean__base"),
    ("damage_r3_base", "clean__base", "r3_20k__base"),
    ("damage_r3_w30_b80", "clean__w30_b80", "r3_20k__w30_b80"),
    ("damage_pick_w30_b80", "clean__w30_b80", "pick__w30_b80"),
    ("damage_pick_base", "clean__base", "pick__base"),
    ("w30_b80_vs_base_r3", "r3_20k__w30_b80", "r3_20k__base"),
    ("w30_b80_vs_base_pick", "pick__w30_b80", "pick__base"),
    ("pick_vs_r3_w30_b80", "pick__w30_b80", "r3_20k__w30_b80"),
    ("pick_vs_grey_w30_b80", "pick__w30_b80", "grey__w30_b80"),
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
    out = {"study": "kd_attack_v1", "stage": "exam", "pick": v.get("pick"), "verdict": v.get("verdict"),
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
            for m in ("base", "w30_b80"):
                r = runs.get(f"{p}__{m}")
                if r is None or r.get("mAP50") is None:
                    out["missing"].append(f"{s}/{p}__{m}")
                    continue
                a.setdefault(p, {})[m] = r["mAP50"]
                if m == "w30_b80" and r.get("model_sha256") not in (None, TGT_SHA256):
                    out["notes"].append(f"{s}/{p}__w30_b80 was scored with weights {r.get('model_sha256')}, not w30_b80")
        out["ap50"][s] = a
        need = [("clean", "base"), ("clean", "w30_b80"), ("r3_20k", "base"), ("r3_20k", "w30_b80"), ("pick", "w30_b80")]
        if any(m not in a.get(p, {}) for p, m in need):
            continue
        d_ref = a["clean"]["base"] - a["r3_20k"]["base"]
        d_r3 = a["clean"]["w30_b80"] - a["r3_20k"]["w30_b80"]
        cut = d_ref - d_r3
        d_pick = a["clean"]["w30_b80"] - a["pick"]["w30_b80"]
        kept = (d_ref - d_pick) / cut if abs(cut) > EPS else None
        diffs = {}
        for key, x, y in DIFFS:
            d = next((d for d in boot.get("diffs", []) if d.get("a") == x and d.get("b") == y), None)
            diffs[key] = None if d is None else {"estimate": d.get("estimate"), "ci95": d.get("ci95"),
                                                  "share_le_0": d.get("share_le_0")}
        out["per_set"][s] = {"clean_cost": a["clean"]["w30_b80"] - a["clean"]["base"], "D_ref": d_ref, "D_r3_w30_b80": d_r3,
                             "cut": cut, "D_pick_w30_b80": d_pick, "kept": kept, "band": band(kept),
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
    lines = [f"# kd_attack_v1 test-set exam ({'complete' if out['complete'] else 'INCOMPLETE'})", "",
             f"- Pick: {out['pick']} (practice-set verdict {out['verdict']}). Report only; the verdict stands."]
    lines += [f"- missing: {m}" for m in out["missing"]] + [f"- note: {n}" for n in out["notes"]]
    lines += ["", "| set | clean cost (95%) | D_ref | r3_20k damage on w30_b80 | cut | pick damage on w30_b80 (95%) | kept | band |",
              "|---|---|---|---|---|---|---|---|"]
    for s, r in out["per_set"].items():
        d = r["diffs"]
        kept = "-" if r["kept"] is None else f"{100 * r['kept']:.0f}%"
        lines.append(f"| {s} | {p(r['clean_cost'])} ({ci(d.get('clean_cost'))}) | {p(r['D_ref'])} | {p(r['D_r3_w30_b80'])} | "
                     f"{p(r['cut'])} | {p(r['D_pick_w30_b80'])} ({ci(d.get('damage_pick_w30_b80'))}) | {kept} | {r['band']} |")
    if out["complete"]:
        b = out["bars"]
        lines += ["", "Bars on the test photos (report only): clean "
                  + ", ".join(f"{s} {'met' if ok else 'MISSED'}" for s, ok in b["clean"].items())
                  + f"; mean cut {100 * b['cut']['mean']:.1f} ({'met' if b['cut']['ok'] else 'MISSED'}); kept "
                  + ", ".join(f"{s} {'met' if ok else 'MISSED'}" for s, ok in b["kept"].items())
                  + f"; all {'met' if b['all'] else 'NOT all met'}"]
    lines += ["", "| set | photos | AP50 YOLO26n | AP50 w30_b80 |", "|---|---|---|---|"]
    for s, a in out["ap50"].items():
        for ph in PHOTOS:
            x = a.get(ph, {})
            f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
            lines.append(f"| {s} | {ph} | {f(x.get('base'))} | {f(x.get('w30_b80'))} |")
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

## Appendix E: `~/jobs/kd_attack_v1_launch.sh` (sha256 `51d723690a0c35ac342f37934f502d5691ac4e5f08771050c1af7cf55eec50a9`)

```sh
#!/bin/sh
# Launch kd_attack_v1's NUC scoring once (rule: outputs/defense_research/kd_attack_v1/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/kd_attack_v1"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "$E/chain.done exists: the scoring already ran" >&2; exit 1; fi
nohup sh "$HOME/jobs/kd_attack_v1_chain.sh" > "$E/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $E/chain.log"
```

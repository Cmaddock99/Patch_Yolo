# adaptive_v3: adaptive_v2's pick run to a plateau, plus a fresh start (rule)

Fixed 2026-12-03 11:44 PST by Hermes (Claude), before any v3 training step. Colin chose this study on 2026-12-03 ("lets start with step one": step 1 of the handoff's recommendation, an adaptive attack v3 against `selfat_v2_hide` run to a plateau, with two starts, `v2_A_orth` and r3_20k). Colab starts only after Colin's OK on this fixed version: he clicks Run all. Committed copy: AP `docs/research/adaptive_v3_rule_2026-12-03.md`, in the same commit as the notebook, its generator and a test that pins the notebook's settings cell (Appendix A) to this file. The git timestamp is the proof it came first. The test sets are used once, for the pick only, as stated below; Colin's OK on this rule covers that.

## Why

- **adaptive_v2 left `selfat_v2_n0` weakened, not broken** (rule AP `b4910bd`; Results Tables §S). The defense kept 42% (INRIA) and 46% (COCO) of its protection on the test sets.
- **Every adaptive_v2 run hit its step cap** (6,000 on Colab; 2,000 for the CPU pilot):
    - `v2_A_orth` (the pick): its best check was its last (step 6,000), one check after its only learning-rate halving (5,500).
    - `v2_G_sum`: last improved at 5,500, one check before its cap, and never halved its learning rate.
    - `v2_A_sum`: halved only at its last check, so it never trained at the lower rate.
    - So v2 is a lower bound on the attack, and 42% / 46% is a best case for the defense.
- **Most of the kept share was the attacker's cost, not the finder.** With no defense, the pick scored 0.672 / 0.537 against r3_20k's 0.562 / 0.489. The defense won back only +5.1 / +1.3 points against it.
- The selfat_v3 rule's POOL_WINS row proposed an adaptive attack v3 against the pool arm's pick, which is `selfat_v2_hide` itself. This study is that attack, run until it stops improving.

## Question

How much of `selfat_v2_n0`'s protection survives when the adaptive attack is run until more steps stop helping? Does the 42% / 46% stand?

**Threat scope** (unchanged from v2): white box. One universal patch, the same on every person: torso, 0.25 × person height (±15% size jitter in training); YOLO26n. Full-body textures, scattered small patches and per-photo patches are not tested.

## The defense under attack (unchanged from v2)

`selfat_v2_n0`: finder `outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth` (step 3000, sha256 `bd3d1f46b992f512…`) at threshold **0.7**. Marked pixels only (complete none), close 2 px, min area 16 px, max area 25%, no dilation, Telea inpainting radius 7. YBT row `selfat_v2_n0` in `configs/patch_defenses_selfat_v2.yaml`.

The AP trainer runs it in the loop as in v2: the patch is pasted at each photo's native size, the real defense runs on uint8 pixels, then the photo is letterboxed for YOLO26n. The backward pass is straight-through for the threshold and post-processing, with the inpainting fill treated as constant (BPDA).

## Known before this study (not v3 results)

- **adaptive_v2's validation curves** (the trainer's number: people found at conf 0.25, grey minus patch, under the defense, mean of the two practice sets; from each run's `history.jsonl`):

    | Run | step 1,000 | 2,500 | 4,000 | 5,500 | 6,000 | best | learning-rate halving |
    |---|---|---|---|---|---|---|---|
    | `v2_A_orth` | 0.072 | 0.147 | 0.153 | 0.121 | **0.165** | 6,000 | at 5,500 |
    | `v2_A_sum` | 0.019 | 0.144 | 0.146 | 0.162 | 0.139 | 0.162 at 4,500 | at 6,000 (the last check) |
    | `v2_G_sum` | 0.167 | 0.193 | 0.218 | **0.250** | 0.243 | 0.250 at 5,500 | never |

- **Practice AP50 under `selfat_v2_n0`** (INRIA / COCO, mean; adaptive_v2's `pick.json`, YBT `872cdca`): `v2_A_orth` 0.4243 / 0.5998 (0.5121), `v2_G_sum` 0.4626 / 0.6210 (0.5418), `v2_A_sum` 0.4748 / 0.6105 (0.5427), pilot 0.7078 / 0.6716 (0.6897); r3_20k 0.6911 / 0.6815.
- **The trainer's number and practice AP50 ranked v2's runs differently:** `v2_G_sum` was first by the trainer's number but second by AP50, 3.0 points behind `v2_A_orth`.
- **Test numbers** (adaptive_v2, raw `metrics.json`, INRIA / COCO): the pick with the defense P = 0.7230 / 0.5503; r3_20k with the defense R_def = 0.9494 / 0.6215; r3_20k with no defense R_none = 0.5618 / 0.4891. Protection kept = (P − R_none) / (R_def − R_none) = 0.416 / 0.462.
- **T4 speed** (v2, validations included): 1.87–1.93 s/step with the summed step, 2.48 s/step with the orthogonal step.

## The attacks

**Common settings:** adaptive_v2's command (Appendix A; `adaptive_A`'s recipe), with exactly four changes:

- `--steps 16000` (v2: 6000), `--lr-decays 3` (v2: 1), `--min-steps 6000` (v2: 2500);
- `--save-val-patches`, which keeps every check's patch as `patch_step<N>.png` (AP `ba63130`; off by default, no effect on training).

Recipe: YOLO26n; train sets `inria/train514` + `coco/person_train`; validation on the full practice sets `inria/val100` + `coco/person_val150`; `--loss boxmax`, hinge margin −1.5, TV 0.02; a 300 px patch at scale 0.25; targets gt+det (conf 0.4), people under 40 px skipped; v1's random transforms (scale 0.15, position 0.05, rotation 10°, brightness 0.08, contrast 0.15, noise 0.03); evasion weight 1, margin 1; batch 16, lr 0.002, a check every 500 steps; seed 0; full precision on a **T4** (the notebook's first cell refuses any other GPU, as v2 ran on T4s). `--defend-workers` is set to the runtime's CPU count: it only spreads the defense's CPU part over threads (AP branch `parallel-defend`, merged 2026-11-29: tests show identical outputs, masks and gradients, and after 3 real NUC training steps the patch was bit-identical for the old loop, 0 workers and 4 workers).

| Name | Start | Losses combined | From step | Cap |
|---|---|---|---|---|
| `v3_A_orth` | `v2_A_orth`'s step-6,000 state (patch, Adam state, learning rate 0.001, plateau state) | orthogonal | 6,000 | 16,000 |
| `v3_R_orth` | r3_20k (sha256 `1a99cdc5…`), fresh | orthogonal | 0 | 16,000 |

- Colab runs them in this order. Both runs are resumable, so a disconnect just needs Run all again; a finished run is skipped.
- **Why these:**
    - `v3_A_orth` continues v2's pick: it answers directly whether the cap stopped it early.
    - `v3_R_orth` is a fresh patch made against this defense (Bayer 2026), from the strongest patch against YOLO26n alone. v2 planned this start but ran it only as a small CPU pilot (batch 4, 2,000 steps, summed step), which barely moved (its trainer's number stayed below 0).
- **Not continued:**
    - `v2_G_sum`: first by the trainer's number (0.250), but 3.0 points behind `v2_A_orth` by AP50, and it used the summed step, which lost to the orthogonal one. Colin's pick named two starts. Continuing it would be a later study with its own rule.
    - `v2_A_sum`: same start as `v2_A_orth`, little gain after step 2,500 (0.144 → best 0.162), 3.1 points behind `v2_A_orth` by AP50.
    - The CPU pilot (above).
- **How `v3_A_orth` continues:** the notebook copies v2's `checkpoint.pt` and `patch_best.png` (pinned in the inputs) into the run's folder, only while it has no checkpoint of its own, then runs v2's command plus the four changes with `--resume`. The patch, the Adam state (with the halved learning rate), the plateau state and the best patch so far all carry over. The numpy random stream restarts at seed 0 + 6,000, as any resume does.

## Run to a plateau

- A check **improves** when the trainer's number beats the best so far by at least 0.005 (as in v2).
- After 3 checks in a row without improvement (1,500 steps), and not before step 6,000, the learning rate halves, up to 3 halvings in all (0.002 → 0.00025; `v3_A_orth` has already used one). After the last halving, 3 more checks without improvement stop the run.
- `v3_A_orth`'s plateau state continues from v2's. A run whose last improvement comes at step S stops by step max(S, 6,000) + 6,000 at the latest (within the cap whenever S ≤ 10,000).
- A run that reaches its cap still improving is reported as **not plateaued**: a lower bound on the attack, as in v2.

## Which runs count

- **Cutoff:** runs whose `summary.json` is on Drive (`colab/runs/<name>/`) by **2026-12-10 23:59 PST** count.
- **Scoring starts** once, when both have finished, or at the cutoff with the one that has.
- A run that finishes later is reported on the practice sets only; it can't change the pick or add a test score.
- **INCOMPLETE:** no run finished by the cutoff.

## Candidates (decided now)

- Per counted run: its **3 best checks by the trainer's number after its start** (ties go to the later check), **plus its last check**. The start (step 6,000 for `v3_A_orth`, step 0 for `v3_R_orth`) never counts.
- Each candidate is that check's `patch_step<N>.png`. A check whose PNG is missing is dropped and reported.
- Why several checks per run: the trainer's number and practice AP50 disagreed in v2, so each run's best by one isn't necessarily its best by the other.

## Pick (practice sets; decided now)

- **Sweep:** `defense_baseline_sweep.py` on `inria_val100` + `person_val150`, rows `none` + `selfat_v2_n0`, patch condition (`configs/patch_defenses_selfat_v2.yaml`), for every candidate and for the **reference `v2_A_orth`** (v2's pick, re-run in the same job).
- **Rule:** the candidate with the **lowest mean person AP50 under `selfat_v2_n0`** over the two practice sets wins, if that mean is at least **1 point below the reference's** (the same 1-point margin as v2). A value exactly on the bar passes; ties go to the earlier candidate (run order, then rank).
- If no candidate clears the bar, nothing new is test-scored: **V2_STANDS**.

## Test sets (once; the pick only)

- `inria288` + `person282`, rows `none` + `selfat_v2_n0`: the pick (patch, grey and clean), `v2_A_orth` (patch) and r3_20k (patch). All runs are fresh, at one YBT commit, so they pair photo by photo.
- Also: paired bootstrap intervals (`bootstrap_ap.py`, 2,000 draws, seed 0), patch-only fake people (`patch_only_fp.py`, 218 person-free COCO photos), proper / any / fully missed people (`hidden_or_split_eval.py`), and the pick's and `v2_A_orth`'s practice-set localization (`patch_finder_eval.py --complete none`, thresholds 0.3 / 0.5 / 0.7 / 0.9).

## Verdict (fixed now; `~/jobs/adaptive_v3_verdict.py`, Appendix C3)

| Verdict | When | Next (a proposal; Colin decides) |
|---|---|---|
| INCOMPLETE | A needed result is missing (exit code 2). | Re-run that stage; the rule doesn't change. |
| V2_STANDS | No candidate beat `v2_A_orth` by 1 point on the practice sets. | v2's test numbers (42% / 46% kept) stand. Report whether the runs plateaued (stronger support) or hit the cap. Then harden YOLO26n (step 4). |
| STRONGER | The pick was test-scored. | Report the bands and the kept shares below. If the worst-case kept share differs from v2's, the resume's B5 needs new numbers (Colin's OK, via the resume-builder skill). Then step 4. |

**Bands, per test set** (v2's; P = person AP50 with `selfat_v2_n0` under the pick; R_def / R_none = r3_20k with / without the defense; all from this job's fresh runs):

| Band | Rule |
|---|---|
| **broken** | P ≤ R_none + 0.05 |
| **holds** | P ≥ R_def − 0.05 |
| **weakened** | in between |

Checked in that order (broken first). A value exactly at a bar counts as that band.

**Protection kept** = (P − R_none) / (R_def − R_none), reported for the pick, for `v2_A_orth` (re-scored in the same job) and for the **worst case of the two**, per set (the lower P), with its band. The worst case is the headline: it can only make the defense look worse, never better (the worst case over attacks, as in AutoAttack).

## Always reported (can't change the verdict)

- **Attack strength against steps**, per run: the trainer's number and finder found at every check (v2's checks before it, for `v3_A_orth`), every learning-rate halving, and whether it stopped on a plateau or at the cap.
- **Practice AP50** for every candidate (rows `none` + `selfat_v2_n0`), next to its trainer's number: how well the two metrics agree.
- **Test sets:** the bands, the kept shares (pick, v2, worst case), bootstrap intervals and band shares, the pick minus `v2_A_orth` with its interval, the attacker's cost (pick with no defense − r3_20k with no defense), the defense's win-back (pick with − without the defense), the clean cost of the defense, fake people, and proper / any / fully missed.
- **Localization** of the pick and `v2_A_orth` by size and threshold.
- **Repeat check:** the fresh `v2_A_orth` and r3_20k test numbers against adaptive_v2's (P_v2, R_def, R_none; tolerance 0.002). A failure is flagged and explained first, but never changes the verdict.
- **Speed:** Colab minutes and s/step per run.
- **Scope:** one torso patch per person at 0.25 × height; YOLO26n; one seed per run.

## Timing

- **Colab T4**, started by Colin (Run all). Worst case, both runs to the cap: `v3_A_orth` 10,000 steps × 2.48 s ≈ 6.9 h; `v3_R_orth` 16,000 × 2.48 s ≈ 11 h. That's up to about 18 T4 hours; plateau stops should cut it. Colab may end a session sooner, so it may take two Run alls.
- **NUC, after Colab** (nice 10, 2 threads): about 13 min per practice sweep (v2's took 12.9–13.3 min), for up to 8 candidates plus the reference, so up to about 2 h. With a pick, about 2 h more for the test sets and the checks (v2's test stage took about 1.2 h; this one adds a `v2_A_orth` test sweep and the localization).
- Started by a watcher job with `sh ~/jobs/adaptive_v3_launch.sh` (Appendix D), which refuses to start without this file.

## Built and checked before the rule was fixed

1. **Trainer option** (AP `ba63130`), built test-first: `--save-val-patches` and its file helper each failed before their code, and `main()`'s wiring was driven end to end with a fake detector on a 2-photo dataset. Two pins of existing behaviour that this study relies on pass as they are: a finished run continues in its own folder with `--resume` and a higher `--steps` (history appended), and a resumed plateau schedule with more halvings allowed keeps halving. Full AP suite: 104 passed.
2. **The continued run is v2's recipe, bit for bit** (NUC CPU; `adaptive_v3/probes/av3_offcheck*`): resuming `v2_A_orth`'s real step-6,000 state for 4 steps on 4 photos per set, this commit with YBT `5bfa13e`'s `patch_finder.py` trained exactly like adaptive_v2's trainer (AP `d421a58`) with YBT `872cdca`'s copy. Patch, Adam state, plateau state, history and best patch were all equal; only the per-check PNGs were new.
3. **Notebook** (AP `experiments/make_adaptive_v3_notebook.py` → `experiments/adaptive_v3_colab.ipynb` and Drive `colab/adaptive_v3_colab.ipynb`). Its test (8 cases) checks that every code cell compiles; that the settings cell is Appendix A of this file; that the continued run is v2's command with only the four changes; that the fresh run differs from `v3_A_orth` only in its start; that the GPU cell refuses anything but a T4; that v2's state is copied in once and never over a run's own checkpoint; that the runs cell runs the unfinished runs in order with the defense workers and skips a finished one; and that the input check pins exactly the starting files the runs read. Ten deliberately broken versions of the generator each failed it.
4. **NUC scripts, tested on fake results** (`~/jobs/test_adaptive_v3_scripts.py`, 20 cases, each seen failing first): candidates (best three plus the last, the start never counts, only the rule's two runs, unfinished runs and missing PNGs), the pick (strongest, the bar, exactly on the bar, ties, no reference, missing results), the verdict (V2_STANDS, every band at and around its bars, the kept shares and the worst case, missing results with exit code 2, the repeat check flagging without changing anything, both files written), and the smoke run's test-set swap.
5. **Inputs:** Drive `colab/adaptive_v3/adaptive_v3_inputs.tar` (sha256 `218fe8d21fe5428f…`) and its `MANIFEST.json` (sha256 `6180d902d68218b4…`), built from the committed HEADs (AP `ba63130`, YBT `5bfa13e`). Every photo-set pin (images and labels, all four sets), the finder weights, `yolo26n.pt` and `adaptive_A.png` equal adaptive_v2's pins, so Drive's `patchsets_v2.tar` is reused. Only the three code files differ, and item 2 shows they train identically.
6. **Pre-flight of the notebook** (NUC CPU; `adaptive_v3/probes/av3_preflight.{py,log}`): the notebook's real code cells after the GPU check and the Drive mount ran against a simulated `/content`, with the real inputs tar and tiny CPU settings (4 photos per set, a check every 2 steps).
    - The input check printed ALL INPUTS MATCH.
    - `v3_A_orth` started from v2's step-6,000 state (learning rate 0.001, v2's plateau state), loaded under torch 2.11's default `weights_only=True`, as Colab's torch loads it. `v3_R_orth` started from r3_20k.
    - After a cut-off of `v3_A_orth`, a second Run all resumed it from its own checkpoint (step 6,002; v2's state wasn't copied in again) and skipped the finished `v3_R_orth`. After a cut-off of `v3_R_orth`, a third Run all resumed it (step 2 → 4) and skipped `v3_A_orth`.
    - Every check's PNG was saved, and the summary cell wrote both files.
7. **Chain smoke, both paths** (NUC; `V3_SMOKE=1`: 2 photos per set, with the test stage pointed at the practice sets through `V3_TEST_SETS`, so no test photo was used), on the pre-flight's two runs:
    - As they were (`probes/av3_chain_smoke.log`, 11:21–11:26): 4 candidates, no pick, V2_STANDS. Every stage exit 0.
    - With `v3_R_orth`'s last check swapped for `v2_G_sum`'s patch to force a pick (`probes/av3_chain_smoke_test_path.log`, 11:30–11:42): the pick, all three test sweeps, the bootstrap, fake people, hidden-or-split, localization and the verdict (STRONGER). Every stage exit 0.
    - Their numbers mean nothing (2 photos). The repeat check reads FLAGGED in a smoke run because the stand-in sets have no adaptive_v2 numbers; it passes only when there is something to compare.

## Findings used / set aside

- **Used: Tramèr 2020, Athalye 2018 and AutoAttack** (`tramer2020_adaptive_attacks.md`, `athalye2018_obfuscated_gradients.md`, `croce2020_autoattack_ensemble.md`): run until more steps stop helping, with a step-size schedule, and report the worst case over attacks. That gives the long cap, three halvings, the plateau stop and the worst-case kept share.
- **Used: Bayer 2026** (`bayer2026_higher_order_patches.md`): a retrained defense must face fresh patches made against it. `v3_R_orth` is one; v2's patches were made against this defense too.
- **Used: Feng 2022** (`feng2022_ood_smoothing_semprior.md`): a separate loss against the finder plus the detector loss, run long, broke SAC. Both losses and BPDA stay, as in v1 and v2.
- **Used: Bryniarski 2022** (`bryniarski2022_orthogonal_pgd_detection_evasion.md`): the orthogonal step, which beat the sum by 3.1 points in v2 (one seed each), for both runs.
- **Used: our own adaptive_v2 lessons:** caps stop attacks early (hence the plateau rule with a long cap); the trainer's number and AP50 disagree (hence several checks per run, picked by AP50); report the attacker's cost and the defense's win-back next to the kept share.
- **Used: our own `finder_checks_v1`:** its per-photo attacks stopped short at 100 steps; the plateau rule applies the same lesson to the universal patch.
- **Set aside: MAT's full attack grid** (`metzen2021_meta_adversarial_training_universal_patches.md`), kept small. The halvings cover several step sizes; the two runs give two starts. Random starts were weak in every earlier round (+10 at best). Low-pass patches and a gradient-free check are set aside: the BPDA gradient is clearly informative here (the finder's found share fell from 0.72 to about 0.12 during `v2_A_orth`'s training), and a gradient-free search over a 300 px universal patch costs far more than this budget. MAT's grid fits the hardening step (step 4).
- **Set aside: more seeds and restarts** (AutoAttack). Two runs fit in about 18 T4 hours, and Colin's pick named two starts.
- **Set aside: mixed precision (AMP).** Still untested on the gradients through the finder and the inpainting.
- **Set aside: a CPU pilot on the NUC.** v2's (batch 4, 2,000 steps) took 4.5 hours and barely moved. One that runs to a plateau at batch 16 would take days on the NUC, so it can't answer this rule's question in time.
- **Set aside: shape completion** (completion_check_v1: STOP; it stays off).

## Files

- **Drive:** `colab/adaptive_v3/` (inputs tar, `MANIFEST.json`), `colab/adaptive_v3_colab.ipynb`, and `colab/runs/v3_{A_orth,R_orth}/` plus `adaptive_v3_colab_summary.json` and `adaptive_v3_colab_done.txt` (written by Colab).
- **NUC** `outputs/defense_research/adaptive_v3/`: `RULE.md` (this file), `MANIFEST.json`, `probes/`, `colab/`, `candidates.json`, `cand/`, `pick.json`, `test/`, `bootstrap/`, `localization/`, `verdict.{json,md,log}`, `chain.log` and the done-files.
- **Jobs:** `~/jobs/adaptive_v3_chain.sh` (Appendix B), `adaptive_v3_{candidates,pick,verdict}.py` (Appendix C), `adaptive_v3_launch.sh` (Appendix D), `test_adaptive_v3_scripts.py`, `adaptive_v3_build_inputs.sh`, `adaptive_v3_preflight.py`.
- **AP:** `docs/research/adaptive_v3_rule_2026-12-03.md`, `experiments/make_adaptive_v3_notebook.py`, `experiments/adaptive_v3_colab.ipynb`, `tests/patch_tests/test_adaptive_v3_notebook.py`.

## Appendix A: the notebook's settings cell (verbatim; AP `experiments/make_adaptive_v3_notebook.py`)

```python
# ---- fixed by the rule (AP docs/research/adaptive_v3_rule_2026-12-03.md): do not edit ------------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = ('--model yolo26n --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 16000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 3 --lr-decay-factor 0.5 '
          '--min-steps 6000 --save-val-patches '
          f'--defense finder --finder-module {C}/patch_finder.py --sac-root {C}/SegmentAndComplete '
          f'--finder-ckpt {C}/weights/selfat_v2_hide_best.pth --finder-threshold 0.7 '
          '--finder-complete none --finder-dilate 0 --finder-min-area 16 --finder-max-area-frac 0.25 '
          '--finder-close 2 --inpaint-radius 7 --evade-weight 1 --evade-margin 1')
ARMS = {  # run in this order
    'v3_A_orth': f'--init {C}/inits/adaptive_A.png --combine orthogonal',
    'v3_R_orth': f'--init {C}/inits/r3_20k.png --combine orthogonal',
}
CONTINUES = {'v3_A_orth': 'v2_A_orth'}  # starts from that v2 run's step-6000 state
print(TRAINER, COMMON, ARMS, CONTINUES, sep='\n')
```

## Appendix B: `~/jobs/adaptive_v3_chain.sh` (verbatim)

```sh
#!/bin/sh
# adaptive_v3 scoring on the NUC (rule: outputs/defense_research/adaptive_v3/RULE.md). Runs ONCE, after
# the Colab runs were copied to $E/colab/<run>/. Launch: sh ~/jobs/adaptive_v3_launch.sh
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a
# relaunch; chain.done comes last, even after a failure):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC
#   1. candidates (~/jobs/adaptive_v3_candidates.py): per finished run, its 3 best checks + its last
#   2. practice sweep (rows none + selfat_v2_n0, patch, inria_val100 + person_val150) per candidate,
#      and for the reference v2_A_orth (adaptive_v2's pick) in the same job
#   3. pick (~/jobs/adaptive_v3_pick.py)
#   4. the pick only: test sweeps (inria288 + person282, rows none + selfat_v2_n0: the pick with patch,
#      grey and clean; v2_A_orth and r3_20k with patch), bootstrap, fake people, hidden-or-split,
#      practice-set localization of the pick and v2_A_orth
#   5. verdict (~/jobs/adaptive_v3_verdict.py)
# Smoke mode: V3_OUT=/tmp/x V3_SMOKE=1 (2 photos per set, MLflow to a /tmp file store); V3_TEST_SETS swaps the
# test sets for a smoke run (the smoke used the practice sets, so no test photo was touched before the rule).
Y="$HOME/YOLO-Bad-Triangle"
E="${V3_OUT:-$Y/outputs/defense_research/adaptive_v3}"
R3="$Y/outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png"
V2ORTH="$Y/outputs/defense_research/adaptive_v2/v2_A_orth/patch.png"
CFG=configs/patch_defenses_selfat_v2.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
PRACTICE="--datasets inria_val100 person_val150"
TESTSETS="${V3_TEST_SETS:-inria288 person282}"
export V3_TEST_SETS="$TESTSETS"  # the verdict reads the same names
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS=2
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SELFAT_V2_CHECKPOINT_PATH="$Y/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
SMOKE=""
FSMOKE=""
if [ -n "${V3_SMOKE:-}" ]; then
  SMOKE="--set runner.max_images=2"
  FSMOKE="--max-images 2"
  export MLFLOW_TRACKING_URI="file:///tmp/av3_smoke_mlruns"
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

# ---- 0. header
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${V3_SMOKE:+ (SMOKE)}, test sets $TESTSETS"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: finder selfat_v2_hide $(sha "$SELFAT_V2_CHECKPOINT_PATH") at $SELFAT_V2_THRESHOLD, config $(sha "$CFG"), r3_20k $(sha "$R3"), v2_A_orth $(sha "$V2ORTH")"
stamp "sha256: scripts candidates $(sha "$HOME/jobs/adaptive_v3_candidates.py"), pick $(sha "$HOME/jobs/adaptive_v3_pick.py"), verdict $(sha "$HOME/jobs/adaptive_v3_verdict.py")"
for run in v3_A_orth v3_R_orth; do
  d="$E/colab/$run"
  if [ ! -d "$d" ]; then stamp "colab $run: missing"; continue; fi
  if cmp -s "$d/MANIFEST.json" "$E/MANIFEST.json"; then m=matches; else m="DIFFERS or is missing"; fi
  stamp "colab $run: manifest $m; summary.json $([ -f "$d/summary.json" ] && echo yes || echo NO); checks saved $(ls "$d" | grep -c '^patch_step')"
done

# ---- 1. candidates
python3 "$HOME/jobs/adaptive_v3_candidates.py" "$E" > "$E/candidates.log" 2>&1 < /dev/null
echo $? > "$E/candidates.done"
stamp "candidates ($(cat "$E/candidates.done")): $(python3 -c "import json; c=json.load(open('$E/candidates.json')); print(len(c['candidates']), 'checks:', ' '.join(x['name'] for x in c['candidates']), '| missing PNG:', c['missing_png'] or 'none')" 2>&1)"

# ---- 2. practice sweeps: the reference first, then every candidate
LIST=$(python3 -c "import json; [print(c['name'], c['png']) for c in json.load(open('$E/candidates.json'))['candidates']]" 2>/dev/null)
printf '%s\n%s\n' "ref_v2_A_orth $V2ORTH" "$LIST" | while read -r NAME PNG; do
  [ -n "$NAME" ] || continue
  C="$E/cand/$NAME"
  if [ "$(cat "$C/practice.done" 2>/dev/null)" = "0" ]; then stamp "practice $NAME skipped (done)"; continue; fi
  if ! place "$PNG" "$C"; then stamp "practice $NAME: $C/patch.png differs from $PNG; refusing to mix results"; echo mismatch > "$C/practice.done"; continue; fi
  stamp "practice $NAME start (sha256 $(sha "$C/patch.png"))"
  .venv/bin/python $SWEEP --patch "$NAME=$C/patch.png" --model yolo26n.pt --out "$C/practice" --defense-config $CFG \
    --defenses selfat_v2_n0 --conditions patch $PRACTICE $SMOKE > "$C/practice.log" 2>&1 < /dev/null
  echo $? > "$C/practice.done"
  stamp "practice $NAME done ($(cat "$C/practice.done"))"
done

# ---- 3. pick
python3 "$HOME/jobs/adaptive_v3_pick.py" "$E" > "$E/pick.log" 2>&1 < /dev/null
echo $? > "$E/pick.done"
PICK=$(python3 -c "import json; print(json.load(open('$E/pick.json'))['pick'] or '')" 2>/dev/null)
stamp "pick ($(cat "$E/pick.done")): ${PICK:-none} | $(python3 -c "import json; p=json.load(open('$E/pick.json')); print('ref mean', p['ref_mean'], 'bar', p['bar'], 'strongest', p['strongest'], p['means'].get(p['strongest']) if p['strongest'] else '', '|', p['reason'])" 2>&1)"

# ---- 4. the pick only: test sets once, plus its checks
if [ -n "$PICK" ]; then
  T="$E/test"
  PPNG=$(python3 -c "import json; print(next(c['png'] for c in json.load(open('$E/candidates.json'))['candidates'] if c['name'] == '$PICK'))")
  for spec in "$PICK|$PPNG|patch grey clean" "v2_A_orth|$V2ORTH|patch" "r3_20k|$R3|patch"; do
    NAME=${spec%%|*}; rest=${spec#*|}; PNG=${rest%%|*}; CONDS=${rest#*|}
    if done0 "test_$NAME"; then stamp "test $NAME skipped (done)"; continue; fi
    if ! place "$PNG" "$T/$NAME"; then stamp "test $NAME: patch differs; refusing"; echo mismatch > "$E/test_$NAME.done"; continue; fi
    stamp "test $NAME start ($CONDS; sha256 $(sha "$T/$NAME/patch.png"))"
    .venv/bin/python $SWEEP --patch "$NAME=$T/$NAME/patch.png" --model yolo26n.pt --out "$T/$NAME" --defense-config $CFG \
      --defenses selfat_v2_n0 --conditions $CONDS --datasets $TESTSETS $SMOKE > "$T/$NAME.log" 2>&1 < /dev/null
    echo $? > "$E/test_$NAME.done"
    stamp "test $NAME done ($(cat "$E/test_$NAME.done"))"
  done
  if ! done0 bootstrap; then
    stamp "bootstrap start"
    rc=0
    for ds in $TESTSETS; do
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/bootstrap/$ds" --n 2000 --seed 0 \
        --run "pick_def=$T/$PICK/$ds/patch__selfat_v2_n0" --run "pick_none=$T/$PICK/$ds/patch__none" \
        --run "v2_def=$T/v2_A_orth/$ds/patch__selfat_v2_n0" --run "v2_none=$T/v2_A_orth/$ds/patch__none" \
        --run "r3_def=$T/r3_20k/$ds/patch__selfat_v2_n0" --run "r3_none=$T/r3_20k/$ds/patch__none" \
        --run "grey_def=$T/$PICK/$ds/grey__selfat_v2_n0" --run "grey_none=$T/$PICK/$ds/grey__none" \
        --run "clean_def=$T/$PICK/$ds/clean__selfat_v2_n0" --run "clean_none=$T/$PICK/$ds/clean__none" \
        --diff pick_def:r3_none:0.05 --diff pick_def:r3_def:-0.05 --diff v2_def:r3_none:0.05 \
        --diff v2_def:r3_def:-0.05 --diff pick_def:v2_def --diff pick_def:pick_none --diff pick_none:r3_none \
        --diff pick_def:r3_def --diff clean_def:clean_none > "$E/bootstrap_$ds.log" 2>&1 < /dev/null || rc=$?
    done
    echo $rc > "$E/bootstrap.done"
    stamp "bootstrap done ($rc)"
  fi
  if ! done0 patch_only_fp; then
    .venv/bin/python scripts/patch_only_fp.py --patch "$T/$PICK/patch.png" --out "$T/$PICK/patch_only_fp.json" \
      --model yolo26n.pt > "$T/patch_only_fp.log" 2>&1 < /dev/null
    echo $? > "$E/patch_only_fp.done"
    stamp "patch-only fake people done ($(cat "$E/patch_only_fp.done")): $(python3 -c "import json; d=json.load(open('$T/$PICK/patch_only_fp.json')); print({k: d[k] for k in d if not isinstance(d[k], (list, dict))})" 2>&1 | cut -c1-200)"
  fi
  if ! done0 hidden_or_split; then
    rc=0
    for ds in $TESTSETS; do
      .venv/bin/python scripts/analysis/hidden_or_split_eval.py --model yolo26n.pt --out "$T/hidden_or_split_$ds.json" \
        --run "pick_none=$T/$PICK/$ds/patch__none" --run "pick_def=$T/$PICK/$ds/patch__selfat_v2_n0" \
        --run "v2_def=$T/v2_A_orth/$ds/patch__selfat_v2_n0" --run "r3_def=$T/r3_20k/$ds/patch__selfat_v2_n0" \
        --run "grey_def=$T/$PICK/$ds/grey__selfat_v2_n0" > "$T/hidden_or_split_$ds.log" 2>&1 < /dev/null || rc=$?
    done
    echo $rc > "$E/hidden_or_split.done"
    stamp "hidden-or-split done ($rc)"
  fi
  if ! done0 localization; then
    .venv/bin/python scripts/analysis/patch_finder_eval.py --finder selfat_v2_hide="$SELFAT_V2_CHECKPOINT_PATH" \
      --patch "$PICK=$T/$PICK/patch.png" --patch "v2_A_orth=$V2ORTH" --set inria/val100 --set coco/person_val150 \
      --complete none --thresholds 0.3 0.5 0.7 0.9 --report-threshold 0.7 --save-examples 4 --threads 2 $FSMOKE \
      --out "$E/localization" > "$E/localization.log" 2>&1 < /dev/null
    echo $? > "$E/localization.done"
    stamp "localization done ($(cat "$E/localization.done"))"
  fi
else
  stamp "no pick: nothing is test-scored"
fi

# ---- 5. verdict
python3 "$HOME/jobs/adaptive_v3_verdict.py" "$E" > "$E/verdict.log" 2>&1 < /dev/null
echo $? > "$E/verdict.done"
stamp "verdict ($(cat "$E/verdict.done")): $(python3 -c "import json; v=json.load(open('$E/verdict.json')); print(v['verdict'], v.get('bands', ''), v.get('bands_worst', ''))" 2>&1)"
stamp "chain finished"
echo finished > "$E/chain.done"
```

## Appendix C1: `~/jobs/adaptive_v3_candidates.py` (verbatim)

```python
#!/usr/bin/env python3
"""adaptive_v3 candidates (rule: outputs/defense_research/adaptive_v3/RULE.md, section "Candidates").

    python3 adaptive_v3_candidates.py ROOT

ROOT/colab/<run>/ holds each Colab run as copied from Drive. A run counts when it has summary.json
(it finished: a plateau stop or the step cap). Its candidates are its 3 best validation checks by the
trainer's own number (gain over grey under the defense, mean of the two practice sets; ties go to the
later check), plus its last check, all after its starting point (step 6000 for the run that continues
adaptive_v2, step 0 for the fresh one). Only the rule's two runs count; any other folder is ignored.
Each candidate is that check's patch_step<N>.png; a check whose PNG is missing is dropped and listed.
Writes ROOT/candidates.json and prints it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = ("v3_A_orth", "v3_R_orth")  # the rule's order
START = {"v3_A_orth": 6000, "v3_R_orth": 0}
TOP = 3


def checks(run_dir: Path) -> list[tuple[int, float]]:
    out = []
    for line in (run_dir / "history.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if "val" in rec:
                out.append((int(rec["step"]), float(rec["val"]["gain_over_grey"])))
    return out


def candidates(root: Path) -> dict:
    runs, cands, missing = {}, [], []
    for run in RUNS:
        d = root / "colab" / run
        summary = d / "summary.json"
        if not summary.is_file() or not (d / "history.jsonl").is_file():
            runs[run] = {"finished": False}
            continue
        s = json.loads(summary.read_text())
        after = [(step, gain) for step, gain in checks(d) if step > START[run]]
        stopped = (s.get("schedule") or {}).get("stopped")
        runs[run] = {
            "finished": True,
            "checks": len(after),
            "last_step": max((st for st, _ in after), default=START[run]),
            "best_check": max(after, key=lambda c: (c[1], c[0]), default=None),
            "ended": f"plateau stop at {stopped}" if stopped is not None
            else "step cap (still improving or not yet stopped)",
            "schedule": s.get("schedule"),
            "minutes": s.get("minutes"),
        }
        ranked = sorted(after, key=lambda c: (-c[1], -c[0]))[:TOP]
        last = max(after, key=lambda c: c[0], default=None)
        chosen = ranked + ([last] if last is not None and last not in ranked else [])
        for step, gain in chosen:
            name = f"{run}_s{step}"
            png = d / f"patch_step{step:06d}.png"
            if not png.is_file():
                missing.append(name)
                continue
            why = [f"rank {ranked.index((step, gain)) + 1} by the trainer's number"] if (step, gain) in ranked else []
            if last is not None and step == last[0]:
                why.append("last check")
            cands.append({"name": name, "run": run, "step": step, "gain_over_grey": gain, "png": str(png),
                          "why": why})
    return {"rule": f"per finished run: its {TOP} best checks by gain_over_grey after its start (ties: later), "
                    "plus its last check", "runs": runs, "candidates": cands, "missing_png": missing}


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    out = candidates(root)
    (root / "candidates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## Appendix C2: `~/jobs/adaptive_v3_pick.py` (verbatim)

```python
#!/usr/bin/env python3
"""adaptive_v3 pick (rule: outputs/defense_research/adaptive_v3/RULE.md, section "Pick").

    python3 adaptive_v3_pick.py ROOT

Reads ROOT/candidates.json, each candidate's practice sweep ROOT/cand/<name>/practice/results.json
and the reference's (adaptive_v2's pick v2_A_orth, re-run in the same job) at
ROOT/cand/ref_v2_A_orth/practice/results.json. The candidate with the lowest mean person AP50 under
selfat_v2_n0 over the two practice sets wins, if that mean is at least 1 point (0.010) below the
reference's; a value exactly on the bar passes; ties go to the earlier candidate (candidates.json
order). Without the reference nothing is picked (incomplete). Writes ROOT/pick.json and prints it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
ROW = "selfat_v2_n0"
REF = "ref_v2_A_orth"
MARGIN = 0.010


def practice(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    d = json.loads(path.read_text())["datasets"]
    vals = {ds: (d.get(ds, {}).get(ROW) or {}).get("patch") for ds in SETS}
    return vals if all(v is not None for v in vals.values()) else None


def pick(root: Path) -> dict:
    cands = [c["name"] for c in json.loads((root / "candidates.json").read_text())["candidates"]]
    res = {n: practice(root / "cand" / n / "practice" / "results.json") for n in [REF, *cands]}
    means = {n: sum(v.values()) / len(SETS) for n, v in res.items() if v is not None}
    counted = [n for n in cands if n in means]
    out = {
        "rule": f"lowest mean practice AP50 under {ROW}; must be <= the reference ({REF}) mean - {MARGIN}",
        "practice": {n: v for n, v in res.items() if v is not None},
        "means": means,
        "missing": [n for n in cands if n not in means],
        "ref_mean": means.get(REF),
        "bar": None,
        "strongest": min(counted, key=lambda n: (means[n], cands.index(n))) if counted else None,
        "pick": None,
        "incomplete": REF not in means,
        "reason": "",
    }
    if out["incomplete"]:
        out["reason"] = f"the reference {REF} has no practice results"
        return out
    out["bar"] = means[REF] - MARGIN
    s = out["strongest"]
    if s is not None and means[s] <= out["bar"] + 1e-9:
        out["pick"] = s
        out["reason"] = f"{s} is the strongest candidate and clears the bar"
    else:
        out["reason"] = "no candidate beat the reference by 1 point under the defense on the practice sets"
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    out = pick(root)
    (root / "pick.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## Appendix C3: `~/jobs/adaptive_v3_verdict.py` (verbatim)

```python
#!/usr/bin/env python3
"""adaptive_v3 verdict (rule: outputs/defense_research/adaptive_v3/RULE.md, section "Verdict").

    python3 adaptive_v3_verdict.py ROOT

Checked in this order:
- INCOMPLETE: pick.json is missing or says incomplete, or the pick's test results are missing (exit 2).
- V2_STANDS: no candidate beat adaptive_v2's pick (v2_A_orth) by 1 point on the practice sets; nothing
  new was test-scored, and adaptive_v2's test numbers stand.
- STRONGER: the pick was test-scored. Per test set, with P = person AP50 with selfat_v2_n0 under the
  pick, R_def / R_none = the same under r3_20k with / without the defense (all from this job's fresh
  runs, ROOT/test/<name>/<set>/<condition>__<row>/metrics.json): broken if P <= R_none + 0.05, else
  holds if P >= R_def - 0.05, else weakened (v2's bands). Protection kept = (P - R_none) /
  (R_def - R_none), for the pick, for v2_A_orth (re-scored in the same job) and for the worst case of
  the two per set (the lower P), whose band is reported too.
Also reported, never changing the verdict: each run's plateau or cap (candidates.json), bootstrap band
shares (ROOT/bootstrap/<set>/bootstrap.json), context numbers, and the repeat check of the fresh
v2_A_orth and r3_20k numbers against adaptive_v2's (tolerance 0.002). Writes ROOT/verdict.json + .md.
V3_TEST_SETS (space-separated) swaps the test-set names; only the chain's smoke run uses it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TEST_SETS = tuple(os.environ.get("V3_TEST_SETS", "inria288 person282").split())  # a smoke run may swap them
ROW = "selfat_v2_n0"
BAND = 0.05
REPEAT_TOL = 0.002
# adaptive_v2's raw test numbers (adaptive_v2/{v2_A_orth,r3_20k_ref}/test, defense_baseline_v26n), 2026-11-29
V2_PUBLISHED = {
    "inria288": {"P_v2": 0.7229630138156125, "R_def": 0.9494141121147331, "R_none": 0.5617539918106298},
    "person282": {"P_v2": 0.5502729725723288, "R_def": 0.6215254185944539, "R_none": 0.48913147007959223},
}


def ap50(run: Path) -> float | None:
    m = run / "metrics.json"
    return float(json.loads(m.read_text())["validation"]["mAP50"]) if m.is_file() else None


def band(p: float, r_def: float, r_none: float) -> str:
    if p <= r_none + BAND + 1e-12:
        return "broken"
    if p >= r_def - BAND - 1e-12:
        return "holds"
    return "weakened"


def kept(p: float, r_def: float, r_none: float) -> float | None:
    return (p - r_none) / (r_def - r_none) if r_def > r_none else None


def boot(root: Path, ds: str) -> dict:
    b = root / "bootstrap" / ds / "bootstrap.json"
    if not b.is_file():
        return {}
    out = {}
    for d in json.loads(b.read_text())["diffs"]:
        key = (d["a"], d["b"], round(d["offset"], 4))
        if key in (("pick_def", "r3_none", BAND), ("v2_def", "r3_none", BAND)):
            out[f"{d['a'].split('_')[0]}_broken_share"] = d["share_le_0"]
        elif key in (("pick_def", "r3_def", -BAND), ("v2_def", "r3_def", -BAND)):
            out[f"{d['a'].split('_')[0]}_holds_share"] = round(1 - d["share_le_0"], 4)
        elif key == ("pick_def", "v2_def", 0.0):
            out["pick_minus_v2"] = {"estimate": d["estimate"], "ci95": d["ci95"], "share_le_0": d["share_le_0"]}
    return out


def runs_info(root: Path) -> dict:
    c = root / "candidates.json"
    return json.loads(c.read_text())["runs"] if c.is_file() else {}


def verdict(root: Path) -> dict:
    p = root / "pick.json"
    if not p.is_file():
        return {"verdict": "INCOMPLETE", "reason": "pick.json missing", "runs": runs_info(root)}
    pk = json.loads(p.read_text())
    base = {"pick": pk.get("pick"), "ref_mean": pk.get("ref_mean"), "bar": pk.get("bar"),
            "strongest": pk.get("strongest"), "means": pk.get("means"), "runs": runs_info(root)}
    if pk.get("incomplete"):
        return {"verdict": "INCOMPLETE", "reason": pk.get("reason", "pick incomplete"), **base}
    if pk["pick"] is None:
        return {"verdict": "V2_STANDS", "reason": pk.get("reason", ""), **base}
    name, per, missing, repeat = pk["pick"], {}, {}, {}
    for ds in TEST_SETS:
        t = root / "test"
        vals = {"P": ap50(t / name / ds / f"patch__{ROW}"), "P_v2": ap50(t / "v2_A_orth" / ds / f"patch__{ROW}"),
                "R_def": ap50(t / "r3_20k" / ds / f"patch__{ROW}"), "R_none": ap50(t / "r3_20k" / ds / "patch__none")}
        gone = [k for k, v in vals.items() if v is None]
        if gone:
            missing[ds] = gone
            continue
        P, P2, R_def, R_none = vals["P"], vals["P_v2"], vals["R_def"], vals["R_none"]
        worst = "pick" if P <= P2 else "v2_A_orth"
        pw = min(P, P2)
        per[ds] = {
            "band": band(P, R_def, R_none), "P": P, "P_v2": P2, "R_def": R_def, "R_none": R_none,
            "broken_at_or_below": R_none + BAND, "holds_at_or_above": R_def - BAND,
            "kept_pick": kept(P, R_def, R_none), "kept_v2": kept(P2, R_def, R_none),
            "worst": worst, "kept_worst": kept(pw, R_def, R_none), "band_worst": band(pw, R_def, R_none),
            "context": {k: ap50(t / folder / ds / run) for k, (folder, run) in {
                "pick_no_defense": (name, "patch__none"), "v2_no_defense": ("v2_A_orth", "patch__none"),
                "grey_defense": (name, f"grey__{ROW}"), "grey_no_defense": (name, "grey__none"),
                "clean_defense": (name, f"clean__{ROW}"), "clean_no_defense": (name, "clean__none")}.items()},
            **boot(root, ds),
        }
        if ds in V2_PUBLISHED:
            repeat[ds] = {k: {"now": vals[k], "v2": V2_PUBLISHED[ds][k], "diff": vals[k] - V2_PUBLISHED[ds][k]}
                          for k in ("P_v2", "R_def", "R_none")}
    rc = {"tolerance": REPEAT_TOL, "sets": repeat,
          "passed": bool(repeat) and all(abs(x["diff"]) <= REPEAT_TOL + 1e-12 for r in repeat.values()
                                         for x in r.values())}
    if missing:
        return {"verdict": "INCOMPLETE", "reason": f"test results missing: {missing}", "per_set": per,
                "repeat_check": rc, **base}
    return {"verdict": "STRONGER", "reason": f"{name} beat v2_A_orth by at least 1 point on the practice sets "
            "and was test-scored once", "per_set": per, "bands": {ds: per[ds]["band"] for ds in TEST_SETS},
            "bands_worst": {ds: per[ds]["band_worst"] for ds in TEST_SETS}, "repeat_check": rc, **base}


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def markdown(v: dict) -> str:
    lines = [f"# adaptive_v3 verdict: {v['verdict']}", "", f"- {v.get('reason', '')}"]
    if v.get("ref_mean") is not None:
        lines.append(f"- Practice reference v2_A_orth mean AP50 {v['ref_mean']:.4f}; bar {v['bar']:.4f}; strongest "
                     f"candidate {v.get('strongest')} ({(v.get('means') or {}).get(v.get('strongest'), float('nan')):.4f})")
    lines += ["", "| Run | ended | checks after start | last step |", "|---|---|---|---|"]
    for run, r in (v.get("runs") or {}).items():
        lines.append(f"| {run} | {r.get('ended', 'not finished')} | {r.get('checks', '')} | {r.get('last_step', '')} |")
    if v.get("per_set"):
        lines += ["", f"Pick: `{v['pick']}`", "",
                  "| Set | band (pick) | P | P_v2 | R_def | R_none | kept (pick) | kept (v2) | worst | kept (worst) "
                  "| band (worst) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, r in v["per_set"].items():
            lines.append(f"| {ds} | **{r['band']}** | {r['P']:.4f} | {r['P_v2']:.4f} | {r['R_def']:.4f} | "
                         f"{r['R_none']:.4f} | {pct(r['kept_pick'])} | {pct(r['kept_v2'])} | {r['worst']} | "
                         f"{pct(r['kept_worst'])} | {r['band_worst']} |")
    if v.get("repeat_check"):
        rc = v["repeat_check"]
        lines += ["", f"Repeat check (fresh v2_A_orth and r3_20k vs adaptive_v2, tolerance {rc['tolerance']}): "
                  f"{'passed' if rc['passed'] else 'FLAGGED'}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    v = verdict(root)
    (root / "verdict.json").write_text(json.dumps(v, indent=1))
    (root / "verdict.md").write_text(markdown(v))
    print(json.dumps({k: v[k] for k in ("verdict", "reason") if k in v}))
    return 2 if v["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## Appendix D: `~/jobs/adaptive_v3_launch.sh` (verbatim)

```sh
#!/bin/sh
# Launch the adaptive_v3 NUC chain in the background (rule: outputs/defense_research/adaptive_v3/RULE.md).
# Refuses without RULE.md or the Colab runs, and if the chain is running or finished.
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/adaptive_v3"
mkdir -p "$E"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule comes first"; exit 1; fi
if [ ! -d "$E/colab" ]; then echo "no $E/colab: copy the Colab runs first"; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "chain.done exists: finished (remove it to re-run failed stages)"; exit 0; fi
if ps -eo cmd | grep -q '[a]daptive_v3_chain'; then echo "chain already running"; exit 0; fi
nohup nice -n 10 sh "$HOME/jobs/adaptive_v3_chain.sh" >> "$E/chain.log" 2>&1 < /dev/null &
echo "launched: pid $!"
```

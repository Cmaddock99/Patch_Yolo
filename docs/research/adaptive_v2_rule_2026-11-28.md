# adaptive_v2: a universal patch trained through `selfat_v2_n0` (rule)

**Status: fixed.** Drafted 2026-11-28 10:02 PST (NUC clock), before any v2 training step. Colin OK'd the design at about 10:08 ("yes", in chat; plain summary `Reports/Adaptive Attack v2 Plan 2026-11-28.pdf`). The two new trainer options were then built test-first, and the notebook and NUC scripts were built and checked ("Built and checked before launch" below). This file was finalized at 10:37 with their commits and the verbatim settings and scripts (appendices), before the first training step. The candidates, pick, verdict and cutoff are unchanged from the draft. The git commit of this file is the proof that it came first.

## Question

How much of `selfat_v2_n0`'s protection survives an attacker who knows the whole defense and trains one universal patch through it? (Round 2 of attack → defend: `adaptive_v1` broke `sac_ft_n0`; `selfat_v2` retrained the finder and came back V2_WINS.)

**Threat scope:** white box. One universal patch, the same on every person: torso, 0.25 × person height (±15% size jitter in training). Full-body textures, scattered small patches and per-photo patches are not tested.

## The defense under attack

`selfat_v2_n0`: finder `outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth` (step 3000, sha256 `bd3d1f46b992f512…`) at threshold **0.7**. Marked pixels only (complete none), close 2 px, min area 16 px, max area 25%, no dilation, TELEA inpainting radius 7. YBT row `selfat_v2_n0` in `configs/patch_defenses_selfat_v2.yaml` (YBT `872cdca`).

The AP trainer gets it with `--defense finder --finder-ckpt <that file> --finder-threshold 0.7`; its other finder defaults are this row's settings. Training path as in v1: the patch is pasted at each photo's native size, the real defense runs on uint8 pixels, then the photo is letterboxed for YOLO26n. The backward pass is straight-through for the threshold and post-processing, with the inpainting fill treated as constant (BPDA).

## Known before this study (not v2 results)

- **Practice AP50 under `selfat_v2_n0`** (`finder_checks_v1` check A, YBT `872cdca`; INRIA / COCO, mean):

    | Patch | INRIA | COCO | Mean |
    |---|---|---|---|
    | r3_20k | 0.6911 | 0.6815 | 0.6863 |
    | `adaptive_A` | 0.6934 | 0.6762 | **0.6848** (best old patch) |
    | `adaptive_B` | 0.6950 | 0.6763 | 0.6857 |
    | `pilot_cpu` | 0.7009 | 0.6831 | 0.6920 |

    - For reference: r3_20k with no defense 0.2468 / 0.5579; clean with the defense 0.7179 / 0.7668; grey with the defense 0.6867 / 0.6190.

- **Test sets, r3_20k, no defense** (2026-11-25, `defense_baseline_v26n`): INRIA 0.5618, COCO 0.4891.
- **`finder_checks_v1`** (2026-11-28):
    - A 100-step per-photo attack on the finder under-reported: at 200 steps, found fell 43 → 36 of 48 (INRIA) and 4 → 1 of 10 (COCO).
    - The finder's blind spots are natural-looking GNAP patches on COCO (family mean 0.47 found).
    - Its clean cost is small: +0.2 / −1.7 AP50.
- **`adaptive_v1`'s Colab curve** (A, against `sac_ft_n0`): most of the gain came by step 1,500, but the best check was the last one (step 5,000, 2 points above step 4,500). The checks bounce about ±1.5 points.

## The attacks

**Common settings** (`adaptive_A`'s recipe, AP `experiments/universal_patch.py`):

- Model and data: yolo26n; train sets `inria/train514` + `coco/person_train`; validation on the full practice sets `inria/val100` + `coco/person_val150`.
- Loss and patch: `--loss boxmax`, hinge margin −1.5, TV 0.02; 300 px patch at scale 0.25; targets gt+det (conf 0.4); people under 40 px skipped.
- Same random transforms as v1: scale 0.15, position 0.05, rotation 10°, brightness 0.08, contrast 0.15, noise 0.03.
- Evasion weight 1, margin 1; seed 0.

| Name | Where | Start | Losses combined | Batch | lr | Steps (cap) | Validation |
|---|---|---|---|---|---|---|---|
| `v2_A_sum` | Colab T4 | `adaptive_A` (sha256 `768ef17a…`) | sum (as v1) | 16 | 0.002 | 6,000 | every 500 |
| `v2_G_sum` | Colab T4 | APDE `GNAP/ssd.png` (sha256 `9a570b7a…`) | sum | 16 | 0.002 | 6,000 | every 500 |
| `v2_A_orth` | Colab T4 | `adaptive_A` | orthogonal | 16 | 0.002 | 6,000 | every 500 |
| `v2_pilot_cpu` | NUC CPU | r3_20k (sha256 `1a99cdc5…`) | sum | 4 | 0.005 | 2,000 | every 400 |

- Colab runs them in this order. Every run is resumable, so a disconnect just needs Run all again. The NUC pilot runs at the same time.
- **Why these starts:**
    - `adaptive_A` is the strongest old patch against this defense.
    - GNAP/ssd is the finder's worst measured blind spot (`finder_checks_v1` B: found 0.664 INRIA / 0.276 COCO). It was chosen on practice-set finder results, not on any test-set number.
    - r3_20k is the second planned warm start, here at pilot scale only.
- **Run to a plateau** (AP `d421a58`: `--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 1 --lr-decay-factor 0.5 --min-steps 2500`; pilot `--plateau-patience 2 --min-steps 1200`):
    - A check "improves" when the gain over grey under the defense (the trainer's existing validation number) beats the best so far by at least 0.005.
    - After 3 checks in a row without improvement, and not before step 2,500, the learning rate halves once (a step-size schedule). After 3 more without improvement, the run stops.
    - Pilot: 2 checks, not before step 1,200.
    - A run that reaches its cap while still improving is reported as **not plateaued** (a limit, not a failure).
    - The schedule's state is saved with each checkpoint, so a resumed run continues it.
- **Each run keeps its own best patch** by that same check (`patch_best.png`, as in v1; a warm start must beat its own starting point).
- **Orthogonal step** (AP `4a587ca`: `--combine orthogonal`; `sum` stays the default):
    - The detection loss (plus TV) and the evasion loss get separate gradients.
    - When the two point against each other (negative dot product), each loses its component along the other: Bryniarski et al. 2022's orthogonal step, in the conflict-only form (as in PCGrad). The patch then moves on their sum.
    - `v2_A_orth` vs `v2_A_sum` is a like-for-like test of the idea: same start, same settings.

## Which attacks count

- **Cutoff:** runs that have finished (`summary.json` written) by **2026-12-03 23:59 PST** count: Drive `colab/runs/<name>/summary.json` for the Colab runs (copied to NUC `adaptive_v2/runs/<name>/` before scoring), NUC `adaptive_v2/runs/v2_pilot_cpu/summary.json` for the pilot. Each run's own `patch_best.png` is the candidate.
- **When scoring runs:** once, as soon as all four have finished, or at 2026-12-04 05:00 with whatever has finished by then.
- **Late runs:** a run that finishes later is reported on the practice sets only. It can't change the pick or add a test-set score.
- **INCOMPLETE:** if none of the four has finished by the cutoff, nothing is scored.

## Practice sets (decided now)

- **Sweep:** each counted attack goes through `defense_baseline_sweep.py` on `inria_val100` + `person_val150`, patch condition, with rows `none`, `selfat_v2_n0` (the target) and `sac_ft_n0` (transfer, reported only). Each attack gets its own folder (`adaptive_v2/<name>/practice`), and the chain refuses a different `patch.png` in a used folder.
- **Finder localization:** `patch_finder_eval.py --complete none`, with `selfat_v2_hide` at 0.3 / 0.5 / 0.7 / 0.9 (reported at 0.7) and `sac_ft` at 0.3 (transfer).

## Pick (decided now)

- **Rule:** the counted attack with the **lowest mean person AP50 under `selfat_v2_n0`** over the two practice sets wins, if that mean is at least 1 point below the best old patch's (`adaptive_A`, 0.6848; so ≤ 0.6748).
- The pick script recomputes both from the `results.json` files it reads: `finder_checks_v1/pipeline/<old>/results.json` and `adaptive_v2/<name>/practice/results.json`.
- If no v2 attack clears that bar, nothing new is test-scored. The result is then "`selfat_v2_n0` held against these adaptive attempts (practice sets)".

## Test sets (once, the pick only)

- **Sets and runs:** `inria288` + `person282`. Rows `none` + `selfat_v2_n0`, conditions patch, grey and clean.
    - The `none` grey and clean runs are copied from `defense_baseline_v26n`.
    - The `selfat_v2_n0` grey and clean runs are made once; they don't depend on the patch.
- **Non-adaptive reference:** r3_20k with `selfat_v2_n0`, in its own folder (its `none` run copied from `defense_baseline_v26n`).
- **Also:** patch-only fake people (`patch_only_fp.py`, 218 person-free COCO photos), AP50 by person size, proper / any / fully missed people (`hidden_or_split_eval.py`), paired bootstrap intervals (`bootstrap_ap.py`, 2,000 draws, seed 0), and speed per photo (each run's `metrics.json` → `runtime`).

## Verdict per test set (fixed now)

P = person AP50 with `selfat_v2_n0` under the picked patch.

R_def = the same under r3_20k, measured in the same test job. R_none = no defense under r3_20k (0.56175 INRIA / 0.48913 COCO, from the raw `metrics.json`).

| Verdict | Rule | INRIA | COCO |
|---|---|---|---|
| **broken** | P ≤ R_none + 0.05 | ≤ 0.6118 | ≤ 0.5391 |
| **holds** | P ≥ R_def − 0.05 | from R_def | from R_def |
| **weakened** | in between | | |

- Checked in that order: broken first, in case the bands overlap on a set where the defense's own non-adaptive gain is under 10 points.
- Also reported:
    - the share of protection kept: (P − R_none) / (R_def − R_none);
    - the share of bootstrap draws in each band;
    - the grey numbers for context.
- **Why not grey, as in v1:** the new finder doesn't erase grey squares. Grey with the defense (practice COCO 0.619) already sits below r3_20k with the defense (0.6815), so a grey-based "holds" line would fall below the "broken" line on COCO.

**What each verdict suggests next** (a proposal; Colin decides):

- **holds** on both sets: keep `selfat_v2_n0`, then harden YOLO26n (step 4).
- **weakened** on either: shape completion (step 3), plus a finder round that also trains against universal patches, with the v2 patches held out for checking.
- **broken** on both: shape completion as the last finder-side try, then step 4.

## Always reported

- **Practice AP50:** every candidate × row × set, with the old patches next to the new ones.
- **Attack strength against steps**, for each run:
    - the validation curve: gain under the defense, finder found, people found;
    - where it plateaued and where the learning rate halved;
    - whether it hit its cap;
    - `v2_A_orth` vs `v2_A_sum`.
- **Localization** of every candidate: found at each threshold, plus `sac_ft`'s.
- **Test sets:** the verdict, intervals, size bins, proper / any / fully missed, fake people and speed per photo. Plus the clean cost with the defense on (clean `selfat_v2_n0` − clean `none`, with its interval).
- **Bookkeeping:** the threat scope line, the round table at the top of `Results/Results Tables.md` (new column `adaptive v2`), and versions and checkpoint hashes.

## Report-only extras (can't change the pick or the verdict)

- **Size check** (practice sets): the pick at 0.15 and 0.35 × person height, patch and grey at the same size, rows `none` + `selfat_v2_n0`. If nothing was picked, the strongest counted v2 attack goes instead. Large patches were the old finder's weak spot.
- **Unseen published patches through the whole pipeline** (practice sets): the finder's four blind spots from `finder_checks_v1` B (GNAP faster_rcnn, ssd and yolov7; UPC yolov3), rows `none` + `selfat_v2_n0`, patch condition. Does a finder miss actually let damage through to YOLO26n?

## Built and checked before launch (2026-11-28)

1. **AP `4a587ca`: `universal_patch.py --combine {sum,orthogonal}`**, with tests (`combine_grads`, `backward_combined`).
    - With `--combine sum` (the default), the trainer is byte-identical to the previous version. Checked on the NUC: the same patch and history after 4 steps with the defense in the loop.
    - Orthogonal mode logs the cosine between the two gradients and how often they conflict. In a 4-step CPU smoke run they conflicted on every step (cosine −0.06).
2. **AP `d421a58`: the plateau schedule** (`PlateauSchedule` and the five flags), with tests.
    - One test replays `adaptive_A`'s real curve: it would halve the learning rate at step 4,000.
    - The state is saved in `checkpoint.pt` and `summary.json`. Smoke-checked: cut then stop with an impossible bar; a resume keeps the counter; a run resumed after its stop trains no further.
    - All 86 AP tests pass.
3. **The Colab notebook** (`experiments/make_adaptive_v2_notebook.py`, test `tests/patch_tests/test_adaptive_v2_notebook.py` pinning the settings cell to Appendix A and the arms to the table above).
    - **Inputs:** `colab/adaptive_v2/adaptive_v2_inputs.tar`, built only from committed HEADs (AP `d421a58`, YBT `872cdca`). It holds the trainer, `defense_in_loop.py`, `patch_finder.py`, `colab_manifest.py`, `yolo26n.pt`, the finder and both starting patches. Every file and set folder is pinned in `MANIFEST.json`, which the notebook verifies before any GPU time.
    - **Data:** the practice-set folders in `colab/patchsets_v2.tar` were checked against the NUC's digests on the PC; the training sets match `selfat_v2`'s manifest.
    - **Pre-flight on the NUC** with the notebook's real cells against a simulated `/content`:
        - a real SAC clone at `e00084d`; ALL INPUTS MATCH;
        - all three arms ran a few CPU steps;
        - a second Run all skipped the finished arms and resumed `v2_A_orth` at step 2.
4. **NUC scripts** (verbatim in the appendices):
    - `~/jobs/adaptive_v2_jobs.sh` (pilot, then the unseen check; launcher `adaptive_v2_jobs_launch.sh`);
    - `~/jobs/adaptive_v2_score_chain.sh` (launcher `adaptive_v2_score.sh`, which refuses a second run);
    - `~/jobs/adaptive_v2_pick.py` and `~/jobs/adaptive_v2_verdict.py`, both checked on fake results (13 cases, all pass): a strong attack, nothing clearing the bar, exactly on the bar, a tie, no results, broken / holds / weakened, overlapping bands, a missing reference, and no pick.
5. **2-image smoke runs:**
    - `--set attack.params.person_scale=0.15` reaches the patch, grey and defended runs (`resolved_config.yaml` and the applied metadata).
    - The unseen check runs. In the side-by-side, the GNAP patches sit on the torsos, and the defense paints out some of them and misses others.

## Timing (estimates)

- **Colab:** v1 took 133 min per 5,000 steps at batch 16. The orthogonal step needs a second backward pass through the finder: 1.37× slower in the CPU smoke run (3.41 vs 2.48 s/step). The three runs come to about 7–9 T4 hours, or two free-Colab sessions.
- **NUC:** the pilot takes about 4–5 h, the unseen check about 1 h, and scoring 2–3 h after the last counted run.

## Findings used / set aside

**Used:**

- **Feng et al. 2022** (`docs/notes/feng2022_ood_smoothing_semprior.md`): a separate loss against the finder plus the detector loss, run long, broke SAC. Both losses and BPDA stay, as in v1. Their 1,000-step count is replaced by the plateau rule, since universal training steps aren't comparable to per-photo PGD steps.
- **Tramèr et al. 2020, Athalye et al. 2018 and AutoAttack** (`tramer2020_adaptive_attacks.md`, `athalye2018_obfuscated_gradients.md`, `croce2020_autoattack_ensemble.md`): run until more steps stop helping; use a step-size schedule, raw logits and the worst case over several attacks; check the straight-through gradients. That gives the plateau rule with one learning-rate halving, boxmax on raw person logits, the evasion loss on raw finder logits, three starts, the pick of the strongest attack, and BPDA with the real defense in the forward pass.
- **Bryniarski et al. 2022** (`bryniarski2022_orthogonal_pgd_detection_evasion.md`): a weighted sum of "fool the model" and "evade the detector" wastes steps or fights itself. Used: the orthogonal step, as its own like-for-like arm.
- **Bayer et al. 2026** (`bayer2026_higher_order_patches.md`): a retrained defense must face fresh patches made against it, and old patches get reported next to them. Used: fresh v2 patches; old patches on the practice sets; r3_20k as the test-set reference.
- **APRICOT and Carlini & Wagner 2017** (`braunegg2020_apricot_physical_patch_dataset.md`, `carlini2017_bypassing_detection_defenses.md`), via `finder_checks_v1` B: the finder misses natural-looking patches. Used: the GNAP start.
- **SAC, Liu et al. 2022** (`liu2022_sac_segment_complete.md`): straight-through gradients through the thresholds, as in their own adaptive attack. Their self-adversarial ablation (19.8 → 41.5 COCO mAP under attack) is the context for the verdict.
- **The review's rule** (`docs/research/next_steps_2026-11-21.md`, "What the papers agree on" and §5): clean AP with the defense on, time per image, false alarms and unseen patches. All are in "Always reported" and the extras.
- **Our own `finder_checks_v1`** (2026-11-28): attacks stop short at 100 steps (hence the plateau rule); the GNAP blind spot (hence the GNAP start); the clean cost (measured again on the test sets, with intervals).

**Set aside:**

- **Bryniarski's selective step.** Both of our losses are hinges, so a goal that's already met adds no gradient; that's most of what selective buys. The orthogonal step adds something the sum can't.
- **Bryniarski's SR@N** (success at a threshold set for N% false alarms). The finder's threshold was fixed by `selfat_v2`'s rule. Found at 0.3–0.9 is reported instead.
- **Many random restarts** (AutoAttack). Three starts fit the Colab budget, and fresh random starts were weak in earlier rounds (+10 at best).
- **Mixed precision (AMP).** It would cut T4 time, but it's untested on the gradients through the finder and the inpainting.
- **Shape completion and BPDA through it** (SAC part 3). Not built yet; that's step 3.
- **Per-photo finder attacks of 200+ steps.** They're outside this round's threat model (one universal patch); `finder_checks_v1` measured them.
- **MAT's worst-case attack grid.** It belongs to hardening (step 4).

## Reused results and files

- **Old patches:** `outputs/defense_research/adaptive_v1/<name>/patch.png` and `universal_v26n/r3_20k/patches/patch_best.png`. Their practice numbers come from `finder_checks_v1/pipeline/`.
- **Test-set `none` runs:** `defense_baseline_v26n/<set>/{patch,grey,clean}__none`.

## Appendix A: the notebook's settings cell (verbatim; AP `experiments/make_adaptive_v2_notebook.py`)

```python
# ---- fixed by the rule (AP docs/research/adaptive_v2_rule_2026-11-28.md): do not edit ------------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = ('--model yolo26n --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 6000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 1 --lr-decay-factor 0.5 '
          '--min-steps 2500 '
          f'--defense finder --finder-module {C}/patch_finder.py --sac-root {C}/SegmentAndComplete '
          f'--finder-ckpt {C}/weights/selfat_v2_hide_best.pth --finder-threshold 0.7 '
          '--finder-complete none --finder-dilate 0 --finder-min-area 16 --finder-max-area-frac 0.25 '
          '--finder-close 2 --inpaint-radius 7 --evade-weight 1 --evade-margin 1')
ARMS = {  # run in this order
    'v2_A_sum': f'--init {C}/inits/adaptive_A.png --combine sum',
    'v2_G_sum': f'--init {C}/inits/GNAP_ssd.png --combine sum',
    'v2_A_orth': f'--init {C}/inits/adaptive_A.png --combine orthogonal',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

## Appendix B: `~/jobs/adaptive_v2_jobs.sh` (the pilot and the unseen check, verbatim)

```sh
#!/bin/sh
# adaptive_v2 NUC jobs (rule: outputs/defense_research/adaptive_v2/RULE.md): 1. the CPU pilot
# (candidate v2_pilot_cpu), then 2. the report-only unseen-patch check through the whole pipeline.
# Each stage writes <stage>.done with its exit code (a stage whose done-file holds 0 is skipped on a
# relaunch); jobs.done comes last, even after a failure. Launch: sh ~/jobs/adaptive_v2_jobs_launch.sh
Y="$HOME/YOLO-Bad-Triangle"
AP="$HOME/Adversarial_Patch"
ROOT="$Y/outputs/defense_research/adaptive_v2"
FINDER="$Y/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
R3="$Y/outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png"
A="$HOME/datasets/APDE/assets/patches"
mkdir -p "$ROOT/runs" "$ROOT/unseen"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$ROOT/$1.done" 2>/dev/null)" = "0" ]; }
stamp "jobs start: AP $(git -C "$AP" rev-parse --short HEAD) (modified tracked: $(git -C "$AP" status --porcelain --untracked-files=no | wc -l)), YBT $(git -C "$Y" rev-parse --short HEAD) (modified tracked: $(git -C "$Y" status --porcelain --untracked-files=no | wc -l))"
stamp "AP venv: $("$AP/.venv/bin/python" -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: finder $(sha256sum "$FINDER" | cut -c1-16), r3_20k $(sha256sum "$R3" | cut -c1-16), patch_finder.py $(sha256sum "$Y/src/lab/defenses/patch_finder.py" | cut -c1-16)"

if done0 pilot; then stamp "1. pilot skipped (done)"; else
  stamp "1. pilot v2_pilot_cpu start"
  (cd "$AP" && .venv/bin/python experiments/universal_patch.py --model yolo26n --device cpu --threads 4 --seed 0 --resume \
    --train-set "$Y/inria/train514" --train-set "$Y/coco/person_train" \
    --val-set "$Y/inria/val100" --val-set "$Y/coco/person_val150" \
    --loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 \
    --targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 \
    --rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 \
    --steps 2000 --batch-size 4 --lr 0.005 --val-every 400 --checkpoint-every 50 \
    --plateau-patience 2 --plateau-min-delta 0.005 --lr-decays 1 --lr-decay-factor 0.5 --min-steps 1200 \
    --defense finder --finder-module "$Y/src/lab/defenses/patch_finder.py" --sac-root "$HOME/third_party/SegmentAndComplete" \
    --finder-ckpt "$FINDER" --finder-threshold 0.7 --finder-complete none --finder-dilate 0 --finder-min-area 16 \
    --finder-max-area-frac 0.25 --finder-close 2 --inpaint-radius 7 --evade-weight 1 --evade-margin 1 --combine sum \
    --init "$R3" --output-dir "$ROOT/runs" --run-name v2_pilot_cpu) >> "$ROOT/pilot.log" 2>&1 < /dev/null
  echo $? > "$ROOT/pilot.done"
  stamp "1. pilot done ($(cat "$ROOT/pilot.done"))"
fi

# 2. report-only: the finder's four blind spots (finder_checks_v1 B) through YOLO26n + the defense
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SAC_FT_CHECKPOINT_PATH="$Y/outputs/defense_research/patch_finder_ft/v1_nuc/best.pth"
export SAC_FT_THRESHOLD=0.3
export SELFAT_V2_CHECKPOINT_PATH="$FINDER"
export SELFAT_V2_THRESHOLD=0.7
for pair in GNAP__faster_rcnn=GNAP/faster_rcnn.png GNAP__ssd=GNAP/ssd.png GNAP__yolov7=GNAP/yolov7.png UPC__yolov3=UPC/yolov3.png; do
  NAME="${pair%%=*}"
  E="$ROOT/unseen/$NAME"
  if done0 "unseen_$NAME"; then stamp "2. unseen $NAME skipped (done)"; continue; fi
  mkdir -p "$E"
  if [ -f "$E/patch.png" ] && ! cmp -s "$A/${pair#*=}" "$E/patch.png"; then
    stamp "2. unseen $NAME: $E/patch.png differs; refusing to mix results"; echo mismatch > "$ROOT/unseen_$NAME.done"; continue
  fi
  cp "$A/${pair#*=}" "$E/patch.png"
  stamp "2. unseen $NAME start"
  .venv/bin/python scripts/sweeps/defense_baseline_sweep.py --patch "$NAME=$E/patch.png" --model yolo26n.pt \
    --out "$E/practice" --defense-config configs/patch_defenses_selfat_v2.yaml --defenses selfat_v2_n0 \
    --conditions patch --datasets inria_val100 person_val150 > "$E/practice.log" 2>&1 < /dev/null
  echo $? > "$ROOT/unseen_$NAME.done"
  stamp "2. unseen $NAME done ($(cat "$ROOT/unseen_$NAME.done"))"
done
stamp "jobs finished"
echo finished > "$ROOT/jobs.done"
```

## Appendix C: `~/jobs/adaptive_v2_score_chain.sh` (scoring, verbatim)

```sh
#!/bin/sh
# adaptive_v2 scoring (rule: outputs/defense_research/adaptive_v2/RULE.md). Run ONCE, by
# sh ~/jobs/adaptive_v2_score.sh NAME=PNG [NAME=PNG ...], with every counted attack (the rule's table
# order). Stages: 1. per attack: practice AP50 (rows none, selfat_v2_n0, sac_ft_n0) + finder
# localization; 2. pick (~/jobs/adaptive_v2_pick.py); 3. pick only: test sets (rows none +
# selfat_v2_n0; none grey/clean copied from defense_baseline_v26n) and the r3_20k reference, fake
# people, hidden-or-split, bootstrap, verdict (~/jobs/adaptive_v2_verdict.py); 4. report-only size
# check. Every stage writes <stage>.done (exit code); score.done comes last, even after a failure.
Y="$HOME/YOLO-Bad-Triangle"
ROOT="$Y/outputs/defense_research/adaptive_v2"
BASE="$Y/outputs/defense_research/defense_baseline_v26n"
R3="$Y/outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png"
CFG=configs/patch_defenses_selfat_v2.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SAC_FT_CHECKPOINT_PATH="$Y/outputs/defense_research/patch_finder_ft/v1_nuc/best.pth"
export SAC_FT_THRESHOLD=0.3
export SELFAT_V2_CHECKPOINT_PATH="$Y/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
stamp() { echo "$(date '+%F %T') $*"; }
stamp "score start: YBT $(git rev-parse --short HEAD) (modified tracked: $(git status --porcelain --untracked-files=no | wc -l)); attacks: $*"
stamp "YBT venv: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: selfat_v2_hide $(sha256sum "$SELFAT_V2_CHECKPOINT_PATH" | cut -c1-16), sac_ft $(sha256sum "$SAC_FT_CHECKPOINT_PATH" | cut -c1-16)"

# put PNG into folder DIR as patch.png, refusing a different file already there
place() {
  if [ -f "$2/patch.png" ] && ! cmp -s "$1" "$2/patch.png"; then return 1; fi
  mkdir -p "$2" && cp "$1" "$2/patch.png"
}

NAMES=""
for pair in "$@"; do
  NAME="${pair%%=*}"
  PNG="${pair#*=}"
  E="$ROOT/$NAME"
  if ! place "$PNG" "$E"; then
    stamp "$NAME: $E/patch.png differs from $PNG; refusing to mix results"
    echo mismatch > "$E/practice.done"
    continue
  fi
  NAMES="$NAMES $NAME"
  stamp "$NAME: sha256 $(sha256sum "$E/patch.png" | cut -c1-16); practice sweep start"
  .venv/bin/python $SWEEP --patch "$NAME=$E/patch.png" --model yolo26n.pt --out "$E/practice" --defense-config $CFG \
    --defenses selfat_v2_n0 sac_ft_n0 --conditions patch --datasets inria_val100 person_val150 \
    > "$E/practice.log" 2>&1 < /dev/null
  echo $? > "$E/practice.done"
  stamp "$NAME: practice sweep done ($(cat "$E/practice.done"))"
  .venv/bin/python scripts/analysis/patch_finder_eval.py --finder selfat_v2_hide="$SELFAT_V2_CHECKPOINT_PATH" \
    --finder sac_ft="$SAC_FT_CHECKPOINT_PATH" --patch "$NAME=$E/patch.png" --set inria/val100 --set coco/person_val150 \
    --complete none --thresholds 0.3 0.5 0.7 0.9 --report-threshold 0.7 --save-examples 4 --threads 4 \
    --out "$E/localization" > "$E/localization.log" 2>&1 < /dev/null
  echo $? > "$E/localization.done"
  stamp "$NAME: localization done ($(cat "$E/localization.done"))"
done

python3 "$HOME/jobs/adaptive_v2_pick.py" "$ROOT" $NAMES > "$ROOT/pick.log" 2>&1 < /dev/null
echo $? > "$ROOT/pick.done"
PICK=$(python3 -c "import json; print(json.load(open('$ROOT/pick.json'))['pick'] or '')" 2>/dev/null)
SIZE=$(python3 -c "import json; print(json.load(open('$ROOT/pick.json'))['strongest_new'] or '')" 2>/dev/null)
stamp "pick: ${PICK:-none (no adaptive attack beat the best old patch by 1 point under selfat_v2_n0)}"

if [ -n "$PICK" ]; then
  T="$ROOT/$PICK/test"
  R="$ROOT/r3_20k_ref/test"
  for ds in inria288 person282; do
    mkdir -p "$T/$ds" "$R/$ds"
    for run in grey__none clean__none; do
      [ -d "$T/$ds/$run" ] || cp -r "$BASE/$ds/$run" "$T/$ds/$run"
      [ -d "$R/$ds/$run" ] || cp -r "$BASE/$ds/$run" "$R/$ds/$run"
    done
    [ -d "$R/$ds/patch__none" ] || cp -r "$BASE/$ds/patch__none" "$R/$ds/patch__none"
  done
  stamp "test sweep start ($PICK)"
  .venv/bin/python $SWEEP --patch "$PICK=$ROOT/$PICK/patch.png" --model yolo26n.pt --out "$T" --defense-config $CFG \
    --defenses selfat_v2_n0 > "$T.log" 2>&1 < /dev/null
  echo $? > "$ROOT/test_sweep.done"
  stamp "test sweep done ($(cat "$ROOT/test_sweep.done"))"
  # the r3_20k reference: grey/clean with the defense don't depend on the patch, so they're copied
  for ds in inria288 person282; do
    for run in grey__selfat_v2_n0 clean__selfat_v2_n0; do
      [ -d "$R/$ds/$run" ] || { [ -d "$T/$ds/$run" ] && cp -r "$T/$ds/$run" "$R/$ds/$run"; }
    done
  done
  if place "$R3" "$ROOT/r3_20k_ref"; then
    stamp "r3_20k reference start"
    .venv/bin/python $SWEEP --patch "r3_20k=$ROOT/r3_20k_ref/patch.png" --model yolo26n.pt --out "$R" \
      --defense-config $CFG --defenses selfat_v2_n0 > "$R.log" 2>&1 < /dev/null
    echo $? > "$ROOT/r3_ref.done"
  else
    echo mismatch > "$ROOT/r3_ref.done"
  fi
  stamp "r3_20k reference done ($(cat "$ROOT/r3_ref.done"))"
  .venv/bin/python scripts/patch_only_fp.py --patch "$ROOT/$PICK/patch.png" --out "$T/patch_only_fp.json" \
    --model yolo26n.pt > "$T/patch_only_fp.log" 2>&1 < /dev/null
  echo $? > "$ROOT/patch_only_fp.done"
  stamp "patch-only fake people done ($(cat "$ROOT/patch_only_fp.done"))"
  rc=0
  for ds in inria288 person282; do
    .venv/bin/python scripts/analysis/hidden_or_split_eval.py --model yolo26n.pt --out "$T/hidden_or_split_$ds.json" \
      --run "pick_none=$T/$ds/patch__none" --run "pick_def=$T/$ds/patch__selfat_v2_n0" \
      --run "r3_def=$R/$ds/patch__selfat_v2_n0" --run "grey_def=$T/$ds/grey__selfat_v2_n0" \
      > "$T/hidden_or_split_$ds.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$ROOT/hidden_or_split.done"
  stamp "hidden-or-split done ($rc)"
  rc=0
  for ds in inria288 person282; do
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$ROOT/bootstrap/$ds" --n 2000 --seed 0 \
      --run "pick_def=$T/$ds/patch__selfat_v2_n0" --run "pick_none=$T/$ds/patch__none" \
      --run "r3_def=$R/$ds/patch__selfat_v2_n0" --run "r3_none=$R/$ds/patch__none" \
      --run "grey_def=$T/$ds/grey__selfat_v2_n0" --run "grey_none=$T/$ds/grey__none" \
      --run "clean_def=$T/$ds/clean__selfat_v2_n0" --run "clean_none=$T/$ds/clean__none" \
      --diff pick_def:r3_none:0.05 --diff pick_def:r3_def:-0.05 --diff pick_def:r3_def --diff pick_def:pick_none \
      --diff clean_def:clean_none > "$ROOT/bootstrap_$ds.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$ROOT/bootstrap.done"
  stamp "bootstrap done ($rc)"
else
  echo skipped > "$ROOT/test_sweep.done"
fi
python3 "$HOME/jobs/adaptive_v2_verdict.py" "$ROOT" > "$ROOT/verdict.log" 2>&1 < /dev/null
echo $? > "$ROOT/verdict.done"
stamp "verdict: $(python3 -c "import json; v=json.load(open('$ROOT/verdict.json')); print(v.get('verdicts') or v['verdict'])" 2>&1)"

# 4. report-only size check: the pick (or the strongest counted v2 attack) at 0.15 and 0.35 x height
S="${PICK:-$SIZE}"
if [ -n "$S" ]; then
  rc=0
  for scale in 0.15 0.35; do
    tag=$(echo "$scale" | tr -d .)
    .venv/bin/python $SWEEP --patch "$S=$ROOT/$S/patch.png" --model yolo26n.pt --out "$ROOT/size/$S/s$tag" \
      --defense-config $CFG --defenses selfat_v2_n0 --conditions patch grey --datasets inria_val100 person_val150 \
      --set "attack.params.person_scale=$scale" > "$ROOT/size_$tag.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$ROOT/size.done"
  stamp "size check done ($rc)"
fi
stamp "score finished"
echo finished > "$ROOT/score.done"
```

## Appendix D: `~/jobs/adaptive_v2_pick.py` (verbatim)

```python
#!/usr/bin/env python3
"""adaptive_v2 pick (rule: outputs/defense_research/adaptive_v2/RULE.md, section "Pick").

    python3 adaptive_v2_pick.py ROOT NAME [NAME ...]

The counted attack with the lowest mean person AP50 under selfat_v2_n0 over the two practice sets
wins, if that mean is at least 1 point below the best old patch's. Old patches come from
ROOT/../finder_checks_v1/pipeline/<old>/results.json, new ones from ROOT/<name>/practice/results.json.
Ties go to the earlier NAME (the rule's table order). Writes ROOT/pick.json and prints it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
ROW = "selfat_v2_n0"
OLD = ("r3_20k", "adaptive_A", "adaptive_B", "pilot_cpu")
MARGIN = 0.01


def practice(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    d = json.loads(path.read_text())["datasets"]
    vals = {ds: (d.get(ds, {}).get(ROW) or {}).get("patch") for ds in SETS}
    return vals if all(v is not None for v in vals.values()) else None


def pick(root: Path, names: list[str]) -> dict:
    old = {n: practice(root.parent / "finder_checks_v1" / "pipeline" / n / "results.json") for n in OLD}
    missing_old = [n for n, v in old.items() if v is None]
    if missing_old:
        raise SystemExit(f"old reference results missing: {missing_old}")
    new = {n: practice(root / n / "practice" / "results.json") for n in names}
    mean = {n: round(sum(v.values()) / len(SETS), 4) for n, v in {**old, **new}.items() if v is not None}
    best_old = min(OLD, key=lambda n: (mean[n], OLD.index(n)))
    bar = round(mean[best_old] - MARGIN, 4)
    counted = [n for n in names if new[n] is not None]
    strongest = min(counted, key=lambda n: (mean[n], names.index(n))) if counted else None
    chosen = strongest if strongest is not None and mean[strongest] <= bar + 1e-9 else None
    return {
        "rule": f"lowest mean practice AP50 under {ROW}; must be <= best old patch mean - {MARGIN}",
        "old": old,
        "new": {n: v for n, v in new.items() if v is not None},
        "missing": [n for n in names if new[n] is None],
        "means": mean,
        "best_old": {"name": best_old, "mean": mean[best_old]},
        "bar": bar,
        "strongest_new": strongest,
        "pick": chosen,
    }


def main(argv: list[str]) -> int:
    root, names = Path(argv[0]), argv[1:]
    out = pick(root, names)
    (root / "pick.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## Appendix E: `~/jobs/adaptive_v2_verdict.py` (verbatim)

```python
#!/usr/bin/env python3
"""adaptive_v2 verdict (rule: outputs/defense_research/adaptive_v2/RULE.md, section "Verdict").

    python3 adaptive_v2_verdict.py ROOT [BASELINE_DIR]

Per test set, P = person AP50 with selfat_v2_n0 under the pick, R_def = the same under r3_20k
(ROOT/r3_20k_ref/test), R_none = no defense under r3_20k (BASELINE_DIR/<set>/patch__none, default
ROOT/../defense_baseline_v26n). broken if P <= R_none + 0.05, else holds if P >= R_def - 0.05, else
weakened (checked in that order). All values from the runs' raw metrics.json. Bootstrap shares come
from ROOT/bootstrap/<set>/bootstrap.json when present. Writes ROOT/verdict.json and verdict.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TEST_SETS = ("inria288", "person282")
ROW = "selfat_v2_n0"
BAND = 0.05


def ap50(run: Path) -> float | None:
    m = run / "metrics.json"
    if not m.is_file():
        return None
    return float(json.loads(m.read_text())["validation"]["mAP50"])


def shares(root: Path, ds: str) -> dict:
    b = root / "bootstrap" / ds / "bootstrap.json"
    if not b.is_file():
        return {}
    out = {}
    for d in json.loads(b.read_text())["diffs"]:
        key = (d["a"], d["b"], round(d["offset"], 4))
        if key == ("pick_def", "r3_none", BAND):
            out["broken_share"] = d["share_le_0"]
        elif key == ("pick_def", "r3_def", -BAND):
            out["holds_share"] = round(1 - d["share_le_0"], 4)
    return out


def verdict(root: Path, baseline: Path) -> dict:
    p = root / "pick.json"
    if not p.is_file():
        return {"verdict": "INCOMPLETE", "reason": "pick.json missing"}
    pk = json.loads(p.read_text())
    if pk["pick"] is None:
        return {"verdict": "HELD_PRACTICE", "pick": None, "best_old": pk["best_old"], "bar": pk["bar"],
                "strongest_new": pk["strongest_new"], "means": pk["means"],
                "reason": "no adaptive attack beat the best old patch by 1 point on the practice sets"}
    name, per = pk["pick"], {}
    for ds in TEST_SETS:
        t, r = root / name / "test" / ds, root / "r3_20k_ref" / "test" / ds
        vals = {"P": ap50(t / f"patch__{ROW}"), "R_def": ap50(r / f"patch__{ROW}"),
                "R_none": ap50(baseline / ds / "patch__none")}
        missing = [k for k, v in vals.items() if v is None]
        if missing:
            per[ds] = {"verdict": "INCOMPLETE", "missing": missing}
            continue
        P, R_def, R_none = vals["P"], vals["R_def"], vals["R_none"]
        if P <= R_none + BAND + 1e-12:
            v = "broken"
        elif P >= R_def - BAND - 1e-12:
            v = "holds"
        else:
            v = "weakened"
        gain = R_def - R_none
        per[ds] = {
            "verdict": v, "P": round(P, 4), "R_def": round(R_def, 4), "R_none": round(R_none, 4),
            "broken_at_or_below": round(R_none + BAND, 4), "holds_at_or_above": round(R_def - BAND, 4),
            "bands_overlap": R_def - BAND <= R_none + BAND,
            "share_of_protection_kept": round((P - R_none) / gain, 3) if gain > 0 else None,
            "context": {k: (round(x, 4) if x is not None else None) for k, x in {
                "pick_no_defense": ap50(t / "patch__none"), "grey_defense": ap50(t / f"grey__{ROW}"),
                "grey_no_defense": ap50(t / "grey__none"), "clean_defense": ap50(t / f"clean__{ROW}"),
                "clean_no_defense": ap50(t / "clean__none")}.items()},
            **shares(root, ds),
        }
    verdicts = {ds: per[ds]["verdict"] for ds in TEST_SETS}
    overall = "INCOMPLETE" if "INCOMPLETE" in verdicts.values() else "per set"
    return {"verdict": overall, "pick": name, "per_set": per, "verdicts": verdicts}


def markdown(v: dict) -> str:
    lines = ["# adaptive_v2 verdict", ""]
    if v.get("pick") is None:
        lines.append(f"**{v['verdict']}**: {v.get('reason', '')}")
        return "\n".join(lines) + "\n"
    lines += [f"Pick: `{v['pick']}`. Verdicts: " + ", ".join(f"{k} **{x}**" for k, x in v["verdicts"].items()), "",
              "| Set | verdict | P | R_def | R_none | broken at or below | holds at or above | kept | "
              "broken share | holds share |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, r in v["per_set"].items():
        if r["verdict"] == "INCOMPLETE":
            lines.append(f"| {ds} | INCOMPLETE (missing {', '.join(r['missing'])}) | | | | | | | | |")
            continue
        lines.append(f"| {ds} | **{r['verdict']}** | {r['P']} | {r['R_def']} | {r['R_none']} | "
                     f"{r['broken_at_or_below']} | {r['holds_at_or_above']} | {r['share_of_protection_kept']} | "
                     f"{r.get('broken_share', '')} | {r.get('holds_share', '')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    baseline = Path(argv[1]) if len(argv) > 1 else root.parent / "defense_baseline_v26n"
    v = verdict(root, baseline)
    (root / "verdict.json").write_text(json.dumps(v, indent=1))
    (root / "verdict.md").write_text(markdown(v))
    print(json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

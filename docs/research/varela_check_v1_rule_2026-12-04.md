# varela_check_v1: does Varela's training-free localiser catch the patches that beat our finder? (rule)

Fixed 2026-12-04 13:12 PST by Hermes (Claude), before the first sweep, with Colin's OK ("ok to both please", 2026-12-04 13:11, given on the review copy of this rule). Committed copy: AP `docs/research/varela_check_v1_rule_2026-12-04.md`; the git timestamp is the proof it came first. Practice sets only, no training of any model, no test sets.

## Question

adaptive_v3 came back **STRONGER** (Results Tables §W): against `v3_R_orth_s12000`, a patch trained through `selfat_v2_n0`, our finder wins back nothing (+0.2 / −0.1 test points) and finds only 23% / 11% of its copies on the practice sets. Varela 2026 Part III ("Locate and Mask"; note AP `docs/notes/varela2026_yolo26_locate_and_mask.md`) is a patch localiser for YOLO26n built on a different idea: a denoiser trained only on clean photographs flags whatever doesn't look like a photograph. It never trained on attack patches, so a patch trained to beat our finder has never seen it. This check asks:

1. Does his localiser win back AP50 against `v3_R_orth_s12000`, which our finder can't stop?
2. What does it cost on clean photos?

His paper tested only patches that *create* people; ours *hide* them. And our patches carry a smoothness penalty (TV 0.02), which may make them look more like photographs than his. So a small gain is a real possibility, and this cheap check comes before anything is built on top of it (handoff "Then" item 3; Colin picked it on 2026-12-04 together with hardening).

## The defense rows (YBT `configs/patch_defenses_varela_v1.yaml`, YBT main `3fe2565`)

The localiser is YBT's `residual_localiser` defense (`lab.defenses.residual_localiser`, YBT `3724fed`). It ports his code from github.com/dreamsudo/yolo26-purple-team-threat-map at commit `7714bb9` (MIT License):

- His denoiser class, with his released weights `weights/denoiser/run_seed42_v2/best/ema.pt` (sha256 `3d57e35d…`, 1,013,091 weights; the file his t10-t13 scripts load).
- His map (`level_map`): 8 noise levels × 25 tiles of 128 px on the 640 × 640 letterbox.
- His window search (`best_window`, stride 8).
- His flag rule: a photo is flagged if any side's best window exceeds that side's 95th percentile of clean scores. The chosen side has the largest z-score, and that window is painted grey (114).
- His two-patch step (`t13`): blank the found window in the map (set it to the map's median) and search again.

The tests check each piece against his original code in the clone: identical output.

| Row | Sides (px on the 640 frame) | Windows per photo | Thresholds | Fill |
|---|---|---|---|---|
| `none` | | | | |
| `selfat_v2_n0` | our finder, unchanged (selfat_v2_hide pick at 0.7, marked pixels only, Telea radius 7) | | | |
| `varela_p3` | 128 / 157 / 202 (his paper) | 1 (his paper) | his tuning-split null (his `results/t18_thresholds_tuning.json`) | grey (his) |
| **`varela_multi`** (main) | 64 / 90 / 128 / 157 / 202 (his t13) | up to 8 (his t13 step, repeated) | fitted on 200 clean training photos (below) | grey |
| `varela_multi_inpaint` | as `varela_multi` | up to 8 | as `varela_multi` | Telea, radius 3 (his t13 setting) |

- **Why up to 8 windows:** our photos carry a patch on every person, and his single window can't cover more than one. 8 is the region cap the defense baseline used for `blind_patch_recover` (`max_regions=8`).
- **The training-photo null:**
    - 100 photos of `inria/train514` plus 100 of `coco/person_train`, a seeded sample (`np.random.default_rng(0)`, sorted file list).
    - Built with `scripts/analysis/fit_residual_null.py` (YBT `3ff7fe1`) using his formulas: per side, the median, the population SD + 1e-9, and the 95th percentile of each photo's best one-sided window score.
    - It never sees a practice or test photo (the script refuses those folders).
    - It ran 09:46–11:37, before this rule was fixed (see "Changes from the plan"). Thresholds (95th percentile of clean scores) for sides 64 / 90 / 128 / 157 / 202 px: 0.2977 / 0.2548 / 0.2175 / 0.1923 / 0.1694. Output `null/null.json`, sha256 `fa14cb2b5f3df912bc8899f347c7e6650bfe63c28f40ac20dc0b1809b5d34639`.
- **On the full-size photo:** the map and the windows are computed on his 640 × 640 letterbox (ultralytics LetterBox, as his `prep_square`). Each flagged window is mapped back onto the full-size photo (rounded outward) and masked there, because YBT defends at native resolution and the detector letterboxes afterwards.
- **One map per photo:** all three localiser rows share one map per photo through an on-disk cache keyed by the letterboxed pixels and every map setting. The map is the slow part: 26 s per photo on the NUC CPU.

## Attacks and photos

- **The verdict is about `v3_R_orth_s12000`** (adaptive_v3's pick; NUC `outputs/defense_research/adaptive_v3/cand/v3_R_orth_s12000/patch.png`, sha256 `128842c9…`), plus clean photos for the cost.
- **Report only:**
    - `v2_A_orth` (adaptive_v2's pick, `adaptive_v2/v2_A_orth/patch.png`, `22babb4a…`);
    - `r3_20k` (the non-adaptive universal patch, `universal_v26n/r3_20k/patches/patch_best.png`, `1a99cdc5…`);
    - the same-size grey square.
- **Placement:** exactly as in adaptive_v3's practice scoring (same sweep tool and settings): one torso patch per person at 0.25 × person height, YOLO26n.
- **Practice sets:** `inria_val100` (100 photos, 189 people) and `person_val150` (150 photos, 562 people). No test set is used.

## Measures

- **W** (per practice set) = AP50(`v3_R_orth_s12000`, `varela_multi`) − AP50(`v3_R_orth_s12000`, `none`): what the localiser wins back against the pick. **W̄** = the mean of the two sets' W.
- **C** (per set) = AP50(clean, `varela_multi`) − AP50(clean, `none`): the localiser's clean cost.
- AP50 is person AP50 from each run's validation. The 95% intervals come from `scripts/analysis/bootstrap_ap.py`: a paired percentile bootstrap over photos, 2,000 draws, seed 0. It refuses a run unless the recomputed AP50 equals `metrics.json`. W and C are read at full precision from `bootstrap.json`.

## Verdict (fixed now; `~/jobs/varela_check_v1_verdict.py`, Appendix B)

| Verdict | When |
|---|---|
| **STOP** | W̄ < +0.050 (5 AP50 points) |
| **STOP** | W̄ ≥ +0.050, but W's 95% interval reaches 0 or below on both sets |
| **TOO_COSTLY** | W̄ ≥ +0.050 with W's interval above 0 on at least one set, but C < −0.020 on either set |
| **GO** | W̄ ≥ +0.050, W's interval above 0 on at least one set, and C ≥ −0.020 on both sets |
| INCOMPLETE | a needed bootstrap number is missing (exit code 2; fix and re-run the chain, nothing else) |

Why these bars:

- **5 points:** our finder wins back +1.7 / −1.5 points against this patch on the practice sets (adaptive_v3's practice sweep). A second finder has to do clearly better than that to be worth a stacked defense and a Colab attack through it. The checkpoint-to-checkpoint swing on these sets is about ±1.5 points. The patch does about 36 points of damage on INRIA practice and 18 on COCO (clean 0.716 / 0.784 vs 0.359 / 0.603, no defense), so 5 points is 14–28% of it.
- **−2 points clean** (point estimate, per set): our finder already costs −1.7 on COCO practice (finder_checks_v1). His paper reports 4.8% of clean frames flagged and under 1 detection in 100 lost. A localiser that blanks people on clean photos fails here.

**What each verdict leads to** (a proposal; Colin decides; each needs its own rule):

- **GO:** a stacked defense (our finder's mask ∪ his windows, with and without his ingest resample), then an adaptive attack through all of it with EOT over the resample. His paper never ran that, and never on hiding patches. A GO here is never reported as robustness: it's a non-adaptive result.
- **STOP:** his localiser adds nothing against hiding patches built for our pipeline. No stacked defense; the defense work continues with hardening (fortify_v1).
- **TOO_COSTLY:** as STOP. The write-up says where the cost comes from (flag rate and erased area on clean photos).

## Always reported (can't change the verdict)

- AP50 for every attack × row × set (the sweeps' `results.json`), the grey square included, so "does the patch still beat a grey square with the defense on?" reads straight off the table; plus recall and AP50 by person size (`size_bins.json`).
- **Patches erased** (`scripts/analysis/erase_overlap_eval.py`), for every row and every attack, and for the grey square. A patch is "found" when at least half of its visible pixels were changed, the same rule as `patch_finder_eval.py`. Reported: the share of patched photos changed (for the localiser, its flag rate on them), the share found, coverage, area changed outside the patches, and the found share by patch side (<32, 32–95, ≥96 px).
- **Clean photos:** the share of photos each row changes (for the localiser, its flag rate) and the mean area changed.
- **Comparisons, all report only:**
    - his published version vs the multi-window one (`varela_p3` vs `varela_multi`);
    - grey vs inpaint fill (`varela_multi` vs `varela_multi_inpaint`; his fabrication result favoured grey);
    - his localiser vs our finder on the same photos.
- **The training-photo null** (thresholds per side) next to his tuning-split null.
- **Speed:** the map's time per photo on the NUC CPU (header and `null.json`). The window search and masking are cheap.
- **Repeat check:** `none` and `selfat_v2_n0` AP50 against adaptive_v3's practice sweep and completion_check_v1's numbers (tolerance 0.002; 16 numbers). A failure doesn't change the verdict, but the write-up explains it before anything else.
- **Threat scope:** one torso patch per person at 0.25 × height. Full-body textures and scattered small patches are untested.

## Order and timing (estimates, NUC CPU)

1. Null: done before the rule (09:46–11:37, 200 photos; it shared the CPU with the smoke run, the test suites and the hardening data build).
2. Sweeps:
    - `v3_R_orth_s12000` with patch, grey and clean: 750 maps, about 5.5 h. Everything the verdict needs is in this sweep.
    - Then `v2_A_orth` and `r3_20k` with patch: 250 maps each, about 1.8 h each.
3. Overlap (minutes), bootstrap (about 10 min), verdict.

Total: about 9.5 h after the null.

## Built and checked before launch

- **YBT main** (the chain runs from main at `995a9d7`, logging the commit and any modified files at its start; nothing is committed to YBT while it runs):
    - `3724fed`: the defense, with tests against his original code in the clone: denoiser outputs, map, window search and the t13 step all identical; letterbox placement equal to ultralytics'.
    - `3ff7fe1`: the null fit and the overlap tool, with tests. `bcaa669`: the overlap tool also reports the share of patched photos each row changed.
    - `3fe2565`: the config.
    - `538ee99`: an optional `--model` for `bootstrap_ap.py`, off unless passed (this chain doesn't pass it). `286ea5a`, `995a9d7`: the hardening module (`lab.fortify`), which this chain doesn't use.
    - Full suite at `995a9d7`: 689 passed. mypy (the pre-commit hook) clean.
- **Verdict:** fake-result test `~/jobs/test_varela_check_v1_verdict.py`, 13 checks passed:
    - every branch, both boundaries (W̄ exactly +5.0 and C exactly −2.0 pass);
    - a missing set or diff gives INCOMPLETE;
    - an empty repeat check reads "not run", not "passed";
    - a repeat failure shows without changing the verdict.
- **Smoke run** of the whole chain (`VC_OUT=/tmp/vc_smoke VC_SMOKE=1`, 2 photos per set, 4 + 4 null photos), 09:47–10:41: every stage exited 0 (null, three sweeps, overlap, bootstrap, verdict). On 2 photos per set the verdict read STOP with every number +0.0, as 2 photos would give, and the repeat check FAILED, as it must on 2 photos. Signs that the rows work: on `r3_20k` photos `varela_multi` changed every INRIA photo and found 6 of 9 patches, while `varela_p3` found 1. On the `v2_A_orth` and `v3_R_orth_s12000` photos and on clean photos, the localiser rows changed nothing. With 2 photos per set that is a hint, not a result.

## Findings used / set aside

- **Used**
    - **Varela 2026 Part III** (`varela2026_yolo26_locate_and_mask.md`): the method itself. His map, sides, flag rule, grey fill and tuning thresholds are in `varela_p3`. His two-patch step, repeated, is in `varela_multi`. His grey-beats-inpaint result is checked as `varela_multi_inpaint`.
    - **Tramèr 2020** (`tramer2020_adaptive_attacks.md`) and **Athalye 2018** (`athalye2018_obfuscated_gradients.md`): a non-adaptive check can rule a defense out, never in. So GO only leads to an adaptive attack (with EOT over any random step), and is never reported as robustness.
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): a new defense should face the old patches, including ones adapted to earlier defenses (here `v2_A_orth`, `v3_R_orth_s12000`). A fresh patch trained against it comes after GO.
- **Set aside**
    - **His ingest resample** (random scale 0.85–1.15, shift ≤ 12 px, JPEG q90). It mainly removes small bounded noise fields, and it belongs in the stacked defense (the GO stage), where an attack must use EOT over it.
    - **His crop classifier.** It targets patches cut from real photographs, which ours aren't, and in his paper it misses universal patches entirely.
    - **Feng 2022** (`feng2022_ood_smoothing_semprior.md`, the two-loss attack on a finder): for the GO stage's attack.

## Changes from the plan (the plan Colin saw: `Reports/Plan - Varela Check and Hardening 2026-12-04.pdf`)

1. **Added the interval condition** (W's 95% interval above 0 on at least one set), as in completion_check_v1, so a 5-point mean that's mostly noise on one set can't pass.
2. **The training-photo null ran before this rule was fixed** (09:46–11:37, YBT `3fe2565`), with the settings in the plan (100 + 100 training photos, seed 0, his five t13 sides). It touches no practice or test photo, and this rule fixes how it's used. Running it early saved about 1.5 hours of the overnight run.

## Files

- Study folder: NUC `outputs/defense_research/varela_check_v1/`
    - `RULE.md` (this file), `chain.log`, `null/`, `map_cache/`, `sweeps/<attack>/`, `overlap/`, `bootstrap/`, `verdict.{json,md,log}`.
- Jobs: `~/jobs/varela_check_v1_{chain.sh,launch.sh,verdict.py}`, test `~/jobs/test_varela_check_v1_verdict.py`.
- His code and weights: NUC `~/third_party/yolo26-purple-team-threat-map` (commit `7714bb9`, MIT). The lab copies only the denoiser class (with his notice); the tests import his original from the clone.

## Appendix A: `~/jobs/varela_check_v1_chain.sh` (sha256 `5b0e00f24093a51f657ad70b9b02254abd5d33c1788d2053c620fa4e5e722fd6`)

```sh
#!/bin/sh
# varela_check_v1 on the NUC (rule: outputs/defense_research/varela_check_v1/RULE.md). Practice sets only: no
# test photo is touched. Launch: sh ~/jobs/varela_check_v1_launch.sh
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a
# relaunch; chain.done comes last, even after a failure):
#   0. header: versions, hashes
#   1. null: scripts/analysis/fit_residual_null.py on 100 inria/train514 + 100 coco/person_train photos
#      (sample seed 0), sides 64/90/128/157/202 -> $E/null/null.json (training photos only)
#   2. sweeps (configs/patch_defenses_varela_v1.yaml; rows none, selfat_v2_n0, varela_p3, varela_multi,
#      varela_multi_inpaint; inria_val100 + person_val150): v3_R_orth_s12000 with patch, grey and clean
#      first (everything the verdict needs), then v2_A_orth and r3_20k with patch
#   3. overlap: scripts/analysis/erase_overlap_eval.py per attack and set (+ grey squares, clean photos)
#   4. bootstrap: scripts/analysis/bootstrap_ap.py per set: the pick under varela_multi vs none, and clean
#      photos under varela_multi vs none
#   5. verdict (~/jobs/varela_check_v1_verdict.py)
# VC_STAGE=null runs the header and stage 1 only (no chain.done).
# Smoke mode: VC_OUT=/tmp/x VC_SMOKE=1 (2 photos per set, 4 + 4 null photos, MLflow to a /tmp file store).
Y="$HOME/YOLO-Bad-Triangle"
E="${VC_OUT:-$Y/outputs/defense_research/varela_check_v1}"
DR="$Y/outputs/defense_research"
V3="$DR/adaptive_v3/cand/v3_R_orth_s12000/patch.png"
V2="$DR/adaptive_v2/v2_A_orth/patch.png"
R3="$DR/universal_v26n/r3_20k/patches/patch_best.png"
VROOT="$HOME/third_party/yolo26-purple-team-threat-map"
CFG=configs/patch_defenses_varela_v1.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
ROWS="selfat_v2_n0 varela_p3 varela_multi varela_multi_inpaint"
SETS="inria_val100 person_val150"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS=4
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SELFAT_V2_CHECKPOINT_PATH="$DR/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
export VARELA_DENOISER_PATH="$VROOT/weights/denoiser/run_seed42_v2/best/ema.pt"
export VARELA_NULL_PATH="$E/null/null.json"
export VARELA_MAP_CACHE="$E/map_cache"
NNULL=100
SMOKE=""
if [ -n "${VC_SMOKE:-}" ]; then
  NNULL=4
  SMOKE="--set runner.max_images=2"
  export MLFLOW_TRACKING_URI="file:///tmp/vc_smoke_mlruns"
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
stamp "chain start${VC_STAGE:+ (stage $VC_STAGE only)}: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${VC_SMOKE:+ (SMOKE)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy, cv2; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)' 2>&1)"
stamp "varela clone $(git -C "$VROOT" rev-parse --short HEAD 2>&1), denoiser $(sha "$VARELA_DENOISER_PATH"); finder selfat_v2_hide $(sha "$SELFAT_V2_CHECKPOINT_PATH") at $SELFAT_V2_THRESHOLD; config $(sha "$CFG")"
stamp "patches: v3_R_orth_s12000 $(sha "$V3"), v2_A_orth $(sha "$V2"), r3_20k $(sha "$R3"); verdict script $(sha "$HOME/jobs/varela_check_v1_verdict.py")"

# ---- 1. per-side null on clean training photos
if done0 null; then stamp "null skipped (done)"; else
  mkdir -p "$E/null"
  stamp "null start ($NNULL + $NNULL training photos)"
  .venv/bin/python scripts/analysis/fit_residual_null.py --images inria/train514/images --images coco/person_train/images \
    --n-per-folder $NNULL --sample-seed 0 --weights "$VARELA_DENOISER_PATH" --sides 64,90,128,157,202 \
    --cache-dir "$VARELA_MAP_CACHE" --out "$E/null/null.json" > "$E/null.log" 2>&1 < /dev/null
  echo $? > "$E/null.done"
  stamp "null done ($(cat "$E/null.done")): $(python3 -c "import json; d=json.load(open('$E/null/null.json')); print('thr95', {k: round(v['thr95'], 4) for k, v in d['null_per_side'].items()}, d['n_images'], 'photos')" 2>&1)"
fi
stamp "null.json $(sha "$E/null/null.json" 2>/dev/null)"
if [ "${VC_STAGE:-}" = null ]; then stamp "stage null only: stopping here"; exit 0; fi

# ---- 2. practice sweeps: the pick (with grey and clean) first, then the two references
for spec in "v3_R_orth_s12000|$V3|patch grey clean" "v2_A_orth|$V2|patch" "r3_20k|$R3|patch"; do
  NAME=${spec%%|*}; rest=${spec#*|}; PNG=${rest%%|*}; CONDS=${rest#*|}
  S="$E/sweeps/$NAME"
  if done0 "sweep_$NAME"; then stamp "sweep $NAME skipped (done)"; continue; fi
  if ! place "$PNG" "$S"; then stamp "sweep $NAME: $S/patch.png differs from $PNG; refusing to mix results"; echo mismatch > "$E/sweep_$NAME.done"; continue; fi
  stamp "sweep $NAME start ($CONDS; sha256 $(sha "$S/patch.png"))"
  .venv/bin/python $SWEEP --patch "$NAME=$S/patch.png" --model yolo26n.pt --out "$S" --defense-config $CFG \
    --defenses $ROWS --conditions $CONDS --datasets $SETS $SMOKE > "$S.log" 2>&1 < /dev/null
  echo $? > "$E/sweep_$NAME.done"
  stamp "sweep $NAME done ($(cat "$E/sweep_$NAME.done")); maps cached: $(find "$VARELA_MAP_CACHE" -name '*.npy' | wc -l)"
done

# ---- 3. how much of each patch every row erased (report only)
if done0 overlap; then stamp "overlap skipped (done)"; else
  mkdir -p "$E/overlap"
  rc=0
  for NAME in v3_R_orth_s12000 v2_A_orth r3_20k grey; do
    for s in $SETS; do
      if [ "$NAME" = grey ]; then D="$E/sweeps/v3_R_orth_s12000/$s"; P="$D/grey__none"; C=grey; else D="$E/sweeps/$NAME/$s"; P="$D/patch__none"; C=patch; fi
      ARGS=""
      for row in $ROWS; do ARGS="$ARGS --defended $row=$D/${C}__$row"; done
      if [ "$NAME" = v3_R_orth_s12000 ]; then
        ARGS="$ARGS --clean $D/clean__none"
        for row in $ROWS; do ARGS="$ARGS --clean-defended $row=$D/clean__$row"; done
      fi
      .venv/bin/python scripts/analysis/erase_overlap_eval.py --patched "$P" $ARGS --out "$E/overlap/$NAME/$s" \
        > "$E/overlap/${NAME}_$s.log" 2>&1 < /dev/null || rc=$?
    done
  done
  echo $rc > "$E/overlap.done"
  stamp "overlap done ($rc)"
fi

# ---- 4. error bars for the two numbers the verdict reads
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  stamp "bootstrap start"
  rc=0
  for s in $SETS; do
    D="$E/sweeps/v3_R_orth_s12000/$s"
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/bootstrap/$s" --n 2000 --seed 0 \
      --run "pick_main=$D/patch__varela_multi" --run "pick_none=$D/patch__none" \
      --run "clean_main=$D/clean__varela_multi" --run "clean_none=$D/clean__none" \
      --diff pick_main:pick_none --diff clean_main:clean_none > "$E/bootstrap_$s.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$E/bootstrap.done"
  stamp "bootstrap done ($rc)"
fi

# ---- 5. verdict
python3 "$HOME/jobs/varela_check_v1_verdict.py" "$E" > "$E/verdict.log" 2>&1 < /dev/null
echo $? > "$E/verdict.done"
stamp "verdict ($(cat "$E/verdict.done")): $(head -1 "$E/verdict.log")"
stamp "chain end"
echo 0 > "$E/chain.done"
```

## Appendix B: `~/jobs/varela_check_v1_verdict.py` (sha256 `2067a7ffc2c071b037305cf740643579fd3a613cdf2018fa90e03eb331dfc85f`)

```python
#!/usr/bin/env python3
"""varela_check_v1 verdict (rule: outputs/defense_research/varela_check_v1/RULE.md, fixed before the first
sweep). Reads the study folder's bootstrap/<set>/bootstrap.json (bootstrap_ap.py: the pick under the main
row vs no defense, and clean photos under the main row vs no defense) and decides GO / STOP / TOO_COSTLY.
Everything else is report only: every row's AP50 per attack (sweeps/<attack>/results.json), the share of
patches each row erased (overlap/<attack>/<set>/results.json), and a repeat check of selfat_v2_n0 and none
against adaptive_v3's practice numbers. Usage: python varela_check_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PICK = "v3_R_orth_s12000"  # adaptive_v3's pick: the patch our finder can't stop
MAIN = "varela_multi"  # the row the verdict is about
ROWS = ("none", "selfat_v2_n0", "varela_p3", "varela_multi", "varela_multi_inpaint")
ATTACKS = ("v3_R_orth_s12000", "v2_A_orth", "r3_20k")
GO_GAIN = 0.050  # practice mean of AP50(main) - AP50(none) against the pick
CLEAN_LIMIT = -0.020  # AP50(main) - AP50(none) on clean photos, each set
REPEAT_TOL = 0.002
# practice AP50 before this study (adaptive_v3/cand/*/practice/results.json; completion_check_v1's REPEAT):
# (attack, condition, row) -> (inria_val100, person_val150)
REPEAT = {
    ("v3_R_orth_s12000", "patch", "none"): (0.3586, 0.6032),
    ("v3_R_orth_s12000", "patch", "selfat_v2_n0"): (0.3757, 0.5880),
    ("v2_A_orth", "patch", "none"): (0.3409, 0.6001),
    ("v2_A_orth", "patch", "selfat_v2_n0"): (0.4243, 0.5998),
    ("r3_20k", "patch", "selfat_v2_n0"): (0.6911, 0.6815),
    ("v3_R_orth_s12000", "grey", "selfat_v2_n0"): (0.6867, 0.6190),
    ("v3_R_orth_s12000", "clean", "selfat_v2_n0"): (0.7179, 0.7668),
    ("v3_R_orth_s12000", "clean", "none"): (0.7159, 0.7836),
}


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def _diffs(boot):
    return {(d["a"], d["b"]): {"estimate": d["estimate"], "ci95": d["ci95"]} for d in boot.get("diffs", [])}


def decide(gain, clean):
    """gain, clean: {set: {"estimate": x, "ci95": [lo, hi]}}: the pick's main - none, clean main - none."""
    mean = sum(gain[s]["estimate"] for s in SETS) / len(SETS)
    if mean < GO_GAIN:
        return "STOP", [
            f"{MAIN} wins back {100 * mean:+.1f} AP50 points against {PICK} (practice mean), "
            f"under the +{100 * GO_GAIN:.1f}-point bar"
        ]
    above = [s for s in SETS if gain[s]["ci95"][0] > 0]
    if not above:
        return "STOP", [
            f"the practice mean ({100 * mean:+.1f} points) clears the bar, but the 95% interval includes 0 on both sets"
        ]
    costly = [s for s in SETS if clean[s]["estimate"] < CLEAN_LIMIT]
    if costly:
        worst = ", ".join(f"{s} {100 * clean[s]['estimate']:+.1f}" for s in costly)
        return "TOO_COSTLY", [
            f"{MAIN} wins back {100 * mean:+.1f} points against {PICK}, but costs more than "
            f"{-100 * CLEAN_LIMIT:.1f} points on clean photos ({worst})"
        ]
    return "GO", [
        f"{MAIN} wins back {100 * mean:+.1f} points against {PICK} (practice mean; interval above 0 on "
        f"{', '.join(above)}), at a clean cost no worse than {100 * CLEAN_LIMIT:+.1f} points on each set"
    ]


def build(E):
    E = Path(E)
    out = {"study": "varela_check_v1", "pick": PICK, "main_row": MAIN, "verdict": None, "reasons": [],
           "rule": {"go_gain": GO_GAIN, "clean_limit": CLEAN_LIMIT, "repeat_tol": REPEAT_TOL, "sets": list(SETS)},
           "pick_gain": {}, "clean_cost": {}, "missing": [],
           "report": {"ap50": {}, "overlap": {}, "grey_overlap": {}, "clean_changed": {}},
           "repeat": {"ok": None, "checks": []}}
    boots = {s: _load(E / "bootstrap" / s / "bootstrap.json") for s in SETS}
    for s in SETS:
        if boots[s] is None:
            out["missing"].append(f"bootstrap/{s}/bootstrap.json")
            continue
        d = _diffs(boots[s])
        for key, slot in ((("pick_main", "pick_none"), "pick_gain"), (("clean_main", "clean_none"), "clean_cost")):
            if key in d:
                out[slot][s] = d[key]
            else:
                out["missing"].append(f"bootstrap/{s}: diff {key[0]}:{key[1]}")
    # report only
    results = {a: _load(E / "sweeps" / a / "results.json") for a in ATTACKS}
    for attack in ATTACKS:
        r = results[attack]
        for s in SETS:
            rows = r["datasets"].get(s, {}) if r else {}
            for cond in ("patch", "grey", "clean"):
                vals = {row: rows.get(row, {}).get(cond) for row in ROWS}
                if any(v is not None for v in vals.values()):
                    label = attack if cond == "patch" else cond
                    out["report"]["ap50"].setdefault(label, {})[s] = vals
            ov = _load(E / "overlap" / attack / s / "results.json")
            if ov:
                out["report"]["overlap"].setdefault(attack, {})[s] = ov["rows"]
                if ov.get("clean"):
                    out["report"]["clean_changed"][s] = ov["clean"]
    for s in SETS:
        ov = _load(E / "overlap" / "grey" / s / "results.json")
        if ov:
            out["report"]["grey_overlap"][s] = ov["rows"]
    for (attack, cond, row), before in REPEAT.items():
        r = results.get(attack)
        for s, ref in zip(SETS, before, strict=True):
            now = r["datasets"].get(s, {}).get(row, {}).get(cond) if r else None
            if now is not None:
                out["repeat"]["checks"].append({"attack": attack, "condition": cond, "row": row, "set": s,
                                                "before": ref, "now": now, "diff": round(now - ref, 4),
                                                "ok": abs(now - ref) <= REPEAT_TOL})
    checks = out["repeat"]["checks"]
    out["repeat"]["ok"] = bool(checks) and all(c["ok"] for c in checks) if checks else None
    if out["missing"]:
        out["verdict"], out["reasons"] = "INCOMPLETE", ["missing: " + "; ".join(out["missing"])]
        return out
    out["verdict"], out["reasons"] = decide(out["pick_gain"], out["clean_cost"])
    out["pick_gain"]["mean"] = sum(out["pick_gain"][s]["estimate"] for s in SETS) / len(SETS)
    return out


def _pts(x):
    return f"{100 * x:+.1f}"


def _ci(c):
    return f"({100 * c[0]:+.1f}, {100 * c[1]:+.1f})"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def to_md(v):
    L = [f"# varela_check_v1 verdict: {v['verdict']}", ""]
    L += [f"- {r}" for r in v["reasons"]]
    L += ["", f"Rule (fixed before the first sweep): GO needs the practice mean of AP50({MAIN}) - AP50(none) against "
          f"{PICK} to be at least +{100 * GO_GAIN:.1f} points with its 95% interval above 0 on at least one set, and "
          f"{MAIN}'s clean cost (AP50({MAIN}) - AP50(none) on clean photos) no worse than {100 * CLEAN_LIMIT:+.1f} "
          "points on each set; below the bar, or an interval spanning 0 on both sets: STOP; bar met but too costly: "
          "TOO_COSTLY. Points = AP50 x 100. Practice sets only. Non-adaptive: no patch here was trained against "
          "this localiser.", ""]
    if v["verdict"] != "INCOMPLETE":
        L += [f"| Set | won back vs {PICK} ({MAIN} - none) | 95% interval | clean cost ({MAIN} - none) | 95% interval |",
              "|---|---|---|---|---|"]
        for s in SETS:
            g, c = v["pick_gain"][s], v["clean_cost"][s]
            L.append(f"| {s} | {_pts(g['estimate'])} | {_ci(g['ci95'])} | {_pts(c['estimate'])} | {_ci(c['ci95'])} |")
        L += [f"| practice mean | {_pts(v['pick_gain']['mean'])} | | | |", ""]
    L += ["## AP50 per defense row (report only)", "",
          "| Attack | Set | " + " | ".join(ROWS) + " |", "|---|---|" + "---|" * len(ROWS)]
    for attack, per in v["report"]["ap50"].items():
        for s, vals in per.items():
            L.append(f"| {attack} | {s} | " + " | ".join(_ap(vals[r]) for r in ROWS) + " |")
    L += ["", "## Patches erased (found = at least half of a patch's visible pixels changed; report only)", "",
          "| Attack | Set | Row | photos changed | patches | found | coverage | found <32 / 32-95 / >=96 px |",
          "|---|---|---|---|---|---|---|---|"]
    for attack, per in [*v["report"]["overlap"].items(), *[("grey", v["report"]["grey_overlap"])]]:
        for s, rows in per.items():
            for row, o in rows.items():
                bins = " / ".join(str(o["by_size"][b]["found"]) for b in ("lt32", "32to95", "ge96"))
                L.append(f"| {attack} | {s} | {row} | {o.get('photos_changed')} | {o['patches']} | {o['found']} | "
                         f"{o['coverage']} | {bins} |")
    if v["report"]["clean_changed"]:
        L += ["", "| Clean photos | Row | share of photos changed | mean area changed |", "|---|---|---|---|"]
        for s, rows in v["report"]["clean_changed"].items():
            for row, c in rows.items():
                L.append(f"| {s} | {row} | {c['any_marked']} | {c['marked_area']} |")
    rep = v["repeat"]
    bad = [c for c in rep["checks"] if not c["ok"]]
    L += ["", f"Repeat check (none and selfat_v2_n0 now vs adaptive_v3 / completion_check_v1, tolerance {REPEAT_TOL}): "
          + ("not run" if rep["ok"] is None else "passed" if rep["ok"] else "FAILED") + f" ({len(rep['checks'])} numbers)"]
    L += [f"- {c['attack']} {c['condition']} {c['row']} {c['set']}: before {c['before']}, now {c['now']}" for c in bad]
    return "\n".join(L) + "\n"


def main(argv):
    E = Path(argv[1])
    v = build(E)
    (E / "verdict.json").write_text(json.dumps(v, indent=2) + "\n")
    (E / "verdict.md").write_text(to_md(v))
    print(f"verdict: {v['verdict']}")
    for r in v["reasons"]:
        print(f"  {r}")
    return 2 if v["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
```

## Appendix C: `~/jobs/varela_check_v1_launch.sh` (sha256 `1da8360b08749811f4c17eefe3803fa69067b08b97bab3dd3a27377d0e5fd4cd`)

```sh
#!/bin/sh
# Launch the varela_check_v1 NUC chain in the background (rule: outputs/defense_research/varela_check_v1/RULE.md).
# Refuses without RULE.md, and if the chain is running or finished. VC_STAGE=null (training-photo null only)
# may run before the rule: it touches no practice or test photo.
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/varela_check_v1"
mkdir -p "$E"
if ps -eo cmd | grep -q '[v]arela_check_v1_chain'; then echo "chain already running"; exit 0; fi
if [ "${VC_STAGE:-}" = null ]; then
  nohup nice -n 10 env VC_STAGE=null sh "$HOME/jobs/varela_check_v1_chain.sh" >> "$E/null_stage.log" 2>&1 < /dev/null &
  echo "launched null stage: pid $!"
  exit 0
fi
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule comes first"; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "chain.done exists: finished (remove it to re-run failed stages)"; exit 0; fi
nohup nice -n 10 sh "$HOME/jobs/varela_check_v1_chain.sh" >> "$E/chain.log" 2>&1 < /dev/null &
echo "launched: pid $!"
```

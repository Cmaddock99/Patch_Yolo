# completion_check_v1: does square completion add protection against adaptive_v2's patches? (rule)

Fixed 2026-11-29 22:21 PST by Hermes (Claude) with Colin's OK ("yes please", 2026-11-29 evening, to "write the rule for step 1 and start it on the NUC"), before the first full run. Committed copy: AP `docs/research/completion_check_v1_rule_2026-11-29.md`; the git timestamp is the proof it came first. Practice sets only, no training, no test sets.

## Question

adaptive_v2 came back **weakened** (Results Tables §S): against `v2_A_orth`, a patch trained through `selfat_v2_n0`, the finder keeps 42% / 46% of its protection, and it finds only 35% / 15% of that patch's copies (`--complete none`), none of the large INRIA ones. Shape completion (SAC's part 3; built 2026-11-28, merged 2026-11-29) is now in the code but unused. Before paying for an adaptive attack through it on Colab, this check asks two things:

1. Does completion win back AP50 against adaptive_v2's patches, which never saw it?
2. What does it cost on clean photos?

Completion only grows what the finder marks, so a small gain is the expected result. That's why this cheap check comes first (adaptive_v2's rule, "weakened" row: shape completion, cheapest first).

## The defense rows (YBT `configs/patch_defenses_selfat_v2_sc.yaml`, YBT main `cc6c640`)

- `none`: no defense (the sweep always adds it).
- `selfat_v2_n0`: adaptive_v2's target, unchanged. selfat_v2's winning finder (`outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth`, step 3000, sha256 `bd3d1f46…`) at threshold 0.7. It erases only the marked pixels (complete none, 2 px close, min area 16 px, max area 25%, no dilation), then Telea inpainting, radius 7.
- `selfat_v2_sq`: the same finder and settings plus SAC's robust square completion (YBT `13d6c1d`, `3c0f129`, `2e4ffc7`, merge `01219b8`). Each marked region also gets every square, from 16 px up with sides about 10% apart, within SAC's tolerance (0.9, times 0.7 per step, up to 15 steps), unioned with its marks. A region whose completed area would pass the 25% cap keeps just its marks.

## Attacks and photos

- **Core (the verdict reads only these):** clean photos, and adaptive_v2's four patches (NUC `outputs/defense_research/adaptive_v2/<name>/patch.png`): `v2_A_orth` (adaptive_v2's pick; the verdict is about it), `v2_A_sum`, `v2_G_sum`, `v2_pilot_cpu`. All four were trained through `selfat_v2_n0`, so they're adaptive to the finder but have never seen the completion.
- **Report only:** `r3_20k` (the non-adaptive universal patch), the same-size grey square, and `adaptive_A` (adaptive_v1's pick, trained through `sac_ft_n0`).
- **Placement:** exactly as in adaptive_v2's practice scoring and finder_checks_v1 (same sweep tool and settings): one torso patch per person at 0.25 × person height, YOLO26n.
- **Practice sets:** `inria_val100` (100 photos, 189 people) and `person_val150` (150 photos, 562 people). No test set is used (`--datasets inria_val100 person_val150`; `patch_finder_eval.py` refuses test sets by default).
- **Every run is fresh** (YBT `cc6c640`), so sq and n0 pair image by image in the bootstrap. Runs from before the image-name fix (`b633db2`) can't pair with new ones.

## Measures

- **W** (per practice set) = AP50(`v2_A_orth`, sq) − AP50(`v2_A_orth`, n0): what completion wins back against the pick. **W̄** = the mean of the two sets' W (the same equal-weight practice mean as adaptive_v2's pick).
- **C** (per set) = AP50(clean, sq) − AP50(clean, n0): completion's own clean cost.
- Person AP50 from each run's validation. 95% intervals come from `scripts/analysis/bootstrap_ap.py`: a paired percentile bootstrap over photos, 2,000 draws, seed 0. It refuses a run unless the recomputed AP50 equals `metrics.json`. W and C are read at full precision from `bootstrap.json`, not from rounded tables.

## Verdict (fixed now; `~/jobs/completion_check_v1_verdict.py`, Appendix B)

| Verdict | When |
|---|---|
| **STOP** | W̄ < +0.030 (3 AP50 points) |
| **STOP** | W̄ ≥ +0.030, but the 95% interval of W reaches 0 or below on both sets |
| **TOO_COSTLY** | W̄ ≥ +0.030 with W's interval above 0 on at least one set, but C < −0.010 on either set |
| **GO** | W̄ ≥ +0.030, W's interval above 0 on at least one set, and C ≥ −0.010 on both sets |
| INCOMPLETE | the core bootstrap is missing (exit code 2; fix and re-run the chain, nothing else) |

Why these bars:
- **3 points** is about twice the ±1.5-point swing between neighbouring checkpoints on these practice sets. Also, SAC's completion added only 2.1–3.5 points on top of self-adversarial training under adaptive attack (their Table 3, COCO mAP). So a smaller gain here, against patches that never saw the completion, leaves no room for an adaptive attack to lower it and still be worth a Colab session.
- **−1 point clean** (point estimate, per set): the finder alone already costs −1.7 on COCO practice (finder_checks_v1; 95% −3.2 to −0.4). The picture check saw completion grow false specks on clean photos 3–8× in area. One more point keeps the whole defense's clean cost near 3 points on COCO.

**What each verdict leads to** (a proposal; Colin decides; each needs its own rule):
- **GO:** an adaptive attack through `selfat_v2_sq` on Colab: `v2_A_orth` as one start, a step cap well above 6,000, and BPDA through the completion compared two ways (identity, and SAC's straight-through version, which has to be built first). A GO here is never reported as robustness.
- **STOP:** completion stays in the code, switched off. The next defense step is a finder round that also trains against universal patches, with adaptive_v2's patches held out.
- **TOO_COSTLY:** as STOP. The write-up says where the clean cost comes from (for example, specks squared off on clean photos), for a possible tighter completion later.

## Always reported (can't change the verdict)

- AP50 for every attack × row × set. sq − n0 with 95% intervals for every attack (the extras from their own bootstrap, `bootstrap_extra/`). The whole defense's clean cost (sq − none). Recall, and AP50 by person size (`size_bins.json`).
- **Finder alone** (`patch_finder_eval.py`, threshold 0.7, `--complete none` and `--complete square`; found = at least 50% of a patch's visible pixels inside the erase mask):
    - the share of patch copies found, for all six patches;
    - the share of clean photos with anything marked, and the marked area (the false-alarm side);
    - 6 side-by-side examples per set with completion.
- **Repeat check:** the `selfat_v2_n0` AP50s against adaptive_v2's `pick.json` and finder_checks_v1's pipeline results (tolerance 0.002; 16 numbers: clean, grey and all six patches on both sets). Also the `--complete none` found rates against adaptive_v2's localization (`v2_A_orth` 0.352 / 0.149). A failure doesn't change the verdict, but the write-up explains it before anything else.
- **Time per photo** for each row (from the chain's timestamps and the run logs).
- **Scope:** one torso patch per person at 0.25 × height. The square prior fits our patches exactly (axis-aligned squares), which favours completion. Full-body textures and scattered small patches are untested.
- **Non-adaptive for the completion:** no patch here saw it. The sweep's `results.md` says "Non-adaptive attacker" for every row, but adaptive_v2's patches were trained through `selfat_v2_n0`, so don't copy that line for the n0 row.

## Order and timing (estimates)

The chain runs, in order:
1. A: core sweeps (`v2_A_orth` patch + clean, then the other three patches).
2. B: core bootstrap.
3. C: verdict.
4. D: report-only sweeps (`r3_20k` patch + grey, `adaptive_A`) and their bootstrap.
5. E: the finder alone, without and then with completion.
6. F: the verdict again. It reads only A and B, so it can't change; this pass adds the extras to its report.

Every stage writes `<stage>.done` with its exit code, and `chain.done` comes last, even after a failure. NUC CPU at nice 10, 2 threads.

Speeds measured in finder_checks_v1: about 0.5 s per photo with no defense and about 1.3 s with a finder row; completion adds up to 0.17 s. Estimates from those:
- the verdict about 1.5 h after launch;
- everything in about 2.5–3 h.

## Built and checked before launch

- **Verdict script, tested on fake results** (`~/jobs/test_completion_check_v1_verdict.py`, 13 cases). Each case was seen failing first, against a stub. Cases: GO; STOP for a small gain, a negative gain, and an interval spanning 0 on both sets; TOO_COSTLY; values exactly at both bars (GO); missing input (INCOMPLETE, exit 2); the repeat check passing and flagging; extras that can neither change nor rescue a verdict. Passes on the PC (Python 3.12) and the NUC (3.11); ruff clean.
- **Smoke run of the whole chain** (2026-11-29 22:06:32–22:20:30; `CC_OUT=/tmp/cc_smoke CC_SMOKE=1`, 2 photos per set, MLflow to a temporary file store):
    - **Every stage exited 0:** the four core sweeps, the core bootstrap, the verdict, the two report-only sweeps, the extras bootstrap, the finder without and with completion, and the verdict again.
    - **The verdict script found every number it needs:** the core table, all 8 attacks on both sets, the total clean cost, and all 16 repeat-check numbers. Those fail on 2 photos, as they should: the references are full-set numbers.
    - **Completion was active:** on the same photos, the `sq` row changed more pixels than `n0`. `v2_A_orth` on INRIA crop001004: 0.66% → 1.39% of the photo; COCO 000000067213, clean: 0.04% → 0.37%, the same as the Nov 28 picture check.
    - **A side-by-side** (attacked | n0 | sq) showed more of the patches' lower-left corners inpainted with completion, most of each patch still intact, and nothing else erased.
    - The 2-photo numbers mean nothing and aren't reported.
- **Inputs as hashed by the chain** (sha256, first 16 hex characters):
    - selfat_v2_hide `bd3d1f46b992f512`;
    - `v2_A_orth` `22babb4abe092f51`, `v2_A_sum` `ef10c8f9d495c66c`, `v2_G_sum` `2c672814b9b076e0`, `v2_pilot_cpu` `1f7330ab6e6159a1`;
    - `r3_20k` `1a99cdc56f3b51b8`, `adaptive_A` `768ef17a64243769`.
- **Code and versions:** YBT `cc6c640` with 0 modified tracked files; Python 3.11.15, torch 2.5.1+cu124, ultralytics 8.4.23, numpy 2.4.4.

## Findings used / set aside

- **Used:** SAC (`docs/notes/liu2022_sac_segment_complete.md`): completion is SAC's part 3, and their adaptive ablation (Table 3) credits most of the gain to self-adversarial training (completion: 41.5 → 43.6 at 75 px). This sets the expectation and the 3-point bar.
- **Used:** Tramèr et al. 2020 (`tramer2020_adaptive_attacks.md`) and Athalye et al. 2018 (`athalye2018_obfuscated_gradients.md`): a defense judged only against attacks that never saw it proves nothing. So this check can stop the work or send it on to an adaptive attack, never claim robustness. Identity BPDA doesn't hold for completion (it erases pixels the finder never marked), so the GO follow-up compares identity with SAC's straight-through version.
- **Used:** Bayer et al. 2026 (`bayer2026_higher_order_patches.md`): old patches against a changed defense aren't the fair test; a fresh patch is. That's why adaptive_v2's patches are a cheap screen here, not a test.
- **Used:** the review's rule (`docs/research/next_steps_2026-11-21.md` §5): every defense reports clean AP with the defense on, time per image, false alarms, and unseen patches. Clean cost decides; time per photo and the clean-photo marked share are reported.
- **Used:** DetectorGuard (`xiang2021_detectorguard_certified_detection.md`): report false alarms. Here that means how much of a clean photo the completion erases.
- **Set aside:** unseen APDE patches with completion (finder_checks_v1 check B). Completion only adds to what the finder marks, so its four blind spots stay blind unless the finder partly marks them. Re-run B with completion if it goes ahead.
- **Set aside:** SAC's straight-through gradient through the completion (not built). It belongs to the GO follow-up's rule.

## Files

- **NUC `outputs/defense_research/completion_check_v1/`:**
    - `RULE.md` (this file) and `chain.log`;
    - `pipeline/<attack>/` (sweep runs, `results.{json,md}`, `patch.png`);
    - `bootstrap/<set>/`, `bootstrap_extra/<set>/`;
    - `finder/{none,square}/`;
    - `verdict.{json,md,log}`, and `<stage>.done` files.
- **Jobs:** `~/jobs/completion_check_v1_chain.sh` (Appendix A), `~/jobs/completion_check_v1_verdict.py` (Appendix B), `~/jobs/completion_check_v1_launch.sh` (Appendix C), `~/jobs/test_completion_check_v1_verdict.py`.
- **Reused:** only as repeat-check references (adaptive_v2 `pick.json` and `localization/`, finder_checks_v1 `pipeline/`). Nothing is copied in.

## Appendix A: `~/jobs/completion_check_v1_chain.sh` (verbatim)

```sh
#!/bin/sh
# completion_check_v1: does square completion add protection against adaptive_v2's patches, and what does
# it cost on clean photos? Rows selfat_v2_sq vs selfat_v2_n0 (plus none), YOLO26n, practice sets only,
# no training, no test sets. Rule, written before the first run:
# outputs/defense_research/completion_check_v1/RULE.md (copy: AP docs/research/completion_check_v1_rule_2026-11-29.md).
# Launch with ~/jobs/completion_check_v1_launch.sh. A stage whose done-file holds 0 is skipped, so relaunching
# (after removing chain.done) re-runs only failed or missing stages; the verdict step always re-runs.
# Smoke run: CC_OUT=/tmp/<dir> CC_SMOKE=1 sh this-file (2 photos per set, otherwise the same commands).
cd "$HOME/YOLO-Bad-Triangle" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SELFAT_V2_CHECKPOINT_PATH="$HOME/YOLO-Bad-Triangle/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
E="${CC_OUT:-outputs/defense_research/completion_check_v1}"
SMOKE_SWEEP=""
SMOKE_PFE=""
if [ -n "$CC_SMOKE" ]; then SMOKE_SWEEP="--set runner.max_images=2"; SMOKE_PFE="--max-images 2"; fi
PY="nice -n 10 .venv/bin/python"
CFG=configs/patch_defenses_selfat_v2_sc.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
PFE=scripts/analysis/patch_finder_eval.py
BOOT=scripts/analysis/bootstrap_ap.py
VERDICT="$HOME/jobs/completion_check_v1_verdict.py"
V2=outputs/defense_research/adaptive_v2
R3=outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png
AA=outputs/defense_research/adaptive_v1/adaptive_A/patch.png
WIN="$SELFAT_V2_CHECKPOINT_PATH"
SETS="inria_val100 person_val150"
DEFS="none selfat_v2_n0 selfat_v2_sq"
mkdir -p "$E"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$E/$1.done" 2>/dev/null)" = "0" ]; }
# put PNG into folder DIR as patch.png, refusing a different file already there
put() {
  mkdir -p "$2"
  if [ -f "$2/patch.png" ]; then
    cmp -s "$1" "$2/patch.png" || { stamp "REFUSED: $2/patch.png differs from $1"; return 1; }
  else
    cp "$1" "$2/patch.png"
  fi
}
# sweep NAME PNG CONDITION...: YOLO26n with rows none / selfat_v2_n0 / selfat_v2_sq on both practice sets
sweep() {
  n=$1
  png=$2
  shift 2
  if done0 "pipeline_$n"; then stamp "pipeline $n skipped (done)"; return 0; fi
  stamp "pipeline: $n ($*) start"
  if put "$png" "$E/pipeline/$n"; then
    $PY $SWEEP --patch "$n=$E/pipeline/$n/patch.png" --model yolo26n.pt --out "$E/pipeline/$n" \
      --defense-config $CFG --defenses $DEFS --conditions "$@" --datasets $SETS $SMOKE_SWEEP \
      > "$E/pipeline_$n.log" 2>&1 </dev/null
    echo $? > "$E/pipeline_$n.done"
  else
    echo 3 > "$E/pipeline_$n.done"
  fi
  stamp "pipeline: $n done ($(cat "$E/pipeline_$n.done"))"
}
verdict() {
  $PY "$VERDICT" "$E" > "$E/verdict.log" 2>&1 </dev/null
  echo $? > "$E/verdict.done"
  stamp "verdict ($(cat "$E/verdict.done")): $(head -n 1 "$E/verdict.log")"
}
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${CC_SMOKE:+ (SMOKE)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: selfat_v2_hide $(sha256sum "$WIN" | cut -c1-16), verdict script $(sha256sum "$VERDICT" | cut -c1-16)"
for n in v2_A_orth v2_A_sum v2_G_sum v2_pilot_cpu; do stamp "sha256: $n $(sha256sum $V2/$n/patch.png | cut -c1-16)"; done
stamp "sha256: r3_20k $(sha256sum $R3 | cut -c1-16), adaptive_A $(sha256sum $AA | cut -c1-16)"

# A. Core: adaptive_v2's four patches, and clean photos, through YOLO26n + each row.
sweep v2_A_orth $V2/v2_A_orth/patch.png patch clean
for n in v2_A_sum v2_G_sum v2_pilot_cpu; do sweep $n $V2/$n/patch.png patch; done

# B. Core error bars: paired bootstrap per set, sq vs n0 for every v2 patch and for clean photos.
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  stamp "bootstrap (core) start"
  rc=0
  for s in $SETS; do
    P=$E/pipeline
    $PY $BOOT --out "$E/bootstrap/$s" --n 2000 --seed 0 \
      --run "clean_none=$P/v2_A_orth/$s/clean__none" --run "clean_n0=$P/v2_A_orth/$s/clean__selfat_v2_n0" \
      --run "clean_sq=$P/v2_A_orth/$s/clean__selfat_v2_sq" \
      --run "orth_n0=$P/v2_A_orth/$s/patch__selfat_v2_n0" --run "orth_sq=$P/v2_A_orth/$s/patch__selfat_v2_sq" \
      --run "asum_n0=$P/v2_A_sum/$s/patch__selfat_v2_n0" --run "asum_sq=$P/v2_A_sum/$s/patch__selfat_v2_sq" \
      --run "gsum_n0=$P/v2_G_sum/$s/patch__selfat_v2_n0" --run "gsum_sq=$P/v2_G_sum/$s/patch__selfat_v2_sq" \
      --run "pilot_n0=$P/v2_pilot_cpu/$s/patch__selfat_v2_n0" --run "pilot_sq=$P/v2_pilot_cpu/$s/patch__selfat_v2_sq" \
      --diff orth_sq:orth_n0 --diff clean_sq:clean_n0 --diff clean_sq:clean_none --diff clean_n0:clean_none \
      --diff asum_sq:asum_n0 --diff gsum_sq:gsum_n0 --diff pilot_sq:pilot_n0 \
      > "$E/bootstrap_$s.log" 2>&1 </dev/null || rc=$?
  done
  echo $rc > "$E/bootstrap.done"
  stamp "bootstrap (core) done ($rc)"
fi

# C. The verdict (reads only A and B).
verdict

# D. Report only: r3_20k, the grey square and adaptive_A under the same rows, with error bars.
sweep r3_20k $R3 patch grey
sweep adaptive_A $AA patch
if done0 bootstrap_extra; then stamp "bootstrap_extra skipped (done)"; else
  stamp "bootstrap (extras) start"
  rc=0
  for s in $SETS; do
    P=$E/pipeline
    $PY $BOOT --out "$E/bootstrap_extra/$s" --n 2000 --seed 0 \
      --run "r3_n0=$P/r3_20k/$s/patch__selfat_v2_n0" --run "r3_sq=$P/r3_20k/$s/patch__selfat_v2_sq" \
      --run "grey_n0=$P/r3_20k/$s/grey__selfat_v2_n0" --run "grey_sq=$P/r3_20k/$s/grey__selfat_v2_sq" \
      --run "A_n0=$P/adaptive_A/$s/patch__selfat_v2_n0" --run "A_sq=$P/adaptive_A/$s/patch__selfat_v2_sq" \
      --diff r3_sq:r3_n0 --diff grey_sq:grey_n0 --diff A_sq:A_n0 \
      > "$E/bootstrap_extra_$s.log" 2>&1 </dev/null || rc=$?
  done
  echo $rc > "$E/bootstrap_extra.done"
  stamp "bootstrap (extras) done ($rc)"
fi

# E. Report only: the finder alone (share of patch copies found), without and with completion.
for c in none square; do
  if done0 "finder_$c"; then stamp "finder $c skipped (done)"; continue; fi
  ex=0
  if [ "$c" = square ]; then ex=6; fi
  stamp "finder ($c) start"
  $PY $PFE --finder "selfat_v2_hide=$WIN" --patch "v2_A_orth=$V2/v2_A_orth/patch.png" \
    --patch "v2_A_sum=$V2/v2_A_sum/patch.png" --patch "v2_G_sum=$V2/v2_G_sum/patch.png" \
    --patch "v2_pilot_cpu=$V2/v2_pilot_cpu/patch.png" --patch "r3_20k=$R3" --patch "adaptive_A=$AA" \
    --set inria/val100 --set coco/person_val150 --complete $c --thresholds 0.7 --report-threshold 0.7 \
    --save-examples $ex --threads 2 $SMOKE_PFE --out "$E/finder/$c" > "$E/finder_$c.log" 2>&1 </dev/null
  echo $? > "$E/finder_$c.done"
  stamp "finder ($c) done ($(cat "$E/finder_$c.done"))"
done

# F. The verdict again, now with the extras in its report (same verdict: it reads only A and B).
verdict
stamp "chain finished"
echo finished > "$E/chain.done"
```

## Appendix B: `~/jobs/completion_check_v1_verdict.py` (verbatim)

```python
#!/usr/bin/env python3
"""completion_check_v1 verdict (rule: outputs/defense_research/completion_check_v1/RULE.md, fixed before
the first run). Reads the study folder's bootstrap/<set>/bootstrap.json (bootstrap_ap.py over the core
runs) and decides GO / STOP / TOO_COSTLY. Usage: python completion_check_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PICK = "v2_A_orth"  # adaptive_v2's pick: the attack the verdict is about
GO_GAIN = 0.030  # practice mean of AP50(sq) - AP50(n0) against the pick
CLEAN_LIMIT = -0.010  # AP50(sq) - AP50(n0) on clean photos, each set
REPEAT_TOL = 0.002  # report only: selfat_v2_n0 AP50 now vs the earlier studies
ROWS = ("none", "selfat_v2_n0", "selfat_v2_sq")
# bootstrap run-name prefixes: the core runs (decide), the extras (report only)
CORE = {"v2_A_orth": "orth", "v2_A_sum": "asum", "v2_G_sum": "gsum", "v2_pilot_cpu": "pilot"}
EXTRA = {"r3_20k": "r3", "grey": "grey", "adaptive_A": "A"}
# where each attack's AP50 sits: attack -> (pipeline folder, sweep condition)
WHERE = {"clean": ("v2_A_orth", "clean"), **{n: (n, "patch") for n in CORE}, "r3_20k": ("r3_20k", "patch"),
         "grey": ("r3_20k", "grey"), "adaptive_A": ("adaptive_A", "patch")}
# selfat_v2_n0 practice AP50 before this study (adaptive_v2/pick.json; finder_checks_v1/pipeline/*/results.json),
# (pipeline folder, condition) -> (inria_val100, person_val150)
REPEAT = {
    ("v2_A_orth", "clean"): (0.7179, 0.7668),
    ("v2_A_orth", "patch"): (0.4243, 0.5998),
    ("v2_A_sum", "patch"): (0.4748, 0.6105),
    ("v2_G_sum", "patch"): (0.4626, 0.6210),
    ("v2_pilot_cpu", "patch"): (0.7078, 0.6716),
    ("r3_20k", "patch"): (0.6911, 0.6815),
    ("r3_20k", "grey"): (0.6867, 0.6190),
    ("adaptive_A", "patch"): (0.6934, 0.6762),
}


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def _diffs(boot):
    return {(d["a"], d["b"]): {"estimate": d["estimate"], "ci95": d["ci95"]} for d in boot.get("diffs", [])}


def decide(gain, clean):
    """gain, clean: {set: {"estimate": x, "ci95": [lo, hi]}}: the pick's sq - n0, and clean sq - n0."""
    mean = sum(gain[s]["estimate"] for s in SETS) / len(SETS)
    if mean < GO_GAIN:
        return "STOP", [
            f"completion wins back {100 * mean:+.1f} AP50 points against {PICK} (practice mean), "
            f"under the +{100 * GO_GAIN:.1f}-point bar"
        ]
    above = [s for s in SETS if gain[s]["ci95"][0] > 0]
    if not above:
        return "STOP", [
            f"the practice mean ({100 * mean:+.1f} points) clears the bar, "
            "but the 95% interval includes 0 on both sets"
        ]
    costly = [s for s in SETS if clean[s]["estimate"] < CLEAN_LIMIT]
    if costly:
        worst = ", ".join(f"{s} {100 * clean[s]['estimate']:+.1f}" for s in costly)
        return "TOO_COSTLY", [
            f"completion wins back {100 * mean:+.1f} points against {PICK}, but costs more than "
            f"{-100 * CLEAN_LIMIT:.1f} point on clean photos ({worst})"
        ]
    return "GO", [
        f"completion wins back {100 * mean:+.1f} points against {PICK} (practice mean; interval above 0 on "
        f"{', '.join(above)}), at a clean cost no worse than {100 * CLEAN_LIMIT:+.1f} point on each set"
    ]


def build(E):
    E = Path(E)
    out = {"study": "completion_check_v1", "pick": PICK, "verdict": None, "reasons": [],
           "rule": {"go_gain": GO_GAIN, "clean_limit": CLEAN_LIMIT, "repeat_tol": REPEAT_TOL, "sets": list(SETS)},
           "pick_gain": {}, "clean_cost": {}, "missing": [],
           "report": {"gains": {}, "ap50": {}, "clean_total": {}}, "repeat": {"ok": None, "checks": []}}
    core = {s: _load(E / "bootstrap" / s / "bootstrap.json") for s in SETS}
    extra = {s: _load(E / "bootstrap_extra" / s / "bootstrap.json") for s in SETS}
    results = {n: _load(E / "pipeline" / n / "results.json") for n in (*CORE, "r3_20k", "adaptive_A")}
    # decision inputs: the pick's sq - n0 and completion's clean cost, from the core bootstrap
    for s in SETS:
        if core[s] is None:
            out["missing"].append(f"bootstrap/{s}/bootstrap.json")
            continue
        d = _diffs(core[s])
        for key, slot in ((("orth_sq", "orth_n0"), "pick_gain"), (("clean_sq", "clean_n0"), "clean_cost")):
            if key in d:
                out[slot][s] = d[key]
            else:
                out["missing"].append(f"bootstrap/{s}: diff {key[0]}:{key[1]}")
        if ("clean_sq", "clean_none") in d:
            out["report"]["clean_total"][s] = d[("clean_sq", "clean_none")]
    # report only: every attack's sq - n0 (extras from bootstrap_extra), AP50 per row, the repeat check
    for boots, names in ((core, {"clean": "clean", **CORE}), (extra, EXTRA)):
        for n, k in names.items():
            for s in SETS:
                d = _diffs(boots[s]).get((f"{k}_sq", f"{k}_n0")) if boots[s] else None
                if d:
                    out["report"]["gains"].setdefault(n, {})[s] = d
    for attack, (folder, cond) in WHERE.items():
        r = results.get(folder)
        for s in SETS:
            rows = r["datasets"].get(s, {}) if r else {}
            vals = {row: rows.get(row, {}).get(cond) for row in ROWS}
            if any(v is not None for v in vals.values()):
                out["report"]["ap50"].setdefault(attack, {})[s] = vals
    for (folder, cond), before in REPEAT.items():
        r = results.get(folder)
        for s, ref in zip(SETS, before, strict=True):
            now = r["datasets"].get(s, {}).get("selfat_v2_n0", {}).get(cond) if r else None
            if now is not None:
                out["repeat"]["checks"].append({"folder": folder, "condition": cond, "set": s, "before": ref,
                                                "now": now, "diff": round(now - ref, 4),
                                                "ok": abs(now - ref) <= REPEAT_TOL})
    checks = out["repeat"]["checks"]
    out["repeat"]["ok"] = all(c["ok"] for c in checks) if checks else None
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
    L = [f"# completion_check_v1 verdict: {v['verdict']}", ""]
    L += [f"- {r}" for r in v["reasons"]]
    L += ["", f"Rule (fixed before the first run): GO needs the practice mean of AP50(sq) - AP50(n0) against {PICK} "
          f"to be at least +{100 * GO_GAIN:.1f} points with its 95% interval above 0 on at least one set, and "
          f"completion's clean cost (sq - n0) no worse than {100 * CLEAN_LIMIT:+.1f} point on each set; below the "
          "bar, or an interval spanning 0 on both sets: STOP; bar met but too costly: TOO_COSTLY. "
          "Points = AP50 x 100. Non-adaptive: no patch here was trained through the completion.", ""]
    if v["verdict"] != "INCOMPLETE":
        L += [f"| Set | won back vs {PICK} (sq - n0) | 95% interval | clean cost (sq - n0) | 95% interval |",
              "|---|---|---|---|---|"]
        for s in SETS:
            g, c = v["pick_gain"][s], v["clean_cost"][s]
            L.append(f"| {s} | {_pts(g['estimate'])} | {_ci(g['ci95'])} | {_pts(c['estimate'])} | {_ci(c['ci95'])} |")
        L += [f"| practice mean | {_pts(v['pick_gain']['mean'])} | | | |", ""]
    L += ["## Every attack (report only; AP50 per defense row)", "",
          "| Attack | Set | none | selfat_v2_n0 | selfat_v2_sq | sq - n0 (points) | 95% interval |",
          "|---|---|---|---|---|---|---|"]
    for attack, per in v["report"]["ap50"].items():
        for s, vals in per.items():
            g = v["report"]["gains"].get(attack, {}).get(s)
            L.append(f"| {attack} | {s} | {_ap(vals['none'])} | {_ap(vals['selfat_v2_n0'])} | "
                     f"{_ap(vals['selfat_v2_sq'])} | {_pts(g['estimate']) if g else 'n/a'} | "
                     f"{_ci(g['ci95']) if g else ''} |")
    for s, c in v["report"]["clean_total"].items():
        L.append(f"\nClean cost of the whole defense with completion (sq - none), {s}: {_pts(c['estimate'])} "
                 f"{_ci(c['ci95'])}")
    rep = v["repeat"]
    bad = [c for c in rep["checks"] if not c["ok"]]
    L += ["", f"Repeat check (selfat_v2_n0 now vs adaptive_v2/pick.json and finder_checks_v1, tolerance "
          f"{REPEAT_TOL}): " + ("not run" if rep["ok"] is None else "passed" if rep["ok"] else "FAILED") +
          f" ({len(rep['checks'])} numbers)"]
    L += [f"- {c['folder']} {c['condition']} {c['set']}: before {c['before']}, now {c['now']}" for c in bad]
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

## Appendix C: `~/jobs/completion_check_v1_launch.sh` (verbatim)

```sh
#!/bin/sh
# Launch the completion_check_v1 chain in the background. Refuses if there's no RULE.md yet, or if the
# chain is running or finished.
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/completion_check_v1"
mkdir -p "$E"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule comes first"; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "chain.done exists: finished (remove it to re-run failed stages)"; exit 0; fi
if ps -eo cmd | grep -q '[c]ompletion_check_v1_chain'; then echo "chain already running"; exit 0; fi
nohup sh "$HOME/jobs/completion_check_v1_chain.sh" >> "$E/chain.log" 2>&1 < /dev/null &
echo "launched: pid $!"
```

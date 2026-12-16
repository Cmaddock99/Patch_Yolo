# selfat_v2: a stronger self-adversarial training of the patch finder (Colab T4)

Written 2026-11-27 10:40 PST (NUC clock), before any training step of this study. Hermes (Claude) for Colin.
Code: YBT `39a3e2c` (`scripts/training/train_patch_finder.py`; new since selfat_v1: `--adv-objective` /
`--adv-margin` in `332107e`, `--adv-eval-objectives` / `--adv-eval-skip` in `e7cff3a`, `--eval-only` in `39a3e2c`)
and AP `0d2ca98` (`experiments/colab_manifest.py`) plus the commit of this rule (notebook generator
`experiments/make_selfat_v2_notebook.py`, notebook `experiments/selfat_v2_colab.ipynb`).
Outputs: Drive `Adversarial Patch Research/colab/runs/selfat_v2_hide/`, `selfat_v2_bce/`, `selfat_v2_final/`; the NUC
copy, held-out check and verdict go to `YOLO-Bad-Triangle/outputs/defense_research/selfat_v2/`.
Practice sets only. This study never touches the test sets.

## Why

selfat_v1 (NUC CPU, 1,500 steps, verdict GO): found under a 20-step per-photo attack rose 0.402 to 0.773 on INRIA
and 0.455 to 0.788 on COCO; the held-out `adaptive_A` was found 0.980 / 0.846 (`sac_ft` 0.242 / 0.072). Its
weak points:

- The 10-step training attack stopped hiding patches by about step 300 (marked share after the attack > before).
- The check was mild (20 steps, one attack loss, 30 photos per set), and the same photos chose the checkpoint and
  scored it, which flatters the pick.
- Large unseen AdvCloak patches (96 px and up) fell from 1.0 to 0.14 / 0.18 found (INRIA / COCO); clean COCO
  marked area rose to 0.0172.

This study tests a stronger recipe with a fairer check, and decides which finder the next adaptive attack (v2)
targets.

## Known before the run (not results of this study)

- Unit test (YBT `332107e`): on a toy finder whose marks spill around a patch, SAC's whole-image BCE attack leaves
  the patch 100% marked (it raises its loss by marking more around the patch); the hide objective takes the patch
  to 0% marked without changing any pixel outside it.
- Probe on the NUC CPU, selfat_v1's pick at threshold 0.5, the first 3 r3_20k photos of each practice set
  (photos used for picking only, never for the final check), 100 attack steps of 0.01, finder only:
    - bce objective: found 0.200 of 10 INRIA patches (large ones: 0 of 5) and 0.727 of 11 COCO patches.
    - hide objective: found 0.000 of 10 INRIA patches and 0.000 of 11 COCO patches (coverage 0.0 on both).
    - Plain numbers reproduced selfat_v1's held-out check exactly (r3_20k found 0.998 / 0.957; clean area
      0.0002 / 0.0172).
    - So the final check below is expected to leave `selfat_v1_pick` near 0 found.
- These checks attack the finder alone: the attacker may repaint the patch freely and need not keep it working
  against YOLO. That is a harsher test of the finder than the real adaptive attacker, which must hide from the
  finder and from YOLO with one universal patch (adaptive attack v2's job, after this study).
- Pre-flight: the real notebook cells ran end to end on the NUC against a simulated Colab layout (tiny settings):
  the input check (every input matched `MANIFEST.json`), both runs, the final check and the summary. The first
  try was cut off during the final check; a second Run all skipped the finished stages and re-ran the cut-off one.
  Training resumes from `last.pt` (trainer test `test_tiny_run_trains_selects_and_resumes`). The Drive copies of
  the inputs (`patchsets_v2.tar`, `selfat_v2/practice_pack_v1.tar`, `selfat_v2/selfat_v2_inputs.tar`) were checked
  against `MANIFEST.json` too.
- Speed on the T4 for this trainer is not measured yet.

## The candidates

- `selfat_v1_pick`: last night's pick (step 1500, threshold 0.5; sha256 `7dbf28bc78ca...`). The incumbent.
- `selfat_v2_hide` and `selfat_v2_bce`: two Colab runs, identical except the training attack's objective.

Settings for both runs (the notebook's settings cell, copied verbatim in the appendix):

- Start from `sac_ft` (`patch_finder_ft/v1_nuc/best.pth`, sha256 `d2ccfb62fc2c...`), as selfat_v1 did.
- Data and synthesis as selfat_v1: `inria/train514` + `coco/person_train`; patch pool `patch_pool_v1` (APDE
  train-split patches minus every TC-EGA variant) + 15% noise patches; 30% clean crops; 320 px crops; batch 8;
  Adam lr 1e-4 (200 warm-up steps, cosine to 2%); BCE + 0.5 dice; seed 0. Mixed precision on the T4.
- Self-adversarial training: before each update, 70% of the crops that contain a patch are attacked against the
  current finder (the rest stay plain, so unseen plain patches keep being found): 50 signed-gradient steps of 0.01,
  patch pixels only, unbounded inside the patch, rounded to 8-bit (selfat_v1: 10 steps of 0.03, all patched crops;
  SAC: 200 steps of 0.01).
    - `hide`: push the finder's logits on the patch pixels to 1 logit below logit(0.3), the adaptive attacker's
      evasion loss.
    - `bce`: raise the finder's BCE over the whole crop (SAC's loss, as in selfat_v1).
- 3,000 steps. Evaluations at steps 0, 1000, 2000 and 3000 on practice pack v1, with the defense's own mask
  (`--complete none`: marked pixels only, gaps up to 2 px closed, areas under 16 px dropped) at thresholds
  0.3 / 0.5 / 0.7 / 0.9. Found = at least half of a patch's visible pixels marked.
- Never in training: r3_20k, AdvCloak, `adaptive_A`, `adaptive_B`, `pilot_cpu` (pool unchanged).

## Pick (automatic, per run; `selection.json`)

- Bar (unchanged): r3_20k found >= 0.70 on INRIA and >= 0.50 on COCO; clean marked area <= 0.02 on both.
- Ranking among checkpoint x threshold candidates that pass: the pick check `r3_20k+pgd50_hide`, the first 50 r3_20k
  photos that carry a patch in each practice set, each attacked per photo against that checkpoint (50 steps of
  0.01, hide objective, mixed precision, full resolution, finder only). Highest mean found over the two sets wins;
  ties go to the lower clean area. If every candidate is found 0 under this check, the tie-break decides (the
  cleanest checkpoint that passes the bar, which can be step 0).

## Final check (once, on Colab, after both runs; `selfat_v2_final`)

- Candidates: `selfat_v1_pick` at threshold 0.5 and each run's pick at its own threshold.
- Photos: only the r3_20k photos picking never used: every photo that carries a patch after the first 50 such
  photos in pack order (`--adv-eval-skip 50 --adv-eval-per-set 0`).
- Attack: each photo is attacked twice against the candidate (hide, then bce; 100 steps of 0.01 each, full
  precision), and the attacker keeps the attempt that leaves the lower mean patch probability. Found as above:
  variant `r3_20k+pgd100_hide_bce`.

## Held-out check (NUC, once, after the final check)

`patch_finder_eval.py --complete none --thresholds 0.3 0.5 0.7 0.9` on both practice sets for both runs' picks
(finder names `selfat_v2_hide`, `selfat_v2_bce`), read at each pick's threshold: `adaptive_A`, `adaptive_B`,
`pilot_cpu`, r3_20k, `advcloak_v2_unseen`, grey. `selfat_v1_pick`'s numbers come from `selfat_v1/heldout` (same
tool, same settings).

## Verdict (fixed now; `~/jobs/selfat_v2_verdict.py`, checked on 10 fake cases and on the pre-flight's real files)

1. A run counts only if its pick passed the bar.
2. Winner: the counting run whose pick has the higher mean final-check found over the two sets (ties: the lower
   clean area, then hide).
3. **V2_WINS** when the winner's final-check found beats `selfat_v1_pick`'s by at least 0.05 on the mean of the
   two sets, is no more than 0.02 below it on either set, AND the winner's held-out `adaptive_A` found is >= 0.70
   on INRIA and >= 0.50 on COCO with clean marked area <= 0.02, at the winner's threshold.
4. **V1_STAYS** otherwise (including when no run passes the bar).
5. **INCOMPLETE** when a needed result is missing: re-run only that stage; the rule doesn't change.

The probe suggests `selfat_v1_pick` will be near 0 on the final check. If so, V2_WINS needs the winner to keep at
least about 5% of the final-check patches found under the same attack, and to pass the held-out check.

| Verdict | Next |
|---|---|
| V2_WINS | adaptive attack v2 against the winner's pick at its threshold, with its own rule and one test-set score |
| V1_STAYS | adaptive attack v2 against `selfat_v1_pick` (threshold 0.5), same |

## Always reported

- Each run's training-attack marked share before and after, over time (after should stay below before; if not,
  the attack stopped biting, as in selfat_v1).
- The pick-check curve per run; plain found (r3_20k, AdvCloak, grey) and clean area per checkpoint.
- Final-check found per set for all three candidates; hide minus bce.
- Large (96 px and up) AdvCloak found and clean area for each candidate.
- The held-out table; versions, seeds and input manifests (`run.json`, `MANIFEST.json` in every run folder).

## Timing

Colab T4, started by Colin (Run all). Not measured on a T4: scaling the NUC CPU timings by 15-40x gives very
roughly 3-9 hours for both runs plus the final check, so it may need more than one Colab session. On a
disconnect or an empty GPU quota, Run all again later: training resumes from `last.pt` (saved every 250 steps)
and finished stages are skipped. If both runs and the final check aren't done by 2026-11-30 23:59 PST, the study
is reported INCOMPLETE and adaptive attack v2 targets `selfat_v1_pick`. Amendments only for timing, each logged
with its time.

## Appendix: the notebook's settings cell (verbatim)

```python
# ---- fixed by the rule (AP docs/research/selfat_v2_rule_2026-11-27.md): do not edit -------------
TRAINER = f'python {C}/ybt/scripts/training/train_patch_finder.py'
DATA = (f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
        f'--patches {C}/patch_pool_v1 --practice-pack {C}/practice_pack_v1 '
        f'--sac-root {C}/SegmentAndComplete --complete none --thresholds 0.3 0.5 0.7 0.9 '
        '--eval-variants clean r3_20k advcloak_v2_unseen grey')
TRAIN = (f'--init {C}/weights/sac_ft_v1_best.pth --steps 3000 --batch 8 --crop 320 --seed 0 '
         '--eval-every 1000 --save-every 250 '
         '--adv-steps 50 --adv-step-size 0.01 --adv-frac 0.7 --adv-margin 1 '
         '--adv-eval-steps 50 --adv-eval-step-size 0.01 --adv-eval-variants r3_20k '
         '--adv-eval-per-set 50 --adv-eval-objectives hide --rank-patches r3_20k+pgd50_hide')
ARMS = {'selfat_v2_hide': '--adv-objective hide', 'selfat_v2_bce': '--adv-objective bce'}
FINAL = ('--eval-only --no-amp --adv-eval-steps 100 --adv-eval-step-size 0.01 '
         '--adv-eval-variants r3_20k --adv-eval-skip 50 --adv-eval-per-set 0 '
         '--adv-eval-objectives hide bce --adv-margin 1 --rank-patches r3_20k+pgd100_hide_bce')
FINAL_VARIANT = 'r3_20k+pgd100_hide_bce'
V1_THRESHOLD = 0.5  # selfat_v1's pick: step 1500 at threshold 0.5
print(TRAINER, DATA, TRAIN, ARMS, FINAL, sep='\n')
```

## Appendix: the NUC chain after Colab (`~/jobs/selfat_v2_after_colab.sh`, verbatim)

```sh
#!/bin/sh
# selfat_v2 after Colab (2026-11-27, Hermes): held-out check on both runs' picks, then the verdict
# fixed in outputs/defense_research/selfat_v2/RULE.md. Needs OUT/colab/ copied from Drive
# (colab/runs/selfat_v2_hide, selfat_v2_bce, selfat_v2_final). Every stage writes <stage>.done
# (exit code); chain.done comes last even after a failure, so nothing ever needs to be killed.
cd "$HOME/YOLO-Bad-Triangle" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
OUT=outputs/defense_research/selfat_v2
AV=outputs/defense_research/adaptive_v1
P=outputs/defense_research/universal_v26n/r3_20k/patches
A="$HOME/datasets/APDE/assets/patches"
GREY=outputs/defense_research/occlusion_sweep/control_patches/grey.png
stamp() { echo "$(date '+%F %T') $*"; }
stamp "chain start: YBT $(git rev-parse --short HEAD)"
if [ "$(cat "$OUT/heldout.done" 2>/dev/null)" != "0" ]; then
  if [ -f "$OUT/colab/selfat_v2_hide/best.pth" ] && [ -f "$OUT/colab/selfat_v2_bce/best.pth" ]; then
    stamp "held-out check start"
    .venv/bin/python scripts/analysis/patch_finder_eval.py \
      --finder selfat_v2_hide="$OUT/colab/selfat_v2_hide/best.pth" \
      --finder selfat_v2_bce="$OUT/colab/selfat_v2_bce/best.pth" \
      --patch adaptive_A="$AV/adaptive_A/patch.png" --patch adaptive_B="$AV/adaptive_B/patch.png" \
      --patch pilot_cpu="$AV/pilot_cpu/patch.png" --patch r3_20k="$P/patch_best.png" \
      --patch advcloak_v2_unseen="$A/AdvCloak/yolov2.png" --patch grey="$GREY" \
      --set inria/val100 --set coco/person_val150 --complete none \
      --thresholds 0.3 0.5 0.7 0.9 --report-threshold 0.5 --save-examples 6 \
      --out "$OUT/heldout" > "$OUT/heldout.log" 2>&1
    echo $? > "$OUT/heldout.done"
  else
    stamp "a run's best.pth is missing under $OUT/colab/"
    echo missing > "$OUT/heldout.done"
  fi
fi
stamp "held-out check done ($(cat "$OUT/heldout.done"))"
.venv/bin/python "$HOME/jobs/selfat_v2_verdict.py" "$OUT" > "$OUT/verdict.log" 2>&1
echo $? > "$OUT/verdict.done"
stamp "$(tail -1 "$OUT/verdict.log")"
stamp "chain finished"
echo finished > "$OUT/chain.done"
```

## Appendix: the verdict script (`~/jobs/selfat_v2_verdict.py`, verbatim)

```python
"""Apply the verdict fixed in outputs/defense_research/selfat_v2/RULE.md (selfat_v2, 2026-11-27).

    python selfat_v2_verdict.py OUT_DIR

OUT_DIR = outputs/defense_research/selfat_v2 on the NUC, holding:
  colab/<arm>/selection.json              each training run's pick (train_patch_finder.py)
  colab/selfat_v2_final/<cand>/eval_log.jsonl   the final check (--eval-only), one per candidate
  heldout/results.json                    patch_finder_eval.py on the arms' picks (NUC)
Writes OUT/verdict.json + OUT/verdict.md and prints the verdict as the last line. Stdlib only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SETS = ("inria/val100", "coco/person_val150")
ARMS = ("selfat_v2_hide", "selfat_v2_bce")
V1 = "selfat_v1_pick"
V1_THRESHOLD = 0.5
PICK_VARIANT = "r3_20k+pgd50_hide"
FINAL_VARIANT = "r3_20k+pgd100_hide_bce"
MEAN_MARGIN = 0.05  # the winner's mean final-check found must beat v1's by this much
SET_SLACK = 0.02  # ... and be no more than this below v1's on either set
C_BAR = {"inria/val100": 0.70, "coco/person_val150": 0.50}
CLEAN_MAX = 0.02
HELD = ("adaptive_A", "adaptive_B", "pilot_cpu", "r3_20k", "advcloak_v2_unseen", "grey")
EPS = 1e-9


def read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-9


def last_record(path: Path) -> dict | None:
    if not path.is_file():
        return None
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else None


def final_numbers(record: dict, thr: float) -> dict[str, Any]:
    res = record["results"]

    def found(patch: str) -> dict[str, float]:
        return {
            r["set"]: r["found"]
            for r in res["patched"]
            if r["patch"] == patch and same(r["threshold"], thr)
        }

    large = {
        r["set"]: (r.get("by_size") or {}).get("ge96", {}).get("found")
        for r in res["patched"]
        if r["patch"] == "advcloak_v2_unseen" and same(r["threshold"], thr)
    }
    area = {r["set"]: r["marked_area"] for r in res["clean"] if same(r["threshold"], thr)}
    attacked = found(FINAL_VARIANT)
    values = [attacked.get(s) for s in SETS]
    mean = sum(values) / len(values) if all(v is not None for v in values) else None
    return {
        "threshold": thr,
        "final_check_found": attacked,
        "mean": None if mean is None else round(mean, 4),
        "r3_20k_found": found("r3_20k"),
        "advcloak_large_found": large,
        "clean_area": area,
    }


def heldout_at(res: dict, finder: str, thr: float) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for patch in HELD:
        table[patch] = {
            r["set"]: r["found"]
            for r in res["patched"]
            if r["finder"] == finder and r["patch"] == patch and same(r["threshold"], thr)
        }
    table["clean_area"] = {
        r["set"]: r["marked_area"]
        for r in res["clean"]
        if r["finder"] == finder and same(r["threshold"], thr)
    }
    return table


def verdict(out: Path) -> dict[str, Any]:
    v: dict[str, Any] = {"rule": "selfat_v2/RULE.md (2026-11-27)", "winner": None}
    sels = {arm: read(out / "colab" / arm / "selection.json") for arm in ARMS}
    missing = [arm for arm, sel in sels.items() if sel is None]
    if missing:
        v.update(verdict="INCOMPLETE", reason=f"training run(s) not finished: {missing}")
        return v
    v["arms"] = {
        arm: {
            "step": sel["best"]["step"],
            "threshold": sel["best"]["threshold"],
            "passed_bar": bool(sel["passed"]),
            "pick_check_found": {
                s: sel["best"]["found"].get(f"{s}|{PICK_VARIANT}") for s in SETS
            },
            "clean_area": sel["best"]["clean_area"],
        }
        for arm, sel in sels.items()
    }
    thresholds = {V1: V1_THRESHOLD}
    thresholds.update({f"{arm}_pick": sels[arm]["best"]["threshold"] for arm in ARMS})
    finals: dict[str, Any] = {}
    for cand, thr in thresholds.items():
        record = last_record(out / "colab" / "selfat_v2_final" / cand / "eval_log.jsonl")
        if record is None:
            v.update(verdict="INCOMPLETE", reason=f"final check missing for {cand}")
            return v
        finals[cand] = final_numbers(record, thr)
        if finals[cand]["mean"] is None:
            v.update(verdict="INCOMPLETE", reason=f"final check of {cand} has no {FINAL_VARIANT}")
            return v
    v["final_check"] = finals
    hide, bce = (finals[f"{arm}_pick"]["mean"] for arm in ARMS)
    v["ablation_hide_minus_bce"] = round(hide - bce, 4)

    eligible = [arm for arm in ARMS if v["arms"][arm]["passed_bar"]]
    if not eligible:
        v.update(verdict="V1_STAYS", reason="no training run passed the bar")
        return v

    def rank(arm: str) -> tuple[float, float, int]:
        worst_area = max(v["arms"][arm]["clean_area"].values())
        return (finals[f"{arm}_pick"]["mean"], -worst_area, -ARMS.index(arm))

    winner = max(eligible, key=rank)
    v["winner"] = winner
    w, base = finals[f"{winner}_pick"], finals[V1]
    gains = {s: round(w["final_check_found"][s] - base["final_check_found"][s], 4) for s in SETS}
    mean_gain = round(w["mean"] - base["mean"], 4)
    better = mean_gain >= MEAN_MARGIN - EPS and all(g >= -SET_SLACK - EPS for g in gains.values())
    v["vs_v1"] = {"gain_per_set": gains, "mean_gain": mean_gain, "better": better}
    if not better:
        v.update(
            verdict="V1_STAYS",
            reason=f"{winner} is not better than v1's pick on the final check "
            f"(mean {mean_gain:+.3f}, needs +{MEAN_MARGIN} and no set below -{SET_SLACK})",
        )
        return v

    held = read(out / "heldout" / "results.json")
    if held is None:
        v.update(verdict="INCOMPLETE", reason="held-out check missing; re-run that stage only")
        return v
    table = {arm: heldout_at(held, arm, sels[arm]["best"]["threshold"]) for arm in ARMS}
    v["heldout"] = table
    fa, ca = table[winner]["adaptive_A"], table[winner]["clean_area"]
    held_ok = all(fa.get(s) is not None and fa[s] >= C_BAR[s] - EPS for s in SETS) and all(
        ca.get(s) is not None and ca[s] <= CLEAN_MAX + EPS for s in SETS
    )
    v["heldout_ok"] = held_ok
    if not held_ok:
        v.update(
            verdict="V1_STAYS",
            reason=f"{winner} beats v1 on the final check but misses the held-out adaptive_A bar "
            f"(found {fa}, clean area {ca})",
        )
        return v
    v.update(
        verdict="V2_WINS",
        reason=f"{winner} pick (step {v['arms'][winner]['step']}, threshold "
        f"{v['arms'][winner]['threshold']}) beats v1's pick by {mean_gain:+.3f} mean final-check "
        "found and passes the held-out check",
    )
    return v


def markdown(v: dict[str, Any]) -> str:
    lines = [f"# selfat_v2 verdict: **{v['verdict']}**", "", v.get("reason", ""), ""]
    if "arms" in v:
        lines += ["| Run | pick step | threshold | passed bar | pick-check found (INRIA / COCO) |"]
        lines += ["|---|---|---|---|---|"]
        for arm, a in v["arms"].items():
            f = a["pick_check_found"]
            lines.append(
                f"| {arm} | {a['step']} | {a['threshold']} | {a['passed_bar']} | "
                f"{f.get(SETS[0])} / {f.get(SETS[1])} |"
            )
        lines.append("")
    if "final_check" in v:
        lines += [
            f"Final check (`{FINAL_VARIANT}`, photos the picks never saw):",
            "",
            "| Candidate | threshold | INRIA | COCO | mean | AdvCloak >=96 px | clean area |",
            "|---|---|---|---|---|---|---|",
        ]
        for cand, f in v["final_check"].items():
            ff, lg, ar = f["final_check_found"], f["advcloak_large_found"], f["clean_area"]
            lines.append(
                f"| {cand} | {f['threshold']} | {ff.get(SETS[0])} | {ff.get(SETS[1])} | "
                f"{f['mean']} | {lg.get(SETS[0])} / {lg.get(SETS[1])} | "
                f"{ar.get(SETS[0])} / {ar.get(SETS[1])} |"
            )
        lines += ["", f"hide minus bce (mean): {v.get('ablation_hide_minus_bce')}", ""]
    if "vs_v1" in v:
        lines += [f"Winner {v['winner']} vs v1: {v['vs_v1']}", ""]
    if "heldout" in v:
        lines += ["| Finder | patch | INRIA found | COCO found |", "|---|---|---|---|"]
        for finder, rows in v["heldout"].items():
            for patch, vals in rows.items():
                lines.append(
                    f"| {finder} | {patch} | {vals.get(SETS[0])} | {vals.get(SETS[1])} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    out = Path(sys.argv[1])
    v = verdict(out)
    (out / "verdict.json").write_text(json.dumps(v, indent=1))
    (out / "verdict.md").write_text(markdown(v))
    print(f"VERDICT {v['verdict']}: {v.get('reason', '')}")


if __name__ == "__main__":
    main()
```

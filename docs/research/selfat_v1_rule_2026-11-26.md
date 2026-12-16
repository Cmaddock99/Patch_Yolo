# selfat_v1: does SAC-style self-adversarial training make our patch finder hard to fool?

Written 2026-11-26 20:58 PST (NUC clock; first committed as AP a9a1bbd at 20:59:44), before any training step of this study. Hermes (Claude) for Colin.
Code: YBT `2727172` (`scripts/training/train_patch_finder.py --adv-steps / --adv-eval-steps`).
Output folder: `YOLO-Bad-Triangle/outputs/defense_research/selfat_v1/`. This is a cheap CPU decision test on the
practice sets. It is not a test-set result, and it never touches the test sets.

## Why

The adaptive attacker broke `sac_ft_n0` (study `adaptive_v1`: INRIA 0.601, COCO 0.525 with the defense on).
SAC's defense has three parts: a finder trained on known patches, self-adversarial training of the finder, and shape
completion. We only had the first. SAC's own adaptive-attack ablation (COCO mAP): part 1 alone 23.3, + self-adversarial
training 41.5, + completion 43.6. This test asks whether part 2 also helps our finder.

## Known before the run (probe on 8 practice images; not a result of this study)

- `sac_ft` against a per-image attack of 20 steps of 0.02 (finder only, full resolution): r3_20k found 18% of 11
  INRIA patches and 43% of 14 COCO patches (100% of both unattacked).
- On training crops, 10 steps of 0.03 cut the marked share of patch pixels from 99.7% to 11.5%.
- Speed on the NUC CPU: about 0.8 s per attack step on a batch's patched crops, 2.8 s per training step, about 27 s
  per full-size practice image for the 20-step check.

## The candidate: `selfat_cpu` (one run, NUC CPU, 4 threads)

- Starts from `sac_ft` (`patch_finder_ft/v1_nuc/best.pth`, sha256 `d2ccfb62fc2c...`).
- Same data and synthesis as v1: `inria/train514` + `coco/person_train`; patch pool `patch_pool_v1` (APDE
  train-split patches minus every TC-EGA variant) + 15% noise patches; 30% clean crops; 320 px crops; batch 8;
  Adam lr 1e-4 (200 warm-up steps, cosine to 2%); BCE + 0.5 dice; seed 0.
- Self-adversarial training: before each update, every crop that contains a patch is attacked against the current
  finder: 10 signed-gradient steps of 0.03 that raise the finder's BCE, patch pixels only, unbounded inside the patch,
  rounded to 8-bit. Clean crops stay clean.
- 1,500 steps. Evaluations at steps 0, 500, 1000 and 1500.
- Never in training: r3_20k, AdvCloak, `adaptive_A`, `adaptive_B`, `pilot_cpu` (pool unchanged from v1).

## Measured at every evaluation (practice pack v1, the defense's own mask)

- Mask: marked pixels only (`--complete none`), gaps up to 2 px closed, areas under 16 px dropped, at thresholds
  0.3 / 0.5 / 0.7 / 0.9. Found = at least half of a patch's visible pixels marked.
- Plain: found for r3_20k, `advcloak_v2_unseen` and grey; clean marked area on `inria/val100` and
  `coco/person_val150`.
- Under attack (`r3_20k+pgd20`): the first 30 r3_20k images of each practice set, each attacked per image against
  that checkpoint (20 steps of 0.02, finder only, full resolution), then found as above. A stronger attack than the
  training one (more steps, different step size), and a per-image attack is stronger than any universal patch.

## Pick (automatic; `selection.json`)

Among checkpoint x threshold candidates that pass the bar (r3_20k found >= 0.70 on INRIA and >= 0.50 on COCO;
clean marked area <= 0.02 on both): the highest mean `r3_20k+pgd20` found over the two sets; ties go to the lower
clean area.

## Held-out check (after training; once; the pick only, plus controls)

`patch_finder_eval.py --complete none` on both practice sets at the pick's threshold, for the pick and for `sac_ft`:
`adaptive_A`, `adaptive_B`, `pilot_cpu`, r3_20k, `advcloak_v2_unseen`, grey. Controls: v1 checkpoints from steps 1000
and 6000 (same training without any attack) on `adaptive_A` only.

## Verdict (fixed now; computed by `~/jobs/selfat_v1_verdict.py`)

- **A. Harder to fool:** the pick's `r3_20k+pgd20` found is at least 0.30 above step 0's (the starting `sac_ft`,
  same threshold) on both practice sets.
- **B. Still works normally:** the pick passes the bar above.
- **C. Catches the held-out adaptive patch:** `adaptive_A` found >= 0.70 on INRIA and >= 0.50 on COCO, with clean
  marked area <= 0.02 on both, at the pick's threshold.
    - If a control checkpoint also reaches those two found levels on `adaptive_A`, the patch simply doesn't transfer
      to other checkpoints, so C is reported as "uninformative" and doesn't count either way.

| Verdict | When | Next |
|---|---|---|
| GO | A and B, and C passes or is uninformative | a stronger self-adversarial run on Colab, then a fresh adaptive attack (v2) against the new finder, with its own rule and one test-set score |
| PARTIAL | B, C counts, and exactly one of A / C | a stronger self-adversarial run on Colab before any attack |
| STOP | anything else (including nothing passing the bar) | rethink; report which part failed |

## Always reported

The found-under-attack curve over the checkpoints; the training attack's marked share before and after over time;
plain found and clean area per checkpoint; `adaptive_A` / `adaptive_B` / `pilot_cpu` found for the pick, `sac_ft`
and the controls; versions and seeds (`run.json`, `results.json`).

## Timing

Chain `~/jobs/selfat_v1_chain.sh`, launched right after this rule is committed; about 9 hours (training about
6 h, evaluations about 2.5 h, held-out check about 40 min). Amendments only for timing, each logged with its time.

## Appendix: the scripts that apply this rule (copies at commit time)

### `~/jobs/selfat_v1_chain.sh`

```sh
#!/bin/sh
# selfat_v1 (2026-11-26, Hermes): self-adversarial fine-tune of the SAC patch finder on the NUC CPU,
# then the held-out check and the verdict fixed in outputs/defense_research/selfat_v1/RULE.md.
# Every stage writes <stage>.done (exit code, or "skipped"); chain.done is written at the very end even
# after a failure, so nothing ever needs to be killed. Re-running this chain skips a finished training
# stage and resumes a crashed one from selfat_cpu/last.pt.
cd "$HOME/YOLO-Bad-Triangle" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
OUT=outputs/defense_research/selfat_v1
RUN="$OUT/selfat_cpu"
FT=outputs/defense_research/patch_finder_ft
AV=outputs/defense_research/adaptive_v1
P=outputs/defense_research/universal_v26n/r3_20k/patches
A="$HOME/datasets/APDE/assets/patches"
GREY=outputs/defense_research/occlusion_sweep/control_patches/grey.png
mkdir -p "$RUN"
stamp() { echo "$(date '+%F %T') $*"; }
stamp "chain start: YBT $(git rev-parse --short HEAD) (modified tracked: $(git status --porcelain --untracked-files=no | wc -l))"

if [ "$(cat "$RUN/train.done" 2>/dev/null)" != "0" ]; then
  stamp "train start"
  .venv/bin/python scripts/training/train_patch_finder.py \
    --init "$FT/v1_nuc/best.pth" \
    --train-set inria/train514 --train-set coco/person_train \
    --patches "$FT/patch_pool_v1" --practice-pack "$FT/practice_pack_v1" --out "$RUN" \
    --steps 1500 --batch 8 --crop 320 --eval-every 500 --threads 4 --seed 0 \
    --complete none \
    --adv-steps 10 --adv-step-size 0.03 --adv-frac 1.0 \
    --adv-eval-steps 20 --adv-eval-step-size 0.02 --adv-eval-variants r3_20k --adv-eval-per-set 30 \
    --rank-patches r3_20k+pgd20 \
    >> "$RUN/train.log" 2>&1
  echo $? > "$RUN/train.done"
fi
stamp "train done ($(cat "$RUN/train.done"))"

THR=""
if [ -f "$RUN/selection.json" ]; then
  THR=$(.venv/bin/python -c "import json; print(json.load(open('$RUN/selection.json'))['best']['threshold'])")
fi
stamp "pick threshold: $THR"

if [ -n "$THR" ]; then
  stamp "held-out check start"
  .venv/bin/python scripts/analysis/patch_finder_eval.py \
    --finder selfat="$RUN/best.pth" --finder sac_ft="$FT/v1_nuc/best.pth" \
    --patch adaptive_A="$AV/adaptive_A/patch.png" --patch adaptive_B="$AV/adaptive_B/patch.png" \
    --patch pilot_cpu="$AV/pilot_cpu/patch.png" --patch r3_20k="$P/patch_best.png" \
    --patch advcloak_v2_unseen="$A/AdvCloak/yolov2.png" --patch grey="$GREY" \
    --set inria/val100 --set coco/person_val150 --complete none \
    --thresholds 0.3 0.5 0.7 0.9 --report-threshold "$THR" --save-examples 6 \
    --out "$OUT/heldout" > "$OUT/heldout.log" 2>&1
  echo $? > "$OUT/heldout.done"
  stamp "held-out check done ($(cat "$OUT/heldout.done"))"
  stamp "controls start"
  .venv/bin/python scripts/analysis/patch_finder_eval.py \
    --finder v1_step1000="$FT/v1_nuc/ckpt_step001000.pth" \
    --finder v1_step6000="$FT/v1_nuc/ckpt_step006000.pth" \
    --patch adaptive_A="$AV/adaptive_A/patch.png" \
    --set inria/val100 --set coco/person_val150 --complete none \
    --thresholds 0.3 0.5 0.7 0.9 --report-threshold "$THR" --save-examples 0 \
    --out "$OUT/heldout_controls" > "$OUT/heldout_controls.log" 2>&1
  echo $? > "$OUT/heldout_controls.done"
  stamp "controls done ($(cat "$OUT/heldout_controls.done"))"
else
  echo skipped > "$OUT/heldout.done"
  echo skipped > "$OUT/heldout_controls.done"
fi

.venv/bin/python "$HOME/jobs/selfat_v1_verdict.py" "$OUT" > "$OUT/verdict.log" 2>&1
echo $? > "$OUT/verdict.done"
stamp "$(tail -1 "$OUT/verdict.log")"
stamp "chain finished"
echo finished > "$OUT/chain.done"
```

### `~/jobs/selfat_v1_verdict.py` (checked on 8 fake cases: GO, PARTIAL x2, GO with C uninformative, STOP x3, INCOMPLETE)

```python
"""Apply the verdict fixed in outputs/defense_research/selfat_v1/RULE.md (written 2026-11-26 20:58).

    python selfat_v1_verdict.py OUT_DIR

Reads OUT/selfat_cpu/selection.json (train_patch_finder.py), OUT/heldout/results.json and
OUT/heldout_controls/results.json (patch_finder_eval.py); writes OUT/verdict.json + OUT/verdict.md
and prints the verdict as the last line. Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SETS = ("inria/val100", "coco/person_val150")
C_BAR = {"inria/val100": 0.70, "coco/person_val150": 0.50}
CLEAN_MAX = 0.02
A_MARGIN = 0.30
ROBUST = "r3_20k+pgd20"
HELD = ("adaptive_A", "adaptive_B", "pilot_cpu", "r3_20k", "advcloak_v2_unseen", "grey")
EPS = 1e-9


def read(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-9


def found_at(res: dict, finder: str, patch: str, thr: float) -> dict[str, float]:
    return {
        r["set"]: r["found"]
        for r in res["patched"]
        if r["finder"] == finder and r["patch"] == patch and same(r["threshold"], thr)
    }


def clean_at(res: dict, finder: str, thr: float) -> dict[str, float]:
    return {
        r["set"]: r["marked_area"]
        for r in res["clean"]
        if r["finder"] == finder and same(r["threshold"], thr)
    }


def reaches(values: dict[str, float], bar: dict[str, float]) -> bool:
    return all(values.get(s) is not None and values[s] >= bar[s] - EPS for s in SETS)


def verdict(out: Path) -> dict[str, Any]:
    sel = read(out / "selfat_cpu" / "selection.json")
    held = read(out / "heldout" / "results.json")
    ctrl = read(out / "heldout_controls" / "results.json")
    v: dict[str, Any] = {"rule": "selfat_v1/RULE.md (2026-11-26 20:58)"}
    if sel is None:
        v.update(verdict="STOP", reason="training wrote no selection.json")
        return v
    best = sel["best"]
    thr = best["threshold"]
    v["pick"] = {"step": best["step"], "threshold": thr, "checkpoint": best["checkpoint"]}

    b_ok = bool(sel["passed"])
    v["B"] = {"ok": b_ok, "checks": best["checks"], "clean_area": best["clean_area"]}

    step0 = next(
        (c for c in sel["candidates"] if c["step"] == 0 and same(c["threshold"], thr)), None
    )
    a_sets = {}
    for s in SETS:
        pick_v = best["found"].get(f"{s}|{ROBUST}")
        base_v = step0["found"].get(f"{s}|{ROBUST}") if step0 else None
        ok = pick_v is not None and base_v is not None and pick_v >= base_v + A_MARGIN - EPS
        gain = None if pick_v is None or base_v is None else round(pick_v - base_v, 3)
        a_sets[s] = {"pick": pick_v, "step0": base_v, "gain": gain, "ok": ok}
    a_ok = all(x["ok"] for x in a_sets.values())
    v["A"] = {"ok": a_ok, "margin": A_MARGIN, "sets": a_sets}

    curve = []
    for c in sorted(sel["candidates"], key=lambda c: c["step"]):
        if same(c["threshold"], thr):
            curve.append(
                {
                    "step": c["step"],
                    "passed_bar": c["passed"],
                    "found": c["found"],
                    "clean_area": c["clean_area"],
                }
            )
    v["curve_at_pick_threshold"] = curve

    if held is None or ctrl is None:
        v.update(
            verdict="INCOMPLETE",
            reason="held-out results missing ("
            + ", ".join(n for n, x in (("heldout", held), ("controls", ctrl)) if x is None)
            + "); re-run that stage, the rule is unchanged",
        )
        return v

    table = {}
    for finder in ("selfat", "sac_ft"):
        table[finder] = {p: found_at(held, finder, p, thr) for p in HELD}
        table[finder]["clean_area"] = clean_at(held, finder, thr)
    v["heldout_table"] = table
    fa = table["selfat"]["adaptive_A"]
    ca = table["selfat"]["clean_area"]
    c_pass = reaches(fa, C_BAR) and all(
        ca.get(s) is not None and ca[s] <= CLEAN_MAX + EPS for s in SETS
    )
    controls = {}
    for finder in sorted({r["finder"] for r in ctrl["patched"]}):
        fc = found_at(ctrl, finder, "adaptive_A", thr)
        controls[finder] = {"adaptive_A_found": fc, "reaches_C_found_bar": reaches(fc, C_BAR)}
    uninformative = any(c["reaches_C_found_bar"] for c in controls.values())
    v["C"] = {
        "ok": c_pass,
        "uninformative": uninformative,
        "adaptive_A_found": fa,
        "clean_area": ca,
        "bar": C_BAR,
        "controls": controls,
    }

    if b_ok and a_ok and (c_pass or uninformative):
        verdict_word = "GO"
    elif b_ok and not uninformative and a_ok != c_pass:
        verdict_word = "PARTIAL"
    else:
        verdict_word = "STOP"
    v["verdict"] = verdict_word
    v["reason"] = (
        f"A {'yes' if a_ok else 'no'}, B {'yes' if b_ok else 'no'}, C "
        + ("uninformative" if uninformative else ("yes" if c_pass else "no"))
    )
    return v


def markdown(v: dict[str, Any]) -> str:
    lines = [f"# selfat_v1 verdict: **{v['verdict']}**", "", f"{v.get('reason', '')}", ""]
    if "pick" in v:
        p = v["pick"]
        lines += [f"Pick: step {p['step']}, threshold {p['threshold']} (`{p['checkpoint']}`)", ""]
    if "A" in v:
        lines += ["| Practice set | under attack, step 0 | under attack, pick | gain | A ok |"]
        lines += ["|---|---|---|---|---|"]
        for s, x in v["A"]["sets"].items():
            lines.append(f"| {s} | {x['step0']} | {x['pick']} | {x['gain']} | {x['ok']} |")
        lines.append("")
    if "curve_at_pick_threshold" in v:
        lines += ["| Step | passes bar | found (set, patch) | clean area |", "|---|---|---|---|"]
        for c in v["curve_at_pick_threshold"]:
            found = "; ".join(f"{k}={val}" for k, val in c["found"].items())
            lines.append(f"| {c['step']} | {c['passed_bar']} | {found} | {c['clean_area']} |")
        lines.append("")
    if "heldout_table" in v:
        lines += ["| Finder | patch | INRIA found | COCO found |", "|---|---|---|---|"]
        for finder, rows in v["heldout_table"].items():
            for patch, vals in rows.items():
                lines.append(
                    f"| {finder} | {patch} | {vals.get(SETS[0])} | {vals.get(SETS[1])} |"
                )
        lines.append("")
        for name, c in v["C"]["controls"].items():
            lines.append(f"- control {name}: adaptive_A found {c['adaptive_A_found']}")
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

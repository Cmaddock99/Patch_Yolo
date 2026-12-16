# fortify_v1_attack: fresh patches trained against the hardened pilot (rule)

Fixed 2026-12-08 13:08 PST by Hermes (Claude), before any training step, with Colin's OK ("looks great. ok", 2026-12-08 13:07, given on the review copy of this rule). Committed copy: AP `docs/research/fortify_v1_attack_rule_2026-12-08.md`, in the same commit as the notebook, its generator and a test that pins the notebook's settings cell (below) to this file; the git timestamp is the proof it came first. Practice sets only; no test photo is touched.

## Why

- **The hardening pilot (`fortify_v1`, Dec 4–5) worked against the patches it was shown, but every one of them was made against the original YOLO26n.** Fine-tuning YOLO26n for 15 epochs while a pool of 64 patches kept attacking it (`fortify_v1_mat`) cut r3_20k's damage from 46.9 to 9.3 AP50 points on the INRIA practice photos and from 22.6 to 2.6 on COCO (Results Tables §Y). It STOPPED on its clean cost only (−3.4 on clean COCO; bar −1.0).
- **In this lab, every defense that looked strong fell once a patch was trained against it.** The finder undid 97% of r3_20k's damage on the INRIA test photos (§N), then lost to three adaptive attacks in a row (§O, §S, §W). Bayer 2026 found the same for hardened detectors: a fresh patch made against the hardened model often costs more than the old patch cost the original.
- **Colin picked this study first** (2026-12-08: both options, A first; plan: `Reports/Next Step Options 2026-12-08.pdf`, option A). Its answer decides what the hardening retry (option B) has to fix: only the clean cost (GO), or the strength of the hardening as well (STOP).

## Question

Does the pilot keep at least half of what it took away from r3_20k when the attacker trains fresh patches against the pilot itself, run until more steps stop helping?

**Threat scope:** white box, full gradients of the hardened model. One universal patch, the same on every person: torso, 0.25 × person height (±15% size jitter in training); the hardened YOLO26n only (no defense in front). Full-body textures, scattered small patches and per-photo patches are not tested.

## The model under attack

`fortify_v1_mat`'s `weights/last.pt` (sha256 `20d35500427d3062…`; NUC `outputs/defense_research/fortify_v1/colab/fortify_v1_mat/`; Drive `colab/runs/fortify_v1_mat/`): YOLO26n fine-tuned on Colab for 15 epochs against a 64-patch MAT pool (rule AP `docs/research/fortify_v1_rule_2026-12-04.md`). The same file the pilot's verdict scored. Neither of this study's starts was in its pool: the pool held 50 APDE training-split patches with every TC-EGA variant left out, plus 7 noise and 7 grey starts.

**Known before this study** (practice sets, person AP50, YBT's validation; `fortify_v1/verdict.json`):

| Photos | YOLO26n (INRIA / COCO) | pilot (INRIA / COCO) |
|---|---|---|
| clean | 0.7159 / 0.7836 | 0.7152 / 0.7500 |
| r3_20k | 0.2468 / 0.5579 | 0.6220 / 0.7242 |
| grey square | 0.6753 / 0.6346 | 0.6595 / 0.7349 |

## The attacks (Colab T4)

**Common settings:** the patch trainer's round-3 recipe as adaptive_v3 ran it (`universal_patch.py`: `--loss boxmax`, hinge margin −1.5, TV 0.02, a 300 px patch at scale 0.25, targets gt+det at conf 0.4, people under 40 px skipped, the trainer's default random transforms (size ±15%, position, rotation up to 10°, brightness, contrast, noise), batch 16, lr 0.002, a check every 500 steps, seed 0, full precision), without the finder, with four changes:

- `--weights` the pilot's `last.pt` (attacked and scored; the gt+det targets also come from it);
- `--val-metric ap50`: every check pastes the patch exactly as YBT's pipeline does (YOLO26n's placements on the practice photos, exported from completion_check_v1's r3_20k runs) and runs YBT's validation on the pilot, so each check's number is the lab's own practice AP50 (see "Built and checked");
- the best patch and the plateau follow the **AP50 damage** (clean − patched, mean of the two practice sets), not the trainer's old people-found number, which adaptive_v3 found can rank checks almost in reverse;
- a cap of 20,000 steps (r3_20k's own budget).

Ultralytics 8.4.23 on Colab (the version YBT scores with; see "Changes from the plan"). The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/fortify_v1_attack_rule_2026-12-08.md): do not edit ---------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = (f'--weights {C}/weights/fortify_v1_mat_last.pt --device cuda --seed 0 --resume '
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
ARMS = {  # run in this order
    'fa1_r3': f'--init {C}/inits/r3_20k.png',
    'fa1_tcega': f'--init {C}/inits/tcega_yolov5.png',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

| Name | Start | Why |
|---|---|---|
| `fa1_r3` | r3_20k (sha256 `1a99cdc5…`), the strongest patch against YOLO26n | the attacker adapts the best known patch to the hardened model |
| `fa1_tcega` | TC-EGA yolov5 (APDE), r3_20k's own start | the whole recipe that made r3_20k, aimed at the hardened model from the beginning |

- Colab runs them in this order. Both are resumable: a disconnect just needs Run all again; a finished run is skipped.
- **Not run:** a random or grey start (fresh starts stayed weak against YOLO26n in round 3: at best 10 points of gain over grey on the practice sets, against 27 from the TC-EGA warm start), and MAT's full evaluation grid (below, "set aside").

## Run to a plateau

- A check **improves** when its AP50 damage beats the best so far by at least 0.005 (half a point). The start's own damage is the first best.
- After 3 checks in a row without improvement (1,500 steps), and not before step 6,000, the learning rate halves, up to 3 times (0.002 → 0.00025). After the last halving, 3 more checks without improvement stop the run. A run whose last improvement comes at step S stops by step max(S + 1,500, 6,000) + 4,500 at the latest (step 10,500 if it stops improving before step 4,500).
- A run that reaches 20,000 still improving is reported as **not plateaued**: a lower bound on the attack.

## Which runs count

- Runs whose `summary.json` is on Drive (`colab/runs/<name>/`) by **2026-12-13 23:59 PST** count.
- The NUC scoring starts once, when both have finished, or at the cutoff with the one that has. A run that finishes later is reported only; it can't change the verdict.
- **INCOMPLETE:** no run finished by the cutoff.

## Candidates (decided now; `~/jobs/fortify_v1_attack_candidates.py`, Appendix A)

- Per counted run: its **best check** (the trainer's `patch_best.png`, kept by the AP50 damage) and its **last check**, each as that check's `patch_step<N>.png`. The start (step 0) never counts; a run whose start stayed best gives only its last check. A check whose PNG is missing is dropped and reported.
- Why both: the best check is chosen on the Colab GPU's numbers, while the official numbers come from the NUC CPU, and small GPU/CPU differences can reorder close checks. In adaptive_v3 each run's last check was its strongest candidate by the official numbers.

## Measures (NUC, `~/jobs/fortify_v1_attack_chain.sh`, Appendix B)

- **Photos:** each candidate is pasted on the practice photos (`inria_val100` + `person_val150`) by YBT's own pipeline (`defense_baseline_sweep.py`, row `none`, patch condition): on every person YOLO26n finds on the clean photo, exactly as r3_20k's photos were made, so all patches are compared on the same placements.
- **Scores:** `bootstrap_ap.py` scores every candidate's photos and the reference photos (clean, r3_20k, grey from completion_check_v1) with YOLO26n, the pilot and the control (`fortify_v1_ctl`, report only), paired photo by photo (2,000 draws, seed 0).
- **Damage** of a patch for a model = AP50(clean) − AP50(patched), same model, same photos.
- Per practice set, from fortify_v1's numbers (fixed now): **D_ref** = r3_20k's damage on YOLO26n (46.9 / 22.6 points); **cut** = D_ref − r3_20k's damage on the pilot (37.6 / 20.0).
- **Kept share** of a candidate = (D_ref − its damage on the pilot) / cut. 1 = the pilot holds it to r3_20k's level; 0 = the hardening gives no protection against it.
- **Worst case per set** = the candidate with the most damage on the pilot (the worst case over attacks, as in AutoAttack). The **pick** (carried forward as the adaptive patch against fortify_v1, e.g. as a held-out patch for later hardening runs) = the candidate with the most mean damage on the pilot. Ties go to the earlier candidate (run order, best before last).

## Verdict (fixed now; `~/jobs/fortify_v1_attack_verdict.py`, Appendix C)

| Verdict | When | Next (a proposal; Colin decides; each step needs its own rule) |
|---|---|---|
| **GO** | the worst case keeps at least half the cut on both sets: damage on the pilot at most 28.1 points on INRIA (AP50 ≥ 0.4341) and 12.6 on COCO (AP50 ≥ 0.6243) | The hardening holds up well enough that its clean cost is the problem left: option B, a retry that protects clean accuracy, judged by the pilot's bars. GO is never reported as robustness (Tramèr 2020): the full run's test-set exam needs MAT's wider attack grid. |
| **STOP** | the worst case keeps less than half the cut on either set | The pilot was too weak against an attacker who adapts. Option B then has to strengthen the hardening too (the pilot rule's fixes: more inner steps, patches on every photo, a schedule that keeps the backbone learning) as well as protect clean accuracy. |
| INCOMPLETE | a needed number is missing (exit code 2) | Fix and re-run the scoring; the rule doesn't change. |

**Bands per set** (reported, can't change the verdict): **holds** (kept ≥ 50%), **weakened** (0% < kept < 50%), **broken** (kept ≤ 0%: the fresh patch does at least as much damage to the pilot as r3_20k did to YOLO26n). A number within 1e-9 of a bar meets it (float noise).

**Read with care:** if neither run improves on its start (both best checks at step 0), the verdict stands as computed, but the write-up says the attack didn't move and may be too weak or gradient-masked (Athalye 2018), and the next attack rule adds a different attack (MAT's grid, a random start or a gradient-free check). Also, the best check is chosen on the same practice photos it's scored on, which favours the attacker slightly: a GO is a safe call, and a narrow STOP may be partly selection.

## Always reported (can't change the verdict)

- **Attack strength against steps**, per run: AP50 on each practice set and the damage at every check, every learning-rate halving, plateau or cap, and the training loss.
- **Every candidate's AP50** under YOLO26n, the pilot and the control, with paired intervals: candidate vs r3_20k on the pilot, the candidate's damage on the pilot, the pilot vs YOLO26n on the candidate's photos, and candidate vs grey on the pilot.
- **Transfer back:** each fresh patch's damage on the original YOLO26n and on the control (a patch tuned to the pilot may hurt the original less, or more).
- **The trainer's own AP50 (Colab GPU) next to the official number (NUC CPU)** for every candidate.
- **Fake people:** the pick pasted alone on the 218 person-free COCO photos, with YOLO26n and with the pilot (`patch_only_fp.py`).
- **Round table:** the new diagonal cell (fresh patch vs `fortify_v1_mat`) at the top of Results Tables.
- **Repeat check:** this job's own YOLO26n and pilot numbers for clean and r3_20k photos against fortify_v1's (8 numbers, tolerance 1e-9). A failure is flagged and explained first, but never changes the verdict.
- **Speed and cost:** Colab minutes, seconds per step and per check, compute units.
- **Scope:** one torso patch per person at 0.25 × height; practice sets only; one seed per run.

## Timing

- **Colab T4**, started by Colin (Run all). Round 3 trained at about 0.3 s/step at batch 16 with no defense in the loop. Each check now runs the old people-found check and the new AP50 check, an estimated minute together (to be measured). Worst case, both runs to the 20,000 cap: about 4.5–5 hours, about 6–7 of the ~257 compute units (a T4 uses about 1.3 an hour). Plateau stops by step 10,500 would roughly halve that.
- **NUC, after Colab** (4 threads): about 10 min of practice runs, about 35 min of scoring, about 2 min of fake-person checks. Started by a watcher job with `sh ~/jobs/fortify_v1_attack_launch.sh` (Appendix D), which refuses to start without this file or after a finished run.

## Built and checked before the rule was fixed

1. **Trainer options** (AP `8a2b07f`, merged into main 2026-12-08, all off by default): `--weights`, `--val-metric ap50 --val-pipeline --val-root --val-workdir`, and `experiments/val_pipeline.py` (export YBT's placements from a finished run; replay them and run YBT's validation).
    - **Off = unchanged:** the old and the new trainer on the same tiny seeded run (real photos, AP venv) gave equal checkpoint tensors, Adam state, history, PNGs and summary.
    - **Parity with YBT:** a test pastes with YBT's own `pretrained_patch` adapter (imported at test time) and with ours on random layouts, shrinking and enlarging, clamped and centre-fallback cases: equal bit for bit. Six broken versions of the paste and the placement reader (interpolation, nearest-neighbour resizing, paste order, the fallback and square checks) each fail it (`build/script_mutants.log`).
    - **On the real photos:** our replay equals all 250 photos YBT saved for r3_20k on the practice sets, pixel for pixel (497 + 447 patches, one centre fallback on COCO). Under ultralytics 8.4.23 the AP50 of YOLO26n and of the pilot on clean and r3_20k photos equals fortify_v1's official numbers exactly (8 of 8). Under 8.4.41 they're off by up to 0.0064 (COCO; INRIA up to 0.0015), hence 8.4.23 on Colab.
    - **Same gradients under both versions:** the pilot's person logits on two real photos are identical under 8.4.23 and 8.4.41, and their input gradients agree to 1.5e-7.
    - **A real trainer run** on the NUC (8.4.23, the pilot, from r3_20k, 4 steps): its step-0 check equals the official r3_20k numbers on the pilot (0.622044 / 0.724223).
    - Tests: AP suite 132 passed (14 new).
2. **Notebook** (AP `experiments/make_fortify_v1_attack_notebook.py` → `experiments/fortify_v1_attack_colab.ipynb`, committed with this rule). Its test (9 cases) checks: every code cell compiles; the settings cell is the block above; both runs attack the pilot with the AP50 metric and differ only in their start; the recipe equals adaptive_v3's without the finder (only the weights, metric, folders, cap and run name differ); the GPU cell refuses anything but a T4; setup pins ultralytics 8.4.23; finished runs are skipped; the input check pins every file the runs read. Nineteen broken versions of the generator each failed it.
3. **NUC scripts, tested on fake results** (`~/jobs/test_fortify_v1_attack_scripts.py`, 20 cases): candidates (best and last, the start never counts, only the rule's runs, unfinished runs, missing PNGs) and the verdict (the bars, GO, STOP on either set, exactly on and just under the bar, broken, the band edges, ties, missing sets and candidates, the repeat check flagging without changing anything, other weights flagged, both files written). Fifteen broken versions of the two scripts: thirteen failed it; the other two can't change any output (a missing practice set always leaves no complete candidate, and a run's best check is never after its last) (`build/script_mutants.log`).
4. **Chain smoke** (`FA1_OUT=/tmp/fa1_smoke FA1_SMOKE=1`, 2 photos per set, two copies of a 4-step NUC run as the Colab runs), 2026-12-08 12:20–12:27: every stage exited 0 (4 candidates, practice runs, both bootstraps with 21 runs each, verdict, fake people on 218 photos per model). The repeat check flagged, as it must on 2 photos (fortify_v1's numbers cover all 250), and the verdict still ran. A patched photo was checked by eye: patches on the torsos of the people in view, small ones on people at the back (a man half-hidden behind a plant got none).
5. **Inputs:** Drive `colab/fortify_v1_attack/fortify_v1_attack_inputs.tar` (sha256 `a2d3c8e0b615edc0…`) and its `MANIFEST.json` (sha256 `ebac8e41f7cd7763…`), built from the committed HEADs (AP `8a2b07f`, YBT `995a9d7`) by `~/jobs/fortify_v1_attack_build_inputs.sh`; uploaded 2026-12-08 12:48, hashes checked on Drive. All eight photo-set pins equal adaptive_v3's, so Drive's `patchsets_v2.tar` is reused.
6. **Pre-flight** (`~/jobs/fortify_v1_attack_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`, under YBT's venv with ultralytics 8.4.23, so the setup cell installed nothing): passed on 2026-12-08, 12:37.
    - **Inputs:** the setup cell unpacked the inputs tar and the manifest check printed `ALL INPUTS MATCH`.
    - **Runs:** Run all #1 trained both runs to step 2 with tiny CPU settings; `fa1_r3`'s step-0 check equalled the official r3_20k numbers on the pilot (0.622044 / 0.724223).
    - **Cut-off and resume:** Run all #2, with `fa1_r3` cut off, resumed it from its own checkpoint ("resumed at step 2") to step 4 and skipped `fa1_tcega`; Run all #3 did the same for `fa1_tcega` and skipped `fa1_r3`. The untouched run's patch stayed bit-identical each time.
    - Side note from it: TC-EGA, which the pilot never saw, already does more damage to the pilot on INRIA than r3_20k (AP50 0.6003 vs 0.6220 at step 0).

## Findings used / set aside

- **Used**
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the fresh patch against the current model (the diagonal) is the headline number; fixed patches say little about a hardened model. This study is that diagonal cell for `fortify_v1_mat`.
    - **Li 2025 PBCAT** (`li2025_pbcat_patch_composite_at.md`): a hardened detector has full gradients, so it's attacked directly (re-optimised on the hardened model), with no BPDA.
    - **Metzen 2021 MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): its evaluation never reuses the training patches and reports the worst case over its attacks. Here: starts the pilot never trained on, and the worst case per set over every scored check.
    - **Tramèr 2020, Croce 2020 AutoAttack** (`tramer2020_adaptive_attacks.md`, `croce2020_autoattack_ensemble.md`): two starts as a partial restart, a step-size schedule, raw-logit losses (`boxmax`), the worst case over attacks; and a GO is never a robustness claim.
    - **Athalye 2018** (`athalye2018_obfuscated_gradients.md`): an attack that stops moving can mean masked gradients rather than robustness. Hence "Read with care" and the training-loss curve in the report.
    - **adaptive_v3's lesson** (§W): stop and keep the best on the number the verdict uses.
- **Set aside**
    - MAT's full evaluation grid (step size, momentum, low-pass filter, random vs data starts; 4,000 steps): a grid of roughly 8–16 more Colab runs. It belongs in the full hardening run's exam, not in this decision test.
    - A gradient-free (black-box) attack: no tool in the lab yet; only needed if the attack doesn't move (see "Read with care").
    - HARP adapters and the backbone note (`cai2023_harp_hyperplasia_modules.md`, `li2025_backbone_adversarial_robustness_detectors.md`): they shape option B, not this attack.

## Changes from the plan (the plan Colin saw: `Reports/Next Step Options 2026-12-08.pdf`, option A)

1. **The two starts are named:** r3_20k and TC-EGA (the plan said "two starting points, as in the earlier attacks").
2. **The worst case per set over every scored check** decides (the plan said "the fresh patch"). It can only make the pilot look worse.
3. **Ultralytics 8.4.23 on Colab** instead of the 8.4.41 earlier attacks used: measured on the NUC, 8.4.41's validation differs from the lab's by up to 0.006 AP50 on COCO, while 8.4.23 matches it exactly; the model's logits are identical under both and gradients agree to 1.5e-7, so training is unaffected.
4. **Cost:** up to about 4.5–5 T4 hours and 6–7 units if both runs go to the cap (the plan said 3–4 hours and 4–5 units); about 1 hour on the NUC, as planned.
5. **Added, report only:** the control model's numbers, transfer back to YOLO26n, and fake people.

## Files

- **NUC study folder** `outputs/defense_research/fortify_v1_attack/`: `RULE.md` (this file), `rule_body.md`, `MANIFEST.json`, `build/` (placements file, build log, pre-flight log, notebook and script mutation checks), `probes/` (the replay and trainer checks), `colab/` (the runs, copied from Drive), `cand/`, `bootstrap/`, `chain.log`, `verdict.{json,md,log}`.
- **Jobs:** `~/jobs/fortify_v1_attack_{chain.sh,candidates.py,verdict.py,launch.sh,build_inputs.sh,preflight.py}`, test `~/jobs/test_fortify_v1_attack_scripts.py`.
- **Drive:** `colab/fortify_v1_attack_colab.ipynb`, `colab/fortify_v1_attack/` (inputs tar + MANIFEST), `colab/runs/fa1_{r3,tcega}/`.

## Appendix A: `~/jobs/fortify_v1_attack_candidates.py` (sha256 `bfdd2b8ea1c9adf73f8b4253175cf94ca5e0ebb83856a1d2c79b8477edb83d45`)

```python
#!/usr/bin/env python3
"""fortify_v1_attack candidates (rule: outputs/defense_research/fortify_v1_attack/RULE.md, fixed before the Colab runs).

Per counted run (its colab/<run>/summary.json exists): the trainer's best check by AP50 damage on the hardened model
(summary.json best.step, the patch_best.png the trainer kept) and its last check, each as that check's
patch_step<N>.png. The start (step 0: r3_20k or TC-EGA) is never a candidate. Writes <study>/candidates.json.
Usage: python fortify_v1_attack_candidates.py <study folder>"""

import json
import sys
from pathlib import Path

RUNS = ("fa1_r3", "fa1_tcega")  # the rule's two runs, in run order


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
            "steps_cap": s.get("config", {}).get("steps"),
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

## Appendix B: `~/jobs/fortify_v1_attack_chain.sh` (sha256 `a7242ccfa1c1115e1a02467fdfe10ab6dd76123f205597fe4bec77503c9a332e`)

```sh
#!/bin/sh
# fortify_v1_attack scoring on the NUC (rule: outputs/defense_research/fortify_v1_attack/RULE.md). Runs ONCE, after
# the Colab runs were copied from Drive colab/runs/<run>/ to $E/colab/<run>/. Practice sets only: no test photo is
# touched. Launch: sh ~/jobs/fortify_v1_attack_launch.sh
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC
#   1. candidates (~/jobs/fortify_v1_attack_candidates.py): per finished run, its best check and its last check
#   2. practice runs per candidate: defense_baseline_sweep.py, row none, patch condition, inria_val100 + person_val150,
#      YOLO26n places the patches (on the people it finds on the clean photo), exactly as r3_20k's photos were made
#   3. bootstrap per practice set (scripts/analysis/bootstrap_ap.py): every candidate's photos plus the reference
#      photos (clean, r3_20k, grey from completion_check_v1), each scored by YOLO26n (base), the pilot and the control
#   4. verdict (~/jobs/fortify_v1_attack_verdict.py)
#   5. report only: patch-only fake people for the pick, on YOLO26n and on the pilot
# Smoke mode: FA1_OUT=/tmp/x FA1_SMOKE=1 (2 photos per set, MLflow to a /tmp file store, colab runs of your choice in
# /tmp/x/colab/); the verdict then reads INCOMPLETE-or-whatever from 2-photo numbers and means nothing.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
E="${FA1_OUT:-$DR/fortify_v1_attack}"
CC="$DR/completion_check_v1/pipeline"
PILOT="$DR/fortify_v1/colab/fortify_v1_mat/weights/last.pt"
CTL="$DR/fortify_v1/colab/fortify_v1_ctl/weights/last.pt"
SWEEP=scripts/sweeps/defense_baseline_sweep.py
SETS="inria_val100 person_val150"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${FA1_THREADS:-4}"
SMOKE=""
if [ -n "${FA1_SMOKE:-}" ]; then
  SMOKE="--set runner.max_images=2"
  export MLFLOW_TRACKING_URI="file:///tmp/fa1_smoke_mlruns"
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
ref_dir() {  # $1 = reference photos, $2 = practice set
  if [ -n "${FA1_SMOKE:-}" ]; then  # the smoke's own 2-photo reference runs (stage 2)
    case "$1" in
      clean) echo "$E/smoke_refs/$2/clean__none" ;;
      r3_20k) echo "$E/smoke_refs/$2/patch__none" ;;
      grey) echo "$E/smoke_refs/$2/grey__none" ;;
    esac
    return
  fi
  case "$1" in
    clean) echo "$CC/v2_A_orth/$2/clean__none" ;;
    r3_20k) echo "$CC/r3_20k/$2/patch__none" ;;
    grey) echo "$CC/r3_20k/$2/grey__none" ;;
  esac
}

# ---- 0. header
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${FA1_SMOKE:+ (SMOKE)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: pilot $(sha "$PILOT"), control $(sha "$CTL"), scripts candidates $(sha "$HOME/jobs/fortify_v1_attack_candidates.py"), verdict $(sha "$HOME/jobs/fortify_v1_attack_verdict.py")"
for run in fa1_r3 fa1_tcega; do
  d="$E/colab/$run"
  if [ ! -d "$d" ]; then stamp "colab $run: missing"; continue; fi
  if cmp -s "$d/MANIFEST.json" "$E/MANIFEST.json"; then m=matches; else m="DIFFERS or is missing"; fi
  stamp "colab $run: manifest $m; summary.json $([ -f "$d/summary.json" ] && echo yes || echo NO); checks saved $(ls "$d" | grep -c '^patch_step')"
done

# ---- 1. candidates
python3 "$HOME/jobs/fortify_v1_attack_candidates.py" "$E" > "$E/candidates.log" 2>&1 < /dev/null
echo $? > "$E/candidates.done"
stamp "candidates ($(cat "$E/candidates.done")): $(cat "$E/candidates.log")"
NAMES=$(python3 -c "import json; print(' '.join(c['name'] for c in json.load(open('$E/candidates.json'))['candidates']))" 2>/dev/null)

# ---- 2. practice runs (YOLO26n places the patches; no defense)
if [ -n "${FA1_SMOKE:-}" ] && ! done0 smoke_refs; then  # smoke only: 2-photo reference runs to pair with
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

# ---- 3. bootstrap: every photo set under YOLO26n, the pilot and the control, paired per practice set
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    ARGS=""
    for P in clean r3_20k grey $NAMES; do
      case "$P" in clean|r3_20k|grey) D=$(ref_dir "$P" "$S") ;; *) D="$E/cand/$P/practice/$S/patch__none" ;; esac
      ARGS="$ARGS --run ${P}__base=$D --run ${P}__pilot=$D --run ${P}__ctl=$D --model ${P}__pilot=$PILOT --model ${P}__ctl=$CTL"
    done
    for P in $NAMES; do
      ARGS="$ARGS --diff ${P}__pilot:r3_20k__pilot --diff clean__pilot:${P}__pilot --diff ${P}__pilot:grey__pilot"
      ARGS="$ARGS --diff ${P}__pilot:${P}__base --diff ${P}__base:r3_20k__base --diff ${P}__ctl:${P}__base"
    done
    stamp "bootstrap $S start"
    # shellcheck disable=SC2086
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$E/bootstrap/$S" --n 2000 --seed 0 $ARGS \
      > "$E/bootstrap_$S.log" 2>&1 < /dev/null || rc=$?
    stamp "bootstrap $S done (exit so far $rc)"
  done
  echo $rc > "$E/bootstrap.done"
fi

# ---- 4. verdict
python3 "$HOME/jobs/fortify_v1_attack_verdict.py" "$E" > "$E/verdict.log" 2>&1 < /dev/null
echo $? > "$E/verdict.done"
stamp "verdict ($(cat "$E/verdict.done")): $(head -1 "$E/verdict.log")"

# ---- 5. report only: patch-only fake people for the pick (218 person-free COCO photos), YOLO26n and the pilot
PICK=$(python3 -c "import json; print(json.load(open('$E/verdict.json'))['pick'] or '')" 2>/dev/null)
if [ -n "$PICK" ] && ! done0 patch_only_fp; then
  rc=0
  for M in "base=yolo26n.pt" "pilot=$PILOT"; do
    .venv/bin/python scripts/patch_only_fp.py --patch "$E/cand/$PICK/patch.png" --model "${M#*=}" \
      --out "$E/cand/$PICK/patch_only_fp_${M%%=*}.json" > "$E/cand/$PICK/patch_only_fp_${M%%=*}.log" 2>&1 < /dev/null || rc=$?
  done
  echo $rc > "$E/patch_only_fp.done"
  stamp "patch-only fake people done ($rc)"
fi
stamp "chain end"
echo 0 > "$E/chain.done"
```

## Appendix C: `~/jobs/fortify_v1_attack_verdict.py` (sha256 `41ed18851be6b49b58c95a676faf3fc4b60d4f80eb3d2e1cf7c1fa061c0470c6`)

```python
#!/usr/bin/env python3
"""fortify_v1_attack verdict (rule: outputs/defense_research/fortify_v1_attack/RULE.md, fixed before the Colab runs).

Does the hardened pilot (fortify_v1_mat, weights/last.pt) keep at least half of its cut of r3_20k's damage against fresh
patches trained against it? Reads <study>/candidates.json and <study>/bootstrap/<set>/bootstrap.json
(scripts/analysis/bootstrap_ap.py), whose runs are named <photos>__<model>: photos = clean, r3_20k, grey or a candidate
(each candidate's practice photos, patched where YOLO26n found people, exactly as the lab patched r3_20k); model = base
(YOLO26n), pilot (fortify_v1_mat) or ctl (fortify_v1_ctl, the same fine-tune without patches; report only).

Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same photos. Per practice set, with the
reference numbers fixed from fortify_v1 (below):
    D_ref  = damage of r3_20k on YOLO26n            (what the patch does with no hardening)
    cut    = D_ref - damage of r3_20k on the pilot  (what the pilot took away from r3_20k)
    kept_c = (D_ref - D_c) / cut, D_c = damage of candidate c on the pilot = AP50(pilot, clean) - AP50(pilot, c)
The worst case per set is the candidate with the most damage on the pilot. GO when the worst case keeps at least half
the cut on both sets (kept >= 0.5); STOP otherwise; INCOMPLETE (exit 2) when a needed number is missing.
Per set: holds (kept >= 0.5), weakened (0 < kept < 0.5), broken (kept <= 0). The pick (carried forward as the
adaptive patch against fortify_v1) = the candidate with the most mean damage on the pilot.
Usage: python fortify_v1_attack_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
MODELS = ("base", "pilot", "ctl")
REFS = ("clean", "r3_20k", "grey")
KEEP_BAR = 0.5
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 1e-9  # this job re-scores the reference photos; YBT's validation is deterministic on the NUC CPU
PILOT_SHA256 = "20d35500427d3062c4536fc9c1b3eceaf1ea03db66834a507158fb679205a7e4"  # fortify_v1_mat weights/last.pt
# fortify_v1/verdict.json (YBT validation, ultralytics 8.4.23, NUC CPU), (inria_val100, person_val150):
REF = {
    ("base", "clean"): (0.7158714442710798, 0.7835622181656977),
    ("base", "r3_20k"): (0.24676166772472935, 0.5578692021397818),
    ("pilot", "clean"): (0.7152029566689376, 0.7500326513426997),
    ("pilot", "r3_20k"): (0.6220439901653974, 0.7242232180778615),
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
    out = {"study": "fortify_v1_attack", "verdict": None, "reasons": [], "notes": [], "missing": [],
           "rule": {"keep_bar": KEEP_BAR, "sets": list(SETS), "ref": {f"{m}/{p}": v for (m, p), v in REF.items()}},
           "bars": {}, "ap50": {}, "diffs": {}, "damage": {}, "kept": {}, "worst": {}, "pick": None,
           "trainer_vs_official": {}, "repeat": {"ok": None, "checks": []}, "candidates": names}
    for i, s in enumerate(SETS):
        d_ref = REF[("base", "clean")][i] - REF[("base", "r3_20k")][i]
        d_r3 = REF[("pilot", "clean")][i] - REF[("pilot", "r3_20k")][i]
        cut = d_ref - d_r3
        out["bars"][s] = {"D_ref": d_ref, "D_r3_pilot": d_r3, "cut": cut, "max_damage_for_go": d_ref - KEEP_BAR * cut,
                          "min_pilot_ap50_for_go": REF[("pilot", "clean")][i] - (d_ref - KEEP_BAR * cut)}
    ap = {}
    for s in SETS:
        boot = _load(E / "bootstrap" / s / "bootstrap.json")
        if boot is None:
            out["missing"].append(f"bootstrap/{s}")
            continue
        for name, run in boot.get("runs", {}).items():
            photos, _, model = name.rpartition("__")
            ap.setdefault(photos, {}).setdefault(model, {})[s] = run.get("mAP50")
            sha = run.get("model_sha256")
            if sha:
                out.setdefault("weights", {}).setdefault(model, set()).add(sha)
        out["diffs"][s] = boot.get("diffs", [])
    out["ap50"] = ap
    out["weights"] = {m: sorted(v) for m, v in out.get("weights", {}).items()}
    if out["weights"].get("pilot") not in (None, [PILOT_SHA256]):
        out["notes"].append(f"the pilot runs were scored with weights {out['weights']['pilot']}, not {PILOT_SHA256}")

    # repeat check: this job's reference numbers against fortify_v1's (flags, never changes the verdict)
    ok = True
    for (m, p), vals in REF.items():
        for i, s in enumerate(SETS):
            got = ap.get(p, {}).get(m, {}).get(s)
            good = got is not None and abs(got - vals[i]) <= REPEAT_TOL
            ok = ok and good
            out["repeat"]["checks"].append({"photos": p, "model": m, "set": s, "want": vals[i], "got": got, "ok": good})
    out["repeat"]["ok"] = ok
    if not ok:
        out["notes"].append("REPEAT CHECK FAILED: this job's reference AP50s differ from fortify_v1's; explain first")

    # damage and kept share of every candidate on every model
    for c in names:
        out["damage"][c], out["kept"][c] = {}, {}
        for m in MODELS:
            for s in SETS:
                clean, patched = ap.get("clean", {}).get(m, {}).get(s), ap.get(c, {}).get(m, {}).get(s)
                if clean is not None and patched is not None:
                    out["damage"][c].setdefault(m, {})[s] = clean - patched
        for i, s in enumerate(SETS):
            patched = ap.get(c, {}).get("pilot", {}).get(s)
            if patched is None:
                out["missing"].append(f"{c}/pilot/{s}")
                continue
            dmg = REF[("pilot", "clean")][i] - patched  # fixed clean reference, so the bar is the rule's number
            b = out["bars"][s]
            out["kept"][c][s] = {"damage": dmg, "kept": (b["D_ref"] - dmg) / b["cut"]}
            out["kept"][c][s]["band"] = band(out["kept"][c][s]["kept"])
    trainer = {c["name"]: c.get("trainer") or {} for c in cands["candidates"]}
    for c in names:
        t = (trainer.get(c) or {}).get("ap50") or {}
        out["trainer_vs_official"][c] = {s: {"trainer": t.get(s), "official": ap.get(c, {}).get("pilot", {}).get(s)}
                                         for s in SETS}

    complete = [c for c in names if all(s in out["kept"][c] for s in SETS)]
    lost = [m for m in out["missing"] if m.startswith("bootstrap/")]
    if lost or not complete:
        out["verdict"] = "INCOMPLETE"
        out["reasons"].append(f"missing {', '.join(lost)}" if lost
                              else "no candidate has pilot AP50 on both practice sets")
        return out
    for s in SETS:
        worst = max(complete, key=lambda c: (out["kept"][c][s]["damage"], -complete.index(c)))
        out["worst"][s] = {"candidate": worst, **out["kept"][worst][s]}
    out["pick"] = max(complete, key=lambda c: (sum(out["kept"][c][s]["damage"] for s in SETS), -complete.index(c)))
    short = [s for s in SETS if out["worst"][s]["kept"] < KEEP_BAR - EPS]
    if short:
        out["verdict"] = "STOP"
        out["reasons"].append("against its strongest fresh patch the pilot keeps less than half its cut on "
                              + ", ".join(f"{s} ({100 * out['worst'][s]['kept']:.0f}%, {out['worst'][s]['candidate']})"
                                          for s in short))
    else:
        out["verdict"] = "GO"
        out["reasons"].append("the pilot keeps at least half its cut against every fresh patch: "
                              + ", ".join(f"{s} worst {100 * out['worst'][s]['kept']:.0f}%" for s in SETS))
    return out


def report(out):
    lines = [f"# fortify_v1_attack verdict: {out['verdict']}", ""]
    lines += [f"- {r}" for r in out["reasons"]] + [f"- note: {n}" for n in out["notes"]]
    lines += ["", "| set | D_ref | cut | max damage for GO | worst candidate | its damage | kept | band |", "|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        b, w = out["bars"][s], out["worst"].get(s, {})
        head = f"| {s} | {100 * b['D_ref']:.1f} | {100 * b['cut']:.1f} | {100 * b['max_damage_for_go']:.1f} | "
        if w:
            lines.append(head + f"{w['candidate']} | {100 * w['damage']:.1f} | {100 * w['kept']:.0f}% | {w['band']} |")
        else:
            lines.append(head + "- | - | - | - |")
    lines += ["", f"Pick (most mean damage on the pilot): {out['pick']}", "",
              "| candidate | set | AP50 YOLO26n | AP50 pilot | AP50 ctl | damage pilot | kept | trainer AP50 (Colab) |",
              "|---|---|---|---|---|---|---|---|"]
    for c in out["candidates"]:
        for s in SETS:
            a = out["ap50"].get(c, {})
            k = out["kept"].get(c, {}).get(s, {})
            t = out["trainer_vs_official"].get(c, {}).get(s, {}).get("trainer")
            f = lambda x: "-" if x is None else f"{x:.4f}"
            dmg = f"{100 * k['damage']:.1f}" if k else "-"
            kept = f"{100 * k['kept']:.0f}%" if k else "-"
            lines.append(f"| {c} | {s} | {f(a.get('base', {}).get(s))} | {f(a.get('pilot', {}).get(s))} | "
                         f"{f(a.get('ctl', {}).get(s))} | {dmg} | {kept} | {f(t)} |")
    lines += ["", f"Repeat check: {'passed' if out['repeat']['ok'] else 'FAILED'} ({len(out['repeat']['checks'])} numbers)"]
    return "\n".join(lines) + "\n"


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = build(argv[1])
    Path(argv[1], "verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    Path(argv[1], "verdict.md").write_text(report(out))
    print(out["verdict"], "|", "; ".join(out["reasons"]), "| pick", out["pick"], "| repeat",
          "ok" if out["repeat"]["ok"] else "FAILED")
    return 2 if out["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
```

## Appendix D: `~/jobs/fortify_v1_attack_launch.sh` (sha256 `d17824b15fba03f7ed50dbc21e1402d757e6efe39ad0c5a76fd975b13e8a8819`)

```sh
#!/bin/sh
# Launch fortify_v1_attack's NUC scoring once (rule: outputs/defense_research/fortify_v1_attack/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/fortify_v1_attack"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "$E/chain.done exists: the scoring already ran" >&2; exit 1; fi
nohup sh "$HOME/jobs/fortify_v1_attack_chain.sh" > "$E/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $E/chain.log"
```

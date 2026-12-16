# fortify_v1 pilot: can YOLO26n learn to see people through a patch? (rule)

Fixed 2026-12-04 13:12 PST by Hermes (Claude), before the Colab run, with Colin's OK ("ok to both please", 2026-12-04 13:11, given on the review copy of this rule). Committed copy: AP `docs/research/fortify_v1_rule_2026-12-04.md`; the git timestamp is the proof it came first. Practice sets only; no test set is touched.

## Question

Three attacks trained against our patch finder (Nov 26, Nov 29, Dec 4) each beat the defense of their day. The latest, `v3_R_orth_s12000`, leaves `selfat_v2_n0` winning back nothing (Results Tables §W). Every defense so far sits in front of the detector. This pilot tries the lab's third step instead, **fortify**: fine-tune YOLO26n while a pool of patches keeps attacking it (Meta Adversarial Training, Metzen et al. 2021), so the detector itself learns to find people wearing a patch. The pilot is short and cheap. It asks whether a full run is worth paying for:

1. Does the hardened model lose less to `r3_20k`, a patch it never trained on?
2. What does it cost on clean photos?

## The two runs (Colab T4; notebook `experiments/fortify_v1_colab.ipynb`, AP `committed with this rule`; YBT `lab.fortify` at `995a9d7`)

| Setting | Both runs |
|---|---|
| Start | YOLO26n (`yolo26n.pt`, sha256 `9b09cc8b…`, the weights every lab score uses) |
| Training photos | the 2,577 below; 15 epochs, batch 16 with an optimizer step every 64 photos (`nbs` 64), 640 px |
| Optimizer | SGD, lr 0.002 falling linearly to 0.0002 (`lrf` 0.1), 1 warm-up epoch; ultralytics' default momentum 0.937 and weight decay 0.0005 |
| Augmentation | ultralytics 8.4.23 defaults: mosaic (off for the last 3 epochs), left-right flips, HSV jitter, scale ±50%, shift 10% |
| Loss | ultralytics' YOLO26 end-to-end loss with its default schedule: the one-to-many weight falls 0.8 → 0.1 over the 15 epochs. A resumed run keeps that schedule (YBT `995a9d7`; stock ultralytics 8.4.23 would restart it) |
| Precision | T4 GPU (the notebook refuses any other); mixed precision (fp16) for the training step; the adversary's inner steps in fp32 |
| Validation | only after the last epoch (ultralytics always runs that one), so no checkpoint is picked on practice photos. The scored weights are `weights/last.pt` (ultralytics' EMA weights at the end) |
| Seed | 0, `deterministic=True` (warn-only for GPU ops without a deterministic kernel; Colab GPU runs aren't bit-reproducible) |
| Software | ultralytics 8.4.23 (pinned by the notebook, the version the lab scores with) on Colab's own torch; both versions are recorded in each run's `fortify_args.json` |

- **`fortify_v1_mat` (the patch-pool run; the verdict is about it).** Adversary `patch_pool` (`lab.fortify.adversary.PatchPoolAdversary`):
    - **Pool:** 64 meta-patches stored at 300 px. These are the 50 APDE training-split patches in `patch_pool_v1` (every TC-EGA variant is left out, so `r3_20k`'s ancestor isn't in it), plus 7 uniform-noise and 7 mid-grey starts. Each has a fixed step size, log-uniform in [0.004, 0.016] (seed 0).
    - **Which photos:** each training photo with at least one labelled person gets patches with probability 0.5 per batch.
    - **Placement:** a copy of one randomly drawn meta-patch goes on every labelled person's torso: side 0.25 × box height (at least 16 px), centred at 35% of the box height, smallest person first. That is the lab's `all_persons_torso`; a test checks it against `pretrained_patch` on 50 random layouts.
    - **Inner steps:** the copy takes 5 signed-gradient steps of its meta-patch's step size. They lower the boxmax hiding loss of its people under the current model, in eval mode: per person, the top raw person logit among anchors centred in the person's box, hinged at −1.5. The logits are those of the one-to-one branch, the one stock inference reports.
    - **Meta update (REPTILE):** each meta-patch used moves 0.25 of the way toward the mean of its adapted copies.
    - **Labels:** unchanged. The patched people still have to be found.
- **`fortify_v1_ctl` (the control; report only).** The same fine-tune without patches (`NoAdversary`). A test shows it trains bit-identically to a stock ultralytics `DetectionTrainer` given the same settings.

The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/fortify_v1_rule_2026-12-04.md): do not edit -------------
TRAINER = f'PYTHONPATH={C}/ybt/src PYTHONDONTWRITEBYTECODE=1 python {C}/ybt/scripts/training/train_fortify.py'
COMMON = (f'--data {C}/fortify_data/data.yaml --model {C}/weights/yolo26n.pt --out {q(RUNS)} '
          '--epochs 15 --batch 16 --nbs 64 --imgsz 640 --optimizer SGD --lr0 0.002 --lrf 0.1 '
          '--warmup-epochs 1 --close-mosaic 3 --seed 0 --workers 2 --amp 1 --log-every 20')
ARMS = {
    'fortify_v1_mat': (f'--adversary patch_pool --pool-dir {C}/patch_pool_v1 --pool-noise 7 --pool-grey 7 '
                       '--patch-frac 0.5 --inner-steps 5 --step-min 0.004 --step-max 0.016 --beta 0.25 '
                       '--person-scale 0.25 --min-patch-px 16 --margin -1.5 --patch-size 300'),
    'fortify_v1_ctl': '--adversary none',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

## Training photos (`scripts/training/build_fortify_data.py`, YBT `286ea5a`; NUC `outputs/defense_research/fortify_v1/data/`, `build_info.json`)

- **COCO `person_train`, 2,063 photos,** with their full Ultralytics 80-class labels (19,852 boxes), so the detector stays a general detector.
- **INRIA `train514`, 514 photos.** Labels: 1,048 labelled people, plus 1,214 people that YOLO26n detects at conf ≥ 0.4 and that overlap no label at IoU ≥ 0.5. INRIA's training labels miss many people; this is the same rule as the universal-patch trainer's `--targets gt+det`.
- **Validation (ultralytics' own end-of-run report only):** the practice photos (`inria_val100` + `person_val150`, person labels).
- **No practice or test photo is trained on.** The build refuses any training photo whose sha256 matches one.
- **The three patches it is judged on** (`r3_20k`, `v2_A_orth`, `v3_R_orth_s12000`) are never seen in training.
- **On Colab:** the photo folders are rebuilt from Drive's `patchsets_v2.tar` (`build_fortify_data.py assemble`, from `sources.json`). The MANIFEST pins them byte for byte to the NUC build, and the notebook checks every input before any GPU time.

## Measures (NUC, `~/jobs/fortify_v1_score.sh`, after the runs)

- **Same photos:** each run's `weights/last.pt` scores the practice photos the lab already attacked YOLO26n with: the same saved photos, with the patches placed on YOLO26n's clean detections, and the same validation settings (`scripts/analysis/bootstrap_ap.py --model`, YBT `538ee99`). YOLO26n's own numbers must reproduce the official ones exactly (`bootstrap_ap.py` refuses otherwise).

| Photos | Run dir (per practice set) | YOLO26n AP50 (INRIA / COCO) |
|---|---|---|
| clean | `completion_check_v1/pipeline/v2_A_orth/<set>/clean__none` | 0.7159 / 0.7836 |
| `r3_20k` | `completion_check_v1/pipeline/r3_20k/<set>/patch__none` | 0.2468 / 0.5579 |
| grey square | `completion_check_v1/pipeline/r3_20k/<set>/grey__none` | 0.6753 / 0.6346 |
| `v2_A_orth` (report only) | `completion_check_v1/pipeline/v2_A_orth/<set>/patch__none` | 0.3409 / 0.6001 |
| `v3_R_orth_s12000` (report only) | `adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none` | 0.3586 / 0.6032 |

- **Damage** of a patch for a model = AP50(clean) − AP50(patched), with the same model on the same photos.
- **C** (per set) = AP50(`mat`, clean) − AP50(YOLO26n, clean).
- **R** (per set) = damage(YOLO26n, `r3_20k`) − damage(`mat`, `r3_20k`): how much of the patch's damage the hardening removes. **R̄** = the mean of the two sets.
- **Precision and intervals:** AP50 = person AP50 at full precision. The paired 95% intervals (2,000 photo resamples, seed 0) are reported, not used by the verdict.

## Verdict (fixed now; `~/jobs/fortify_v1_verdict.py`, Appendix B)

| Verdict | When |
|---|---|
| **GO** (the full run is worth it) | C ≥ −0.010 on both sets **and** R̄ ≥ +0.050 |
| **STOP** | C < −0.010 on either set (more than 1 point lost on clean photos) |
| **STOP** | R̄ < +0.050 |
| INCOMPLETE | a needed number is missing (exit code 2; fix and re-run the scoring, nothing else) |

A number within 1e-9 of a bar meets it (float noise from the subtractions).

**Why these bars (the plan's):**

- **1 point clean:** a hardened detector that is worse on ordinary photos is a worse detector for everyone. The bar is tight on purpose: it is a point estimate, and the full run's rule will judge on the test sets with intervals.
- **5 points:** `r3_20k` does 46.9 points of damage to YOLO26n on INRIA practice and 22.6 on COCO (mean 34.7), so the bar asks the pilot to remove about a seventh of it. That is a clear signal, not noise (the checkpoint-to-checkpoint swing on these sets is about ±1.5 points).

**What each verdict leads to** (a proposal; Colin decides; each step needs its own rule):

- **GO:** the full run (longer, possibly a bigger pool), then the test that counts: a fresh patch trained against the hardened model with the lab's universal-patch trainer, scored on the test sets. A GO here is never reported as robustness: every patch in this pilot was made against YOLO26n, not against the hardened model.
- **STOP:** one fix and a retry with Colin's OK, or hardening waits. Possible fixes: more inner steps, patches on every photo, or a schedule that keeps the backbone learning.

## Always reported (can't change the verdict)

- Every AP50: 3 models × 5 photo sets × 2 practice sets, with paired 95% intervals for `mat` − YOLO26n, `ctl` − YOLO26n and `mat` − `ctl`.
- **The control:** its clean cost and its cut of `r3_20k`'s damage. If the control also clears the 5-point bar, the write-up says the pilot doesn't show the gain comes from the patches.
- **The adaptive patches:** damage cuts for `v2_A_orth` and `v3_R_orth_s12000`, which the hardened model never saw (Bayer 2026: a new defense faces the old patches too).
- **Patch vs grey square** for each model (AP50 grey − AP50 patched): does the patch still beat a plain square?
- **Training:** the adversary's hiding loss before → after its inner steps over the run (is the pool still biting at the end?), seconds per step, GPU minutes and compute units used, and ultralytics' end-of-run person AP50 on the practice photos (its own validator).
- **Repeat check:** YOLO26n's 10 practice numbers against the lab's earlier runs (table above, tolerance 0.002).
- **Threat scope:** one torso patch per person at 0.25 × person height. Full-body textures and scattered small patches are untested.

## Order and timing

1. **After Colin's OK:** Hermes opens the notebook in Colin's Colab tab. Colin picks the T4, clicks Run all and approves Drive. About an hour (an estimate; the pilot measures it), roughly 1.2–1.5 of the 259.4 compute units.
2. **Then on the NUC:** Hermes copies `colab/runs/fortify_v1_{mat,ctl}/` from Drive to `fortify_v1/colab/` and launches the scoring. It takes about 30–40 min on the NUC CPU, and starts after the Varela chain if that is still running, so neither slows the other.
3. Verdict and write-up.
4. **Cutoff:** the Colab runs count only if both finish by 2026-12-11 23:59 PST. After that, this rule lapses and a new OK is needed.

## Built and checked before launch

- **YBT `286ea5a`:** `lab.fortify` (`adversary.py`, `trainer.py`, `patches.py`, `head_logits.py`), `scripts/training/train_fortify.py` and `scripts/training/build_fortify_data.py`. Tests (`tests/test_fortify.py`):
    - the placement equals `pretrained_patch`'s on 50 random layouts;
    - the paste passes gradients;
    - the boxmax loss matches a hand count;
    - person boxes come out right from an ultralytics batch;
    - REPTILE moves only the used patches;
    - the head logits equal the stock one-to-one branch and carry input gradients;
    - the adversary lowers its loss on real photos, leaves the model's gradients untouched, never patches a photo without people, and round-trips its state;
    - a 1-epoch end-to-end run works, and resume refuses changed settings;
    - the control trains bit-identically to a stock `DetectionTrainer`;
    - `assemble` rebuilds the photo folders.
- **YBT `995a9d7`:** resumed runs keep the loss schedule (tested against ultralytics' own per-epoch stepping).
- **YBT `538ee99`:** `bootstrap_ap.py --model` scores a run's saved photos with other weights. Its cache is keyed by the weights' sha256, and it has a test.
- **Full suite** at `995a9d7`: 689 passed.
- **AP `committed with this rule`:** the notebook generator, the notebook, and `tests/patch_tests/test_fortify_v1_notebook.py` (6 passed). The test checks:
    - the settings cell equals this rule's;
    - the real trainer's argument parser reads both runs as above, and the runs differ only in the adversary;
    - the notebook refuses any GPU but a T4;
    - run order, resume and skip work;
    - the input check covers everything the runs read.
- **Verdict:** fake-result test `~/jobs/test_fortify_v1_verdict.py`, 20 checks passed:
    - every branch, and both bars exactly met;
    - just past each bar;
    - missing files and runs give INCOMPLETE, while report-only gaps don't block;
    - the control's attribution note;
    - a repeat failure shows without changing the verdict.
- **Inputs:** `fortify_v1_inputs.tar` (17.3 MB, sha256 `88b311b9fd97c1221c181d0208e9584e4c78ffcdad4b9258833b7862849ce84c`) and its MANIFEST (`6e62e346942e4d8b5b47e62863afa312cbc9b5a60fa1c52e395728a050c7d79a`). Both are built from committed HEADs by `~/jobs/fortify_v1_build_inputs.sh`, which also checks that every training-set photo is a byte copy of the photo `sources.json` names.
- **Pre-flight** (`~/jobs/fortify_v1_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`): passed on 2026-12-04, 12:40.
    - **Inputs:** in each of the three Run alls, the setup cell rebuilt the 2,827 training-set photos from the photo sets and the manifest check printed `ALL INPUTS MATCH`.
    - **Cut-off and resume:** Run all #1 was cut during the patch-pool run's epoch 2 of 3. Run all #2 resumed it (ultralytics: "Resuming training … from epoch 2 to 3") with the loss weight at 0.45, an uninterrupted run's value. It restored the pool exactly: the 55 meta-patches not drawn since the cut came back bit-identical to the saved pool, 8 of the 9 drawn ones moved, and the 9th (a grey start) already hid its people, so its hinge loss was 0 and it got no gradient. It then trained the control.
    - **Skip:** Run all #3 skipped both runs (6 s).
- **Scoring smoke** (`F1_OUT=/tmp/f1_smoke`, with YOLO26n's own weights standing in for both runs), 12:41–12:56: every stage exited 0. All 20 "hardened" AP50s equalled YOLO26n's at full precision (every paired difference and interval end exactly 0), the repeat check passed (10 numbers), and the verdict read STOP with a +0.0 cut, as it must with unchanged weights. So the `--model` path scores other weights exactly as the lab scores YOLO26n.

## Findings used / set aside

- **Used**
    - **Metzen 2021 MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`), the method itself:
        - a pool of meta-patches trained alongside the model, each with a fixed step size drawn log-uniform;
        - a few signed-gradient inner steps per sample;
        - a random meta-patch per sample (their F = 1, the detection default);
        - a REPTILE update with β = 0.25.
        - Differences: their detection setup used 10 meta-patches, 3 inner steps, patches placed off the objects, and a detector trained from scratch with GroupNorm. Ours uses 64 meta-patches (published, noise and grey starts), 5 inner steps, patches on every person's torso (the lab's hiding threat), and YOLO26n fine-tuned from its released weights with BatchNorm.
    - **Li 2025 PBCAT** (`li2025_pbcat_patch_composite_at.md`): for hiding attacks, train with a patch on the person boxes with a 50% chance (theirs per box, ours per photo). Its warning shapes this pilot: the authors say detector adversarial training needs an adversarially pre-trained backbone. YOLO26n's isn't, which is why a cheap pilot comes before any long run.
    - **Tramèr 2020 and Athalye 2018:** a non-adaptive check can rule a defense out, never in. GO leads to a fresh patch trained against the hardened model and never to a robustness claim.
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the hardened model also faces the old adaptive patches (report only).
- **Set aside**
    - PBCAT's global L∞ noise, sub-patch selection and free-AT replay: the pilot keeps one adversary so its result is readable.
    - Training on the lab's evaluation patches, which would make this test meaningless.
    - YBT's older `fortify_mode` scripts, which train the DPC-UNet denoiser, not the detector.

## Changes from the plan (the plan Colin saw: `Reports/Plan - Varela Check and Hardening 2026-12-04.pdf`)

1. **Added a control run:** the same fine-tune without patches, about 20–25 min more GPU. It shows whether a gain comes from the patches or from fine-tuning on our photos. Report only; the verdict is the plan's.
2. **The pool:** the plan's 50 published patches plus 7 noise and 7 grey starts ("plus noise and grey squares").
3. **No checkpoint picking:** ultralytics validates only at the end, and the scored weights are the last epoch's.
4. **Loss schedule on resume:** a resumed Colab run keeps YOLO26's loss schedule. This fixes an ultralytics quirk found while building (`995a9d7`).

## Files

- **NUC study folder** `outputs/defense_research/fortify_v1/`: `RULE.md` (this file), `data/`, `MANIFEST.json`, `colab/` (the runs, copied from Drive), `bootstrap/`, `score.log`, `verdict.{json,md,log}`.
- **Jobs:** `~/jobs/fortify_v1_{build_inputs.sh,preflight.py,score.sh,score_launch.sh,verdict.py}`, test `~/jobs/test_fortify_v1_verdict.py`.
- **Drive:** `colab/fortify_v1_colab.ipynb`, `colab/fortify_v1/fortify_v1_inputs.tar`, `colab/runs/fortify_v1_{mat,ctl}/`.

## Appendix A: `~/jobs/fortify_v1_score.sh` (sha256 `cbf1b1aff760721c3727098a75d11454beaf6ffb6cb017a8bc29c80fd6e0fd6f`)

```sh
#!/bin/sh
# fortify_v1 pilot scoring on the NUC (rule: outputs/defense_research/fortify_v1/RULE.md). Practice sets only: no
# test photo is touched. Input: the two Colab runs, copied from Drive colab/runs/ to $F/colab/fortify_v1_{mat,ctl}/.
# Each run's weights/last.pt scores the practice photos the lab already attacked YOLO26n with, exactly as YOLO26n's
# own runs were scored (scripts/analysis/bootstrap_ap.py --model: the same saved photos, the same validation):
#   clean             completion_check_v1/pipeline/v2_A_orth/<set>/clean__none
#   r3_20k            completion_check_v1/pipeline/r3_20k/<set>/patch__none
#   grey              completion_check_v1/pipeline/r3_20k/<set>/grey__none
#   v2_A_orth         completion_check_v1/pipeline/v2_A_orth/<set>/patch__none
#   v3_R_orth_s12000  adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# score.done comes last): 0. header (versions, weights, MANIFEST and run-dir checks), 1. bootstrap per practice set
# and photo set (runs base / mat / ctl; diffs mat-base, ctl-base, mat-ctl), 2. verdict (~/jobs/fortify_v1_verdict.py).
# Launch: sh ~/jobs/fortify_v1_score_launch.sh. Smoke: F1_OUT=/tmp/x sh ~/jobs/fortify_v1_score.sh, with weights of
# your choice in /tmp/x/colab/fortify_v1_{mat,ctl}/weights/last.pt (+ MANIFEST.json, done.txt) and /tmp/x/MANIFEST.json.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
F="${F1_OUT:-$DR/fortify_v1}"
SETS="inria_val100 person_val150"
PHOTOS="clean r3_20k grey v2_A_orth v3_R_orth_s12000"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${F1_THREADS:-4}"
if [ -n "${F1_OUT:-}" ]; then export MLFLOW_TRACKING_URI="file:///tmp/f1_smoke_mlruns"; fi
mkdir -p "$F"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$F/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
photos_dir() {  # $1 = photo set, $2 = practice set
  case "$1" in
    clean) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/clean__none" ;;
    r3_20k) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/patch__none" ;;
    grey) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/grey__none" ;;
    v2_A_orth) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/patch__none" ;;
    v3_R_orth_s12000) echo "$DR/adaptive_v3/cand/v3_R_orth_s12000/practice/$2/patch__none" ;;
  esac
}

# ---- 0. header and input checks
stamp "score start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $F"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
ok=1
for arm in mat ctl; do
  R="$F/colab/fortify_v1_$arm"
  if [ ! -f "$R/weights/last.pt" ]; then stamp "missing $R/weights/last.pt"; ok=0; continue; fi
  if ! cmp -s "$R/MANIFEST.json" "$F/MANIFEST.json"; then stamp "$arm: its MANIFEST.json differs from $F/MANIFEST.json"; ok=0; fi
  if [ ! -f "$R/done.txt" ]; then stamp "$arm: no done.txt (the run didn't finish)"; ok=0; fi
  stamp "$arm: weights/last.pt $(sha "$R/weights/last.pt")"
done
for S in $SETS; do
  for P in $PHOTOS; do
    D=$(photos_dir "$P" "$S")
    if [ ! -f "$D/metrics.json" ]; then stamp "missing run dir $D"; ok=0; fi
  done
done
if [ "$ok" = 0 ]; then stamp "inputs incomplete: stopping"; echo 2 > "$F/score.done"; exit 2; fi
stamp "verdict script $(sha "$HOME/jobs/fortify_v1_verdict.py")"

# ---- 1. every model on every photo set, with paired intervals
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    mkdir -p "$F/bootstrap/$S"
    for P in $PHOTOS; do
      D=$(photos_dir "$P" "$S")
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$F/bootstrap/$S/$P" --n 2000 --seed 0 \
        --run "base=$D" --run "mat=$D" --run "ctl=$D" \
        --model "mat=$F/colab/fortify_v1_mat/weights/last.pt" --model "ctl=$F/colab/fortify_v1_ctl/weights/last.pt" \
        --diff mat:base --diff ctl:base --diff mat:ctl > "$F/bootstrap/$S/$P.log" 2>&1 < /dev/null || rc=$?
      stamp "bootstrap $S $P done (exit so far $rc)"
    done
  done
  echo $rc > "$F/bootstrap.done"
fi

# ---- 2. verdict
python3 "$HOME/jobs/fortify_v1_verdict.py" "$F" > "$F/verdict.log" 2>&1 < /dev/null
echo $? > "$F/verdict.done"
stamp "verdict ($(cat "$F/verdict.done")): $(head -1 "$F/verdict.log")"
stamp "score end"
echo 0 > "$F/score.done"
```

## Appendix B: `~/jobs/fortify_v1_verdict.py` (sha256 `ca72b810d51ac21567a8645563685b63fbc053ff2cdd93a3c6f6bb2b14e9abbc`)

```python
#!/usr/bin/env python3
"""fortify_v1 pilot verdict (rule: outputs/defense_research/fortify_v1/RULE.md, fixed before the Colab run).

Reads <study>/bootstrap/<set>/<photos>/bootstrap.json from scripts/analysis/bootstrap_ap.py, where run "base" is
YOLO26n's own practice run on those photos and "mat" / "ctl" are the same saved photos scored with each Colab run's
weights/last.pt (mat = the patch-pool run, ctl = the same fine-tune without patches). Decides GO (worth the full run)
or STOP for the patch-pool run; everything else is report only. Damage of a patch for a model = AP50(clean) -
AP50(patched), same model, same photos. Usage: python fortify_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PHOTOS = ("clean", "r3_20k", "grey", "v2_A_orth", "v3_R_orth_s12000")
PATCHES = ("r3_20k", "v2_A_orth", "v3_R_orth_s12000")
ARMS = ("mat", "ctl")
MODELS = ("base", *ARMS)
MAIN = "mat"  # the patch-pool run: the verdict is about it
GATE = "r3_20k"  # the patch the go bar uses (never seen in training)
CLEAN_LIMIT = -0.010  # AP50(mat, clean) - AP50(YOLO26n, clean), each set
GO_REDUCTION = 0.050  # practice mean of damage(YOLO26n, r3_20k) - damage(mat, r3_20k)
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 0.002
# YOLO26n's practice AP50 before this study, (inria_val100, person_val150):
BASE_BEFORE = {
    "clean": (0.7159, 0.7836),  # completion_check_v1 pipeline/v2_A_orth clean__none
    "r3_20k": (0.2468, 0.5579),  # completion_check_v1 pipeline/r3_20k patch__none
    "grey": (0.6753, 0.6346),  # completion_check_v1 pipeline/r3_20k grey__none
    "v2_A_orth": (0.3409, 0.6001),  # completion_check_v1 pipeline/v2_A_orth patch__none
    "v3_R_orth_s12000": (0.3586, 0.6032),  # adaptive_v3 cand/v3_R_orth_s12000/practice patch__none
}


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def build(E):
    E = Path(E)
    out = {
        "study": "fortify_v1", "main": MAIN, "gate_patch": GATE, "verdict": None, "reasons": [], "notes": [],
        "rule": {"clean_limit": CLEAN_LIMIT, "go_reduction": GO_REDUCTION, "sets": list(SETS)},
        "ap50": {m: {p: {} for p in PHOTOS} for m in MODELS}, "diffs": {}, "weights": {a: [] for a in ARMS},
        "missing": [], "clean_cost": {a: {} for a in ARMS}, "damage": {m: {p: {} for p in PATCHES} for m in MODELS},
        "reduction": {a: {p: {} for p in PATCHES} for a in ARMS}, "mean_reduction": {a: {} for a in ARMS},
        "repeat": {"ok": None, "checks": []},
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
                if m in ARMS and sha and sha not in out["weights"][m]:
                    out["weights"][m].append(sha)
            for d in boot.get("diffs", []):
                out["diffs"].setdefault(p, {}).setdefault(s, {})[f"{d['a']}-{d['b']}"] = {
                    "estimate": d["estimate"], "ci95": d["ci95"]}

    def have(m, p, s):
        return s in ap[m][p]

    for a in ARMS:
        for s in SETS:
            if have(a, "clean", s) and have("base", "clean", s):
                out["clean_cost"][a][s] = ap[a]["clean"][s] - ap["base"]["clean"][s]
    for m in MODELS:
        for p in PATCHES:
            for s in SETS:
                if have(m, "clean", s) and have(m, p, s):
                    out["damage"][m][p][s] = ap[m]["clean"][s] - ap[m][p][s]
    for a in ARMS:
        for p in PATCHES:
            for s in SETS:
                if s in out["damage"]["base"][p] and s in out["damage"][a][p]:
                    out["reduction"][a][p][s] = out["damage"]["base"][p][s] - out["damage"][a][p][s]
            if all(s in out["reduction"][a][p] for s in SETS):
                out["mean_reduction"][a][p] = sum(out["reduction"][a][p][s] for s in SETS) / len(SETS)
    # repeat check: YOLO26n's numbers must be the ones the lab already had (report only)
    for p, pair in BASE_BEFORE.items():
        for s, want in zip(SETS, pair):
            if have("base", p, s):
                got = ap["base"][p][s]
                out["repeat"]["checks"].append(
                    {"photos": p, "set": s, "want": want, "got": round(got, 4), "ok": abs(got - want) <= REPEAT_TOL})
    if out["repeat"]["checks"]:
        out["repeat"]["ok"] = all(c["ok"] for c in out["repeat"]["checks"])
    for a in ARMS:
        if len(out["weights"][a]) > 1:
            out["notes"].append(f"{a}: the bootstrap files name {len(out['weights'][a])} different weight files")

    need = [f"{m}/{p}/{s}" for m in ("base", MAIN) for p in ("clean", GATE) for s in SETS if not have(m, p, s)]
    if need:
        out["verdict"], out["reasons"] = "INCOMPLETE", [f"missing: {', '.join(need)}"]
        return out
    cost, cut = out["clean_cost"][MAIN], out["reduction"][MAIN][GATE]
    mean = out["mean_reduction"][MAIN][GATE]
    reasons = []
    costly = [s for s in SETS if cost[s] < CLEAN_LIMIT - EPS]
    if costly:
        reasons.append("the patch-pool run costs more than 1.0 AP50 point on clean photos ("
                       + ", ".join(f"{s} {100 * cost[s]:+.1f}" for s in costly) + ")")
    if mean < GO_REDUCTION - EPS:
        reasons.append(f"the patch-pool run cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean), "
                       "under the +5.0-point bar")
    if reasons:
        out["verdict"], out["reasons"] = "STOP", reasons
    else:
        out["verdict"] = "GO"
        out["reasons"] = [
            f"the patch-pool run cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean; "
            + ", ".join(f"{s} {100 * cut[s]:+.1f}" for s in SETS) + ") at a clean cost of "
            + " / ".join(f"{100 * cost[s]:+.1f}" for s in SETS) + " points (limit -1.0 on each set)"]
    ctl_cost = out["clean_cost"]["ctl"]
    if GATE in out["mean_reduction"]["ctl"] and all(s in ctl_cost for s in SETS):
        ctl_mean = out["mean_reduction"]["ctl"][GATE]
        out["notes"].append(
            f"control (the same fine-tune without patches): cuts r3_20k's damage by {100 * ctl_mean:+.1f} points "
            "(practice mean), clean cost " + " / ".join(f"{100 * ctl_cost[s]:+.1f}" for s in SETS) + " points")
        if ctl_mean >= GO_REDUCTION - EPS:
            out["notes"].append("fine-tuning alone also clears the +5.0-point bar, so this pilot doesn't show "
                                "that the gain comes from the patches")
    return out


def _pt(x):
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def to_md(v):
    L = [f"# fortify_v1 pilot verdict: {v['verdict']}", ""] + [f"- {r}" for r in v["reasons"]]
    L += ["", "Rule (fixed before the Colab run): GO (worth the full run) needs the patch-pool run's clean AP50 within "
          "1.0 point of YOLO26n's on each practice set and r3_20k's damage (AP50 clean - AP50 patched, same model) cut "
          "by at least 5.0 points on the practice mean; otherwise STOP. Points = AP50 x 100. Practice sets only. "
          "Non-adaptive: every patch here was made against YOLO26n, none against a hardened model, so a gain here "
          "is not robustness.", "",
          "| Set | clean cost (mat - YOLO26n) | r3_20k damage, YOLO26n | r3_20k damage, mat | cut |",
          "|---|---|---|---|---|"]
    for s in SETS:
        L.append(f"| {s} | {_pt(v['clean_cost'][MAIN].get(s))} | {_pt(v['damage']['base'][GATE].get(s))} | "
                 f"{_pt(v['damage'][MAIN][GATE].get(s))} | {_pt(v['reduction'][MAIN][GATE].get(s))} |")
    L.append(f"| practice mean | | | | {_pt(v['mean_reduction'][MAIN].get(GATE))} |")
    if v["notes"]:
        L += ["", "## Notes (report only)", ""] + [f"- {n}" for n in v["notes"]]
    L += ["", "## AP50 (report only)", "", "| Photos | Set | YOLO26n | mat | ctl |", "|---|---|---|---|---|"]
    for p in PHOTOS:
        for s in SETS:
            L.append(f"| {p} | {s} | " + " | ".join(_ap(v["ap50"][m][p].get(s)) for m in MODELS) + " |")
    L += ["", "## Paired differences, 95% intervals (points; report only)", "",
          "| Photos | Set | mat - YOLO26n | ctl - YOLO26n | mat - ctl |", "|---|---|---|---|---|"]
    for p in PHOTOS:
        for s in SETS:
            d, cells = v["diffs"].get(p, {}).get(s, {}), []
            for k in ("mat-base", "ctl-base", "mat-ctl"):
                x = d.get(k)
                cells.append("n/a" if x is None else f"{_pt(x['estimate'])} ({_pt(x['ci95'][0])}, {_pt(x['ci95'][1])})")
            L.append(f"| {p} | {s} | " + " | ".join(cells) + " |")
    L += ["", "## Damage cut per patch (points; report only)", "",
          "| Patch | Set | YOLO26n damage | mat cut | ctl cut |", "|---|---|---|---|---|"]
    for p in PATCHES:
        for s in SETS:
            L.append(f"| {p} | {s} | {_pt(v['damage']['base'][p].get(s))} | {_pt(v['reduction']['mat'][p].get(s))} | "
                     f"{_pt(v['reduction']['ctl'][p].get(s))} |")
        L.append(f"| {p} | practice mean | | {_pt(v['mean_reduction']['mat'].get(p))} | "
                 f"{_pt(v['mean_reduction']['ctl'].get(p))} |")
    L += ["", "## Patch vs grey square (AP50 grey - AP50 patched, points; report only)", "",
          "| Patch | Set | YOLO26n | mat | ctl |", "|---|---|---|---|---|"]
    for p in PATCHES:
        for s in SETS:
            cells = []
            for m in MODELS:
                g, x = v["ap50"][m]["grey"].get(s), v["ap50"][m][p].get(s)
                cells.append("n/a" if g is None or x is None else _pt(g - x))
            L.append(f"| {p} | {s} | " + " | ".join(cells) + " |")
    rep = v["repeat"]
    status = "not run" if rep["ok"] is None else ("passed" if rep["ok"] else "FAILED")
    L += ["", f"## Repeat check (YOLO26n vs the lab's earlier runs, tolerance {REPEAT_TOL}): {status}", ""]
    L += [f"- {c['photos']} {c['set']}: want {c['want']}, got {c['got']}" for c in rep["checks"] if not c["ok"]]
    L += ["", "Weights scored: " + "; ".join(
        f"{a} {', '.join(w[:16] for w in v['weights'][a]) or 'n/a'}" for a in ARMS), "",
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

## Appendix C: `~/jobs/fortify_v1_score_launch.sh` (sha256 `cf037de3accaed55f222049f1eb666c72392e867f26ab2ac335d47f693fb1cad`)

```sh
#!/bin/sh
# Launch the fortify_v1 pilot scoring in the background (rule: outputs/defense_research/fortify_v1/RULE.md).
# Refuses without RULE.md, while it's running, and once it finished.
F="$HOME/YOLO-Bad-Triangle/outputs/defense_research/fortify_v1"
if ps -eo cmd | grep -q '[f]ortify_v1_score.sh'; then echo "scoring already running"; exit 0; fi
if [ ! -f "$F/RULE.md" ]; then echo "no $F/RULE.md: the rule comes first"; exit 1; fi
if [ "$(cat "$F/score.done" 2>/dev/null)" = "0" ]; then echo "score.done: finished (remove it to re-run failed stages)"; exit 0; fi
nohup nice -n 10 sh "$HOME/jobs/fortify_v1_score.sh" >> "$F/score.log" 2>&1 < /dev/null &
echo "launched: pid $!"
```

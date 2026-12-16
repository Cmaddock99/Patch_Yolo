# blend_check_v1: does a weight blend of YOLO26n and the hardened model keep the protection without the clean cost? (rule)

Fixed 2026-12-14 16:04 PST by Hermes (Claude), before the check ran, with Colin's OK ("lets go and process those papers after the blend result", given 2026-12-14 16:04 on the review copy `Reports/Rule - Weight Blend Check blend_check_v1 2026-12-14.pdf`). Committed copy: AP `docs/research/blend_check_v1_rule_2026-12-14.md`; the git timestamp is the proof it came first. Practice sets only; no test set is touched. CPU only (the NUC); no Colab, no training.

## Question

`bn_check_v1` (Dec 11, Results Tables §AC) came back BN_PART. Re-measuring BatchNorm's running statistics doesn't remove the clean cost of `fortify_v3_lo`, the hardened candidate. Re-measured (`lo_recal`), it loses 5.5 points of clean COCO AP50 (95% −7.0 to −4.0), and the patch training's share is −4.8 (`lo_recal` − `ctl_recal`, 95% −6.0 to −3.7). So the cost sits in the weights the patch training learned. Meanwhile it still cuts `r3_20k`'s damage by +30.7 points (the bar is +5.0, so about six times the bar), with fake people on 1.1% of the person-free photos (bar 2.0%).

That much spare protection suggests a cheap test before new trainer code. Wortsman et al. 2022 (WiSE-FT) blend a fine-tuned model's weights with the weights it was fine-tuned from: θ(α) = (1 − α)·θ₀ + α·θ₁. They report that blends between the two often keep most of what the fine-tune gained while keeping most of the original's accuracy elsewhere. `fortify_v3_lo` was fine-tuned from YOLO26n (1.35% relative change in its conv weights; §AB), so the two share an architecture and sit close together.

**The question:** is there a blend of YOLO26n and `fortify_v3_lo` that meets all three fortify bars on the practice sets? No training is needed: blending takes under a second per model, re-measuring about 13 minutes, scoring under three hours for everything.

## The twelve models

| Model | What it is |
|---|---|
| `base` | YOLO26n (`yolo26n.pt`, sha256 `9b09cc8b…`), the weights every lab score uses |
| `lo` | `fortify_v3_lo` as trained (`weights/last.pt`, sha256 `d4526738…`; the file fortify_v3 and bn_check_v1 scored, checked by sha256) |
| `base_recal` (the second clean reference) | bn_check_v1's YOLO26n with re-measured statistics (`bn_check_v1/weights/base_recal.pt`, sha256 `e45be040…`, the same file, checked) |
| `lo_recal` (report only) | bn_check_v1's re-measured `lo` (`bn_check_v1/weights/lo_recal.pt`, sha256 `13bbbdfa…`, checked) |
| **`b20`, `b40`, `b60`, `b80` (candidates)** | the blend (1 − α)·YOLO26n + α·`lo` with α = 0.2 / 0.4 / 0.6 / 0.8, for every float entry of the model, BatchNorm's learned scale and shift and its running statistics included |
| **`b20_recal` … `b80_recal` (candidates)** | the same blends with every BatchNorm layer's running statistics re-measured exactly as bn_check_v1 did (below) |

So there are eight candidates. α = 0 is YOLO26n (`base`, `base_recal`) and α = 1 is `lo` (`lo`, `lo_recal`); both ends are already scored and are reported next to the blends.

**Why both kinds of statistics:** bn_check_v1 found the candidate does better with its own statistics, measured with patches in every batch, than with clean ones: `lo_recal` − `lo` −1.8 on clean COCO (95% −2.9 to −0.8), and `lo_stock` − `lo` −1.9. So a blend may also do better with blended statistics than re-measured ones. Which kind works isn't known in advance, so both kinds are candidates.

## Blending (YBT `scripts/analysis/blend_weights.py`, in `main` since `7a9f0ab`; Appendix D)

- **Command:** `blend_weights.py --a yolo26n.pt --b fortify_v3_lo/weights/last.pt --alpha 0.NN --out bNN.pt`.
- **How it blends:** every floating-point entry of the two models' state dicts is blended in float64 and saved in half precision, as ultralytics saves checkpoints. Integer entries (`num_batches_tracked`) come from YOLO26n. The checkpoint around the model is `lo`'s.
- **Endpoints are exact:** α = 0 returns YOLO26n's tensors and α = 1 returns `lo`'s.
- **Refusals:** it refuses inputs whose entries differ in name, shape or type, and it won't overwrite an existing file.
- **Record:** each output gets a `.json` with both inputs' sha256, α, and how far the blend sits from each input.

## Re-measuring (YBT `scripts/analysis/bn_recalibrate.py`, unchanged since bn_check_v1, sha256 `52031cc7…`)

The same as bn_check_v1:

- **Photos:** the pilot's 2,577 training photos (`fortify_v1/data/images/train`, every fine-tune's training set; no practice or test photo).
- **Settings:** square 640 letterbox, batches of 128 in a seed-0 shuffled order, statistics pooled over every position in float64.
- **Scope:** only `running_mean` / `running_var` / `num_batches_tracked` change.

## Measures (NUC, `~/jobs/blend_check_v1_chain.sh`, Appendix B)

**The photos:** the same 6 saved photo sets × 2 practice sets as bn_check_v1 (INRIA `inria_val100`, 189 people; COCO `person_val150`). They're scored with `scripts/analysis/bootstrap_ap.py --model`: the same saved photos and the same validation, so every model is paired photo for photo.

**The numbers:** with AP50 × 100 = points,

- **C(m)** = AP50(m, clean) − AP50(YOLO26n, clean), on each set.
- **C\*(m)** = AP50(m, clean) − AP50(`base_recal`, clean), on each set.
- **Damage** of a patch for a model = AP50(clean) − AP50(patched), same model, same photos.
- **R̄(m)** = the practice mean over the two sets of damage(YOLO26n, `r3_20k`) − damage(m, `r3_20k`).
- **F(m)** = the mean over `r3_20k`, TC-EGA yolov5 and `fa1_r3_s4000` of the share of the 218 person-free COCO photos on which the patch alone (centred, 0.25 × short side, conf 0.25; `scripts/patch_only_fp.py`) draws a new person box.

None of these three patches was in any training pool. The three bars are fortify_v3's and bn_check_v1's, unchanged:

| Bar | Passes when |
|---|---|
| clean | C ≥ −0.010 **and** C\* ≥ −0.010, on both practice sets |
| cut | R̄ ≥ +0.050 |
| fake people | F ≤ 0.020 (at most 13 of the 654 tries) |

A number within 1e-9 of a bar meets it.

## Verdict (fixed now; `~/jobs/blend_check_v1_verdict.py`, Appendix C)

| Verdict | When |
|---|---|
| **BLEND_GO** | at least one candidate meets all three bars. **The pick** is the passing candidate with the largest R̄; ties go to the smaller α, then to the blend without re-measuring (one step fewer) |
| **BLEND_TRADE** | no candidate meets all three bars, but at least one meets the clean bar: the protection fades along with the cost |
| **BLEND_STOP** | no candidate meets the clean bar |
| INCOMPLETE | a needed number is missing (YOLO26n's and `base_recal`'s clean AP50s; each candidate's clean and `r3_20k` AP50s; each candidate's fake people), or a fake-people file covers other than the 218 photos (exit code 2; fix and re-run the scoring, nothing else) |

`lo`, `lo_recal` and `base_recal` are reference rows and can't be picked.

**Why these bars:** they're the hardening bars every fortify rule has used, so a GO here means what a fortify GO means.

**Eight candidates on the same practice photos:** picking the best of eight adds some optimism to the pick's numbers. That's one more reason a GO is never a result by itself: the pick's next step is an exam it wasn't picked on (below).

**What each verdict leads to** (a proposal; Colin decides; each next step needs its own rule):

- **BLEND_GO:** a near-free fix: blending is one line after any hardening run. Next is the pick's real exam: an adaptive re-attack (a fresh patch trained against the pick on Colab, like `fortify_v1_attack`, with MAT's grid of starts and a gradient-free check, per Tramèr 2020). Only if it holds does the pick get scored once on the test sets.
    - The distillation retry Colin OK'd on 2026-12-14 then becomes optional: it's worth running only if the re-attack gets through, or as a stronger candidate to compare against.
    - A BLEND_GO is never reported as robustness: no patch here was made against these models.
- **BLEND_TRADE or BLEND_STOP:** blending can't buy back clean accuracy without giving up the protection. Next is the distillation retry (Colin's OK, 2026-12-14): the re-measuring step plus a KDAT-style clean-output loss from a frozen YOLO26n. The blend curve becomes the trade-off that retry has to beat.

## Always reported (can't change the verdict)

- **Every AP50:** 12 models × 6 photo sets × 2 practice sets, with paired 95% intervals (2,000 resamples, seed 0) for 24 pairs:
    - each candidate − YOLO26n and − `base_recal`;
    - each `bNN_recal` − `bNN` (what re-measuring does to each blend);
    - `lo` − YOLO26n, `lo_recal` − YOLO26n, `base_recal` − YOLO26n, and `lo_recal` − `base_recal` (the ends, as in §AC).
- **The blend curve:** clean COCO cost, R̄ and F against α, for both kinds of statistics, with the ends (α = 0 and 1).
- **The adaptive patches:** damage cuts for `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`.
- **Fake people:** all 5 patches × 12 models, with each model's baseline (photos already drawing a person at the centre without a patch).
- **Each blend's record:** its distance from YOLO26n and from `lo`, and how far re-measuring moved its statistics.
- **Repeat check:** YOLO26n, `lo`, `base_recal` and `lo_recal` against bn_check_v1's own numbers, exactly: 48 AP50s and 20 fake-people counts.
- **Times and versions** from `chain.log`, and the sha256 of every weights file scored.
- **Threat scope:** one torso patch per person at 0.25 × person height. Full-body textures and scattered small patches are untested.

## Order and timing

1. **After Colin's OK:** Hermes assembles `RULE.md` (Appendices A–D), commits its copy into AP and pushes it to `lab`, then launches `~/jobs/blend_check_v1_launch.sh` on the NUC. Nothing for Colin to click.
2. **The run:** about 2.7 hours on the NUC, timed by the full-size smoke run (2026-12-14 11:38 → 14:17). That's four blends of under a second each, four re-measuring passes of about 14 minutes each, the bootstrap over the 12 photo sets (72 minutes), and the fake-people check (31 minutes).
3. Verdict and write-up.
4. **Once only:** the launcher refuses when `chain.done` exists. A relaunch after a failure skips every finished stage, and a finished variant file is never rebuilt (both tools refuse to overwrite).

## Built and checked before launch

- **The blending tool:** YBT `scripts/analysis/blend_weights.py` (`15df8ed`, merged into `main` as `7a9f0ab`). YBT's full test suite on `main` after the merge: 712 passed. It has 8 tests of its own in `tests/test_blend_weights.py`:
    - α 0 and 1 return the inputs exactly, both in memory and through a saved checkpoint;
    - a blend equals the float64 blend of every float entry, BatchNorm statistics included;
    - integer entries come from A;
    - models that differ in names or shapes are refused, as is an α outside [0, 1];
    - the distance measure is checked;
    - the saved checkpoint is half precision with B's surroundings, and an existing output is refused;
    - **YOLO26n blended with itself is YOLO26n, tensor for tensor.**
- **The verdict script:** 16 checks on fake results (`~/jobs/test_blend_check_v1_verdict.py`). They cover each verdict, the pick and both tie-breaks, each bar at its edge (a 4.5-point cut, a 13-vs-14-try fake-people count, exactly −1.0 clean), the clean bar against both references, the cut averaged over both sets, reference rows unable to pass, a missing number or wrong photo count giving INCOMPLETE (exit code 2), and the repeat check. Then 27 deliberate breakages of the verdict script were made, and every one was caught (`build/script_mutants.log`).
- **Full-size smoke run of the chain** (`probes/smoke/`; 2026-12-14 11:38 → 14:17), with YOLO26n standing in for `lo` in every blend, so every answer was known in advance:
    - every `bNN` must score exactly as YOLO26n and every `bNN_recal` exactly as `base_recal`;
    - every paired difference between them must be exactly 0;
    - the four reference rows must reproduce bn_check_v1's numbers;
    - the verdict must be BLEND_TRADE (the `bNN` stand-ins meet the clean bar with a cut of +0.0).
  
  Result: every known answer came out as expected. 96 AP50s, 144 paired differences, 40 fake-people counts checked; repeat check 68 numbers (passed); verdict BLEND_TRADE; 0 failures. It took 2.7 hours, every stage exit 0 (`probes/smoke/chain.log`, `probes/smoke/smoke_check.log`).

## Findings used / set aside

- **Used**
    - **Wortsman et al. 2022, WiSE-FT** ("Robust fine-tuning of zero-shot models", CVPR 2022, arXiv 2109.01903; a seed of the 2026-12-14 research loop, not yet in the evidence matrix): blending a fine-tuned model's weights with its starting point's often keeps most of both models' strengths, with no extra training. The method of this check. Their setting differs: CLIP, distribution shift, a classifier.
    - **bn_check_v1** (§AC): the candidate prefers its own patch-mixed statistics (`lo_recal` − `lo` −1.8 on clean COCO). This is why blended statistics are candidates too, not only re-measured ones.
    - **Wu & Johnson 2021, PreciseBN** and **Li et al. 2016, AdaBN**: as in bn_check_v1 (the re-measuring method, and `base_recal` as the second clean reference).
    - **Tramèr 2020 and Athalye 2018:** a non-adaptive check can rule a defense out, never in. A BLEND_GO leads to an adaptive re-attack, never to a robustness claim.
    - **Bayer 2026 Higher-Order:** a hardened model must face fresh patches made against it. Part of the BLEND_GO next step.
- **Set aside**
    - **KDAT, Levi 2025** (`levi2025_kdat_distillation_adv_tuning.md`): the BLEND_TRADE / STOP next step (new trainer code, Colab), not this check.
    - **AdvProp** (Xie et al. 2020): separate BatchNorm for patched photos during training. Needs training; a later step.
    - **Kumar et al. 2022, LP-FT** (arXiv 2202.10054): fine-tuning the head first keeps features from drifting. That's a training recipe, so a later step.
    - **Blending YOLO26n with `fortify_v3_mid` / `half` or v2's candidate:** `lo` is the candidate with the best fake-people result and the smallest weight change. Every extra model adds about 25 minutes without changing the next step.
    - **Finer α steps or α beyond 1:** the four steps span the range. If one candidate passes, a finer search around it is a later question, and it would add more optimism from picking on the same photos.

## Changes from the plan

The plan is the health check `Reports/Project Health Check 2026-12-14.pdf`, item 2: "Blend YOLO26n's weights with the hardened model's at a few mixes (for example 25 / 50 / 75%), re-measure BatchNorm, and score the practice photos. It runs on the NUC CPU in about 2 hours, with no training and no Colab. Go: some mix keeps clean COCO within 1 point and still cuts the patch's damage by 5+ points." Colin's OK: "ok to 1, 2 and 3", 2026-12-14.

1. **Four mixes instead of three:** 20 / 40 / 60 / 80%, so the range is covered evenly from close to YOLO26n to close to `lo`.
2. **Every mix twice:** with blended statistics and with re-measured ones. bn_check_v1 showed the candidate prefers its own statistics, so re-measuring alone could hide a working blend. This doubles the candidates to eight and adds four re-measuring passes.
3. **The fake-people bar is part of GO** (the plan named clean and cut only), and the clean bar is checked against `base_recal` too. Both come from bn_check_v1, so a GO means what a fortify GO means.
4. **Time:** about 2.7 hours instead of "about 2 hours", timed by the smoke run.
5. **New code:** YBT `scripts/analysis/blend_weights.py` with its tests (`15df8ed`; merged into `main` as `7a9f0ab` before this rule; no other YBT change).

## Files

- **NUC study folder** `outputs/defense_research/blend_check_v1/`: `RULE.md` (this file), `rule_body.md`, `weights/` (the eight candidates with their `.json` and `.log`), `bootstrap/`, `fake_people/`, `chain.log`, `*.done`, `verdict.{json,md,log}`, `build/`, `probes/`.
- **Job scripts** in `~/jobs/`: `blend_check_v1_{launch.sh,chain.sh,verdict.py}`, `test_blend_check_v1_verdict.py`, `blend_check_v1_smoke.sh`.

## Appendix A: `~/jobs/blend_check_v1_launch.sh` (sha256 `978f59bf2e09f2d315ce959b2fdb483e9f5753092f1905149bbd30b3d4d24eca`)

```sh
#!/bin/sh
# Launch blend_check_v1 once on the NUC (rule: outputs/defense_research/blend_check_v1/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
F="$HOME/YOLO-Bad-Triangle/outputs/defense_research/blend_check_v1"
if [ ! -f "$F/RULE.md" ]; then echo "no $F/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$F/chain.done" ]; then echo "$F/chain.done exists: the check already ran" >&2; exit 1; fi
setsid nohup sh "$HOME/jobs/blend_check_v1_chain.sh" > "$F/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $F/chain.log"
```

## Appendix B: `~/jobs/blend_check_v1_chain.sh` (sha256 `0346c12bfbd15a7a33554f3eae750739ac196f77656d88f70a69a6853941c182`)

```sh
#!/bin/sh
# blend_check_v1 on the NUC (rule: outputs/defense_research/blend_check_v1/RULE.md). Runs ONCE; CPU only; practice
# sets only (no test photo is touched). Launch: sh ~/jobs/blend_check_v1_launch.sh
# Question: does a weight blend of YOLO26n and fortify_v3's candidate (WiSE-FT) keep most of the protection while
# meeting the clean bar?
# Models (12):
#   base                YOLO26n (yolo26n.pt)
#   lo                  fortify_v3's candidate as trained (fortify_v3_lo/weights/last.pt)
#   base_recal, lo_recal  bn_check_v1's re-measured YOLO26n and lo (the same files, checked by sha256)
#   b20 b40 b60 b80     (1 - a) x YOLO26n + a x lo, a = 0.2 / 0.4 / 0.6 / 0.8, every float entry incl. BatchNorm's
#                       running statistics (scripts/analysis/blend_weights.py)
#   b20_recal ...       the same blends with BatchNorm statistics re-measured as bn_check_v1 did (bn_recalibrate.py
#                       --images, batch 128, seed 0, 640 px, on the pilot's 2,577 training photos)
# Photos: the practice photos the lab already attacked YOLO26n with (as bn_check_v1; scripts/analysis/bootstrap_ap.py
# --model: the same saved photos, the same validation).
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure: 0 if every stage exited 0):
#   0. header: versions, hashes (inputs must be the files bn_check_v1 and fortify_v3 scored), inputs present
#   1. variants: the eight new weight files in $F/weights/, each with its .json record
#   2. bootstrap per practice set and photo set: 12 models, paired 95% intervals (2,000 resamples, seed 0)
#   3. fake people (scripts/patch_only_fp.py defaults, as bn_check_v1), per model
#   4. verdict (~/jobs/blend_check_v1_verdict.py)
# Smoke: BC_OUT=/tmp/x BC_SMOKE=1 sh ~/jobs/blend_check_v1_chain.sh. lo is then replaced by YOLO26n in every blend
# (--b yolo26n.pt), so every bNN must score exactly as YOLO26n and every bNN_recal exactly as base_recal. MLflow then
# goes to a /tmp file store.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
F="${BC_OUT:-$DR/blend_check_v1}"
F3="$DR/fortify_v3"
BN="$DR/bn_check_v1"
SETS="inria_val100 person_val150"
PHOTOS="clean r3_20k grey v2_A_orth v3_R_orth_s12000 fa1_r3_s4000"
ALPHAS="20 40 60 80"
BLENDS="b20 b40 b60 b80"
RECALS="b20_recal b40_recal b60_recal b80_recal"
VARIANTS="$BLENDS $RECALS"
MODELS="base lo base_recal lo_recal $VARIANTS"
DIFFS=""
for V in $VARIANTS; do DIFFS="$DIFFS $V:base $V:base_recal"; done
for A in $ALPHAS; do DIFFS="$DIFFS b${A}_recal:b$A"; done
DIFFS="$DIFFS lo:base lo_recal:base base_recal:base lo_recal:base_recal"
FP_PATCHES="grey noise r3_20k tcega fa1_r3_s4000"
FPSRC="$BN/fake_people/patches"
RECAL="$DR/fortify_v1/data/images/train"  # the pilot's training photos (its build refuses practice and test photos)
RECAL_N=2577
SHA_BASE=9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
SHA_LO=d4526738f9970509afd9ce4ba6433ecc994a6cef9f707ed85b9a5807f0726373
SHA_BASE_RECAL=e45be040e881f2d981fa27fb55cc6b305cdf60dbfaa7715a53d48add5d1b2820
SHA_LO_RECAL=13bbbdfa85d6293404c461b472074f7898f364f436ba1de7d42b3b0c1dfcf324
BNR="scripts/analysis/bn_recalibrate.py"
SHA_BNR=52031cc701a71555e3b64b78e394d7daeeb4a4163185237375abd9ab57671f30  # bn_check_v1's tool, unchanged
BW="scripts/analysis/blend_weights.py"
SHA_BW=a8e02f78c82745fce94bb653eab1097484ef909624e6a29b10e58c76b0c74a23  # the tool as fixed (rule appendix)
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${BC_THREADS:-4}"
if [ -n "${BC_OUT:-}" ]; then export MLFLOW_TRACKING_URI="file:///tmp/bc_smoke_mlruns"; fi
mkdir -p "$F"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$F/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
fullsha() { sha256sum "$1" | cut -d' ' -f1; }
weights() {  # $1 = model name
  case "$1" in
    base) echo "$Y/yolo26n.pt" ;;
    lo) echo "$F3/colab/fortify_v3_lo/weights/last.pt" ;;
    base_recal|lo_recal) echo "$BN/weights/$1.pt" ;;
    *) echo "$F/weights/$1.pt" ;;
  esac
}
photos_dir() {  # $1 = photo set, $2 = practice set
  case "$1" in
    clean) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/clean__none" ;;
    r3_20k) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/patch__none" ;;
    grey) echo "$DR/completion_check_v1/pipeline/r3_20k/$2/grey__none" ;;
    v2_A_orth) echo "$DR/completion_check_v1/pipeline/v2_A_orth/$2/patch__none" ;;
    v3_R_orth_s12000) echo "$DR/adaptive_v3/cand/v3_R_orth_s12000/practice/$2/patch__none" ;;
    fa1_r3_s4000) echo "$DR/fortify_v1_attack/cand/fa1_r3_s4000/practice/$2/patch__none" ;;
  esac
}
finish() {  # $1 = exit code for chain.done
  echo "$1" > "$F/chain.done"
  stamp "chain end ($1)"
  exit "$1"
}

# ---- 0. header and input checks
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $F${BC_SMOKE:+ (SMOKE: lo replaced by YOLO26n in every blend)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
ok=1
for pair in "base $SHA_BASE" "lo $SHA_LO" "base_recal $SHA_BASE_RECAL" "lo_recal $SHA_LO_RECAL"; do
  set -- $pair
  W=$(weights "$1")
  if [ ! -f "$W" ]; then stamp "missing weights for $1: $W"; ok=0
  elif [ "$(fullsha "$W")" != "$2" ]; then stamp "$1: $W is not the file bn_check_v1 scored (sha256 $(sha "$W"))"; ok=0
  else stamp "$1: $W $(sha "$W")"; fi
done
n=$(find "$RECAL" -maxdepth 1 -type f | wc -l)
if [ "$n" != "$RECAL_N" ]; then stamp "$RECAL holds $n files, not $RECAL_N"; ok=0; else stamp "re-measuring photos: $RECAL ($n files)"; fi
for S in $SETS; do
  for P in $PHOTOS; do
    D=$(photos_dir "$P" "$S")
    if [ ! -f "$D/metrics.json" ]; then stamp "missing run dir $D"; ok=0; fi
  done
done
mkdir -p "$F/fake_people/patches"
for P in $FP_PATCHES; do
  if [ -f "$F/fake_people/patches/$P.png" ] && ! cmp -s "$FPSRC/$P.png" "$F/fake_people/patches/$P.png"; then
    stamp "fake_people/patches/$P.png differs from $FPSRC/$P.png"; ok=0
  fi
  cp "$FPSRC/$P.png" "$F/fake_people/patches/$P.png" || ok=0
done
cmp -s "$F/fake_people/patches/r3_20k.png" "$DR/universal_v26n/r3_20k/patches/patch_best.png" || { stamp "r3_20k.png is not r3_20k"; ok=0; }
cmp -s "$F/fake_people/patches/tcega.png" "$HOME/datasets/APDE/assets/patches/TCEGA/yolov5.png" || { stamp "tcega.png is not TC-EGA yolov5"; ok=0; }
cmp -s "$F/fake_people/patches/fa1_r3_s4000.png" "$DR/fortify_v1_attack/cand/fa1_r3_s4000/patch.png" || { stamp "fa1_r3_s4000.png differs"; ok=0; }
stamp "fake-people patches: $(for P in $FP_PATCHES; do printf '%s %s; ' "$P" "$(sha "$F/fake_people/patches/$P.png")"; done)"
for t in "$BNR $SHA_BNR" "$BW $SHA_BW"; do
  set -- $t
  if [ ! -f "$1" ]; then stamp "missing $1"; ok=0
  elif [ "$(fullsha "$1")" != "$2" ]; then stamp "$1 is not the version this rule fixed (sha256 $(sha "$1"))"; ok=0
  else stamp "$1 $(sha "$1")"; fi
done
stamp "verdict script $(sha "$HOME/jobs/blend_check_v1_verdict.py")"
if [ "$ok" = 0 ]; then stamp "inputs incomplete: stopping"; echo 2 > "$F/header.done"; finish 2; fi
echo 0 > "$F/header.done"

# ---- 1. the eight variants (a finished file is kept on a relaunch; both tools refuse to overwrite)
if done0 variants; then stamp "variants skipped (done)"; else
  rc=0
  mkdir -p "$F/weights"
  B=$(weights lo)
  if [ -n "${BC_SMOKE:-}" ]; then B=$(weights base); fi
  for A in $ALPHAS; do
    V="b$A"
    if [ -f "$F/weights/$V.pt" ]; then stamp "variant $V kept (exists)"; else
      .venv/bin/python "$BW" --a "$(weights base)" --b "$B" --alpha "0.$A" --out "$F/weights/$V.pt" \
        > "$F/weights/$V.log" 2>&1 < /dev/null || rc=$?
      stamp "variant $V done (exit so far $rc): $(tail -1 "$F/weights/$V.log")"
    fi
    R="b${A}_recal"
    if [ -f "$F/weights/$R.pt" ]; then stamp "variant $R kept (exists)"; else
      .venv/bin/python "$BNR" --weights "$F/weights/$V.pt" --images "$RECAL" --batch 128 --seed 0 --imgsz 640 \
        --threads 4 --out "$F/weights/$R.pt" > "$F/weights/$R.log" 2>&1 < /dev/null || rc=$?
      stamp "variant $R done (exit so far $rc): $(tail -1 "$F/weights/$R.log")"
    fi
  done
  for V in $VARIANTS; do [ -f "$(weights "$V")" ] || { stamp "missing variant $V"; rc=2; }; done
  echo $rc > "$F/variants.done"
fi
if ! done0 variants; then stamp "variants failed: stopping"; finish 2; fi
for M in $MODELS; do stamp "$M: $(weights "$M") $(sha "$(weights "$M")")"; done

# ---- 2. every model on every photo set, with paired intervals
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    mkdir -p "$F/bootstrap/$S"
    for P in $PHOTOS; do
      D=$(photos_dir "$P" "$S")
      set --
      for M in $MODELS; do set -- "$@" --run "$M=$D"; done
      for M in lo base_recal lo_recal $VARIANTS; do set -- "$@" --model "$M=$(weights "$M")"; done
      for d in $DIFFS; do set -- "$@" --diff "$d"; done
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$F/bootstrap/$S/$P" --n 2000 --seed 0 "$@" \
        > "$F/bootstrap/$S/$P.log" 2>&1 < /dev/null || rc=$?
      stamp "bootstrap $S $P done (exit so far $rc)"
    done
  done
  echo $rc > "$F/bootstrap.done"
fi

# ---- 3. fake people: each patch alone on the 218 person-free COCO photos, per model
if done0 fake_people; then stamp "fake people skipped (done)"; else
  rc=0
  for M in $MODELS; do
    set --
    for P in $FP_PATCHES; do set -- "$@" --patch "$F/fake_people/patches/$P.png"; done
    .venv/bin/python scripts/patch_only_fp.py "$@" --model "$(weights "$M")" --out "$F/fake_people/$M.json" \
      > "$F/fake_people/$M.log" 2>&1 < /dev/null || rc=$?
    stamp "fake people $M done (exit so far $rc)"
  done
  echo $rc > "$F/fake_people.done"
fi

# ---- 4. verdict
python3 "$HOME/jobs/blend_check_v1_verdict.py" "$F" > "$F/verdict.log" 2>&1 < /dev/null
echo $? > "$F/verdict.done"
stamp "verdict ($(cat "$F/verdict.done")): $(head -1 "$F/verdict.log")"
all=0
for s in header variants bootstrap fake_people verdict; do done0 "$s" || all=1; done
finish $all
```

## Appendix C: `~/jobs/blend_check_v1_verdict.py` (sha256 `dc0d8d0a2a2655a9f67d2312dea59de961a7e0e92f5189b8d603892e88c3604c`)

```python
#!/usr/bin/env python3
"""blend_check_v1 verdict (rule: outputs/defense_research/blend_check_v1/RULE.md, fixed before the chain ran).

Reads <study>/bootstrap/<set>/<photos>/bootstrap.json from scripts/analysis/bootstrap_ap.py, where run "base" is
YOLO26n's own practice run on those photos and every other run is the same saved photos scored with other weights:
"lo" is fortify_v3's candidate as trained; "base_recal" / "lo_recal" are bn_check_v1's YOLO26n and lo with every
BatchNorm layer's running statistics re-measured on the pilot's 2,577 training photos (the same files, checked by
sha256); "bNN" is the weight blend (1 - a) * YOLO26n + a * lo with a = NN / 100 for every float entry, BatchNorm's
running statistics included (scripts/analysis/blend_weights.py); "bNN_recal" is bNN with its BatchNorm statistics
re-measured the way bn_check_v1 did. Also reads <study>/fake_people/<model>.json from scripts/patch_only_fp.py (each
patch alone, centred, on the 218 person-free COCO photos).

Candidates: the eight blends. A candidate passes when (1) AP50(m, clean) - AP50(X, clean) >= -0.010 on both practice
sets for X = YOLO26n and for X = base_recal, (2) r3_20k's damage, practice mean, is cut by at least 0.050 against
YOLO26n's, and (3) the held-out patches alone read as a person on at most 2.0% of the 218 photos (mean over three).
BLEND_GO: at least one candidate passes; the pick is the passing candidate with the largest cut (ties: the smaller
blend weight, then the blend without re-measuring). BLEND_TRADE: no candidate passes, but at least one meets the
clean bar. BLEND_STOP: no candidate meets the clean bar. INCOMPLETE: a needed number is missing.
Usage: python blend_check_v1_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PHOTOS = ("clean", "r3_20k", "grey", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
PATCHES = ("r3_20k", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
ALPHAS = (20, 40, 60, 80)  # blend weight of lo, in percent
BLENDS = tuple(f"b{a}" for a in ALPHAS)
RECALS = tuple(f"b{a}_recal" for a in ALPHAS)
CANDIDATES = BLENDS + RECALS
MODELS = ("base", "lo", "base_recal", "lo_recal", *CANDIDATES)
SCORED = MODELS[1:]  # models scored with weights other than YOLO26n's own file
REF = "base_recal"  # YOLO26n re-measured the same way: the second clean reference
GATE = "r3_20k"  # the patch the cut bar uses (never seen in training)
FP_HELD_OUT = ("r3_20k", "tcega", "fa1_r3_s4000")  # the fake-people bar's patches (none seen in training)
FP_PATCHES = ("grey", "noise", *FP_HELD_OUT)
FP_IMAGES = 218  # person-free COCO photos (coco/val2017_subset500)
CLEAN_LIMIT = -0.010  # AP50(m, clean) - AP50(reference, clean), each set, each reference
GO_REDUCTION = 0.050  # practice mean of damage(YOLO26n, r3_20k) - damage(m, r3_20k)
FAKE_LIMIT = 0.020  # mean over FP_HELD_OUT of the share of the 218 photos with a new person box
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
BN = Path.home() / "YOLO-Bad-Triangle/outputs/defense_research/bn_check_v1"  # repeat check: the same files scored
AS_BEFORE = ("base", "lo", "base_recal", "lo_recal")
PAIRS = tuple(f"{c}-{r}" for c in CANDIDATES for r in ("base", REF)) + tuple(
    f"b{a}_recal-b{a}" for a in ALPHAS) + ("lo-base", "lo_recal-base", "base_recal-base", "lo_recal-base_recal")


def alpha(m):
    return int(m[1:].split("_")[0])


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def _fake(E, model):
    """{patch: (photos with a new person box, photos)} from <E>/fake_people/<model>.json, keyed by file stem."""
    data = _load(E / "fake_people" / f"{model}.json")
    if data is None:
        return None, None
    out = {}
    for path, row in data.get("patches", {}).items():
        out[Path(path).stem] = (row["images_with_new_person"], data["images"])
    return out, data.get("baseline_images_with_person_at_centre")


def build(E, bn=BN):
    E = Path(E)
    out = {
        "study": "blend_check_v1", "candidates": list(CANDIDATES), "reference": REF, "gate_patch": GATE,
        "verdict": None, "pick": None, "reasons": [], "notes": [],
        "rule": {"clean_limit": CLEAN_LIMIT, "go_reduction": GO_REDUCTION, "fake_limit": FAKE_LIMIT,
                 "fake_patches": list(FP_HELD_OUT), "fake_images": FP_IMAGES, "sets": list(SETS)},
        "ap50": {m: {p: {} for p in PHOTOS} for m in MODELS}, "diffs": {}, "weights": {m: [] for m in SCORED},
        "missing": [], "clean_cost": {m: {} for m in SCORED}, "clean_vs_ref": {m: {} for m in SCORED},
        "damage": {m: {p: {} for p in PATCHES} for m in MODELS},
        "reduction": {m: {p: {} for p in PATCHES} for m in SCORED}, "mean_reduction": {m: {} for m in SCORED},
        "fake": {m: {} for m in MODELS}, "fake_baseline": {}, "fake_mean": {}, "fake_bad_counts": [],
        "bars": {}, "repeat": {"ok": None, "checks": []},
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
                if m in SCORED and sha and sha not in out["weights"][m]:
                    out["weights"][m].append(sha)
            for d in boot.get("diffs", []):
                out["diffs"].setdefault(p, {}).setdefault(s, {})[f"{d['a']}-{d['b']}"] = {
                    "estimate": d["estimate"], "ci95": d["ci95"]}
    for m in MODELS:
        rows, baseline = _fake(E, m)
        if rows is None:
            out["missing"].append(f"fake_people/{m}")
            continue
        out["fake_baseline"][m] = baseline
        for p in FP_PATCHES:
            if p not in rows:
                out["missing"].append(f"fake_people/{m}/{p}")
                continue
            hits, images = rows[p]
            if images != FP_IMAGES:  # e.g. the labels folder missing: every photo counted as person-free
                out["fake_bad_counts"].append(f"{m}/{p}: {images} photos, not {FP_IMAGES}")
                continue
            out["fake"][m][p] = {"photos": hits, "rate": hits / images}
        if all(p in out["fake"][m] for p in FP_HELD_OUT):
            out["fake_mean"][m] = sum(out["fake"][m][p]["rate"] for p in FP_HELD_OUT) / len(FP_HELD_OUT)

    def have(m, p, s):
        return s in ap[m][p]

    for m in SCORED:
        for s in SETS:
            if have(m, "clean", s) and have("base", "clean", s):
                out["clean_cost"][m][s] = ap[m]["clean"][s] - ap["base"]["clean"][s]
            if have(m, "clean", s) and have(REF, "clean", s):
                out["clean_vs_ref"][m][s] = ap[m]["clean"][s] - ap[REF]["clean"][s]
    for m in MODELS:
        for p in PATCHES:
            for s in SETS:
                if have(m, "clean", s) and have(m, p, s):
                    out["damage"][m][p][s] = ap[m]["clean"][s] - ap[m][p][s]
    for m in SCORED:
        for p in PATCHES:
            for s in SETS:
                if s in out["damage"]["base"][p] and s in out["damage"][m][p]:
                    out["reduction"][m][p][s] = out["damage"]["base"][p][s] - out["damage"][m][p][s]
            if all(s in out["reduction"][m][p] for s in SETS):
                out["mean_reduction"][m][p] = sum(out["reduction"][m][p][s] for s in SETS) / len(SETS)
    # repeat check: base, lo, base_recal and lo_recal were scored by bn_check_v1 on the same photos with the same
    # code and the same weight files (report only; exact)
    bv = _load(Path(bn) / "verdict.json")
    if bv is not None:
        for m in AS_BEFORE:
            for p in PHOTOS:
                for s in SETS:
                    want = bv.get("ap50", {}).get(m, {}).get(p, {}).get(s)
                    if want is not None and have(m, p, s):
                        got = ap[m][p][s]
                        out["repeat"]["checks"].append({"model": m, "photos": p, "set": s, "want": want,
                                                        "got": got, "ok": abs(got - want) <= 1e-12})
            for p in FP_PATCHES:
                want = bv.get("fake", {}).get(m, {}).get(p, {}).get("photos")
                if want is not None and p in out["fake"][m]:
                    got = out["fake"][m][p]["photos"]
                    out["repeat"]["checks"].append({"model": m, "photos": f"fake people, {p}", "set": "coco 218",
                                                    "want": want, "got": got, "ok": got == want})
    if out["repeat"]["checks"]:
        out["repeat"]["ok"] = all(c["ok"] for c in out["repeat"]["checks"])
    for m in SCORED:
        if len(out["weights"][m]) > 1:
            out["notes"].append(f"{m}: the bootstrap files name {len(out['weights'][m])} different weight files")

    need = [f"{m}/clean/{s}" for m in ("base", REF, *CANDIDATES) for s in SETS if not have(m, "clean", s)]
    need += [f"{m}/{GATE}/{s}" for m in ("base", *CANDIDATES) for s in SETS if not have(m, GATE, s)]
    need += [f"fake_people/{m} ({', '.join(FP_HELD_OUT)}, {FP_IMAGES} photos each)"
             for m in CANDIDATES if m not in out["fake_mean"]]
    if need:
        out["verdict"], out["reasons"] = "INCOMPLETE", [f"missing: {', '.join(need)}"]
        return out
    for m in CANDIDATES:
        clean = all(out["clean_cost"][m][s] >= CLEAN_LIMIT - EPS and out["clean_vs_ref"][m][s] >= CLEAN_LIMIT - EPS
                    for s in SETS)
        cut = out["mean_reduction"][m][GATE]
        fake = out["fake_mean"][m]
        out["bars"][m] = {"clean": clean, "cut": cut >= GO_REDUCTION - EPS, "fake": fake <= FAKE_LIMIT + EPS,
                          "cut_value": cut, "fake_value": fake}
        out["bars"][m]["all"] = bool(clean and out["bars"][m]["cut"] and out["bars"][m]["fake"])
    passing = [m for m in CANDIDATES if out["bars"][m]["all"]]
    clean_only = [m for m in CANDIDATES if out["bars"][m]["clean"]]

    def text(m):
        b = out["bars"][m]
        return (f"{m}: clean vs YOLO26n " + " / ".join(f"{100 * out['clean_cost'][m][s]:+.1f}" for s in SETS)
                + ", vs YOLO26n re-measured " + " / ".join(f"{100 * out['clean_vs_ref'][m][s]:+.1f}" for s in SETS)
                + f" (limit -1.0 each); cut {100 * b['cut_value']:+.1f} (bar +5.0); fake people "
                f"{100 * b['fake_value']:.1f}% (bar 2.0%)")

    if passing:
        pick = sorted(passing, key=lambda m: (-out["bars"][m]["cut_value"], alpha(m), m.endswith("_recal")))[0]
        out["verdict"], out["pick"] = "BLEND_GO", pick
        out["reasons"] = [f"{len(passing)} of {len(CANDIDATES)} candidates pass every bar: {', '.join(passing)}",
                          "pick (the largest cut): " + text(pick)]
    elif clean_only:
        out["verdict"] = "BLEND_TRADE"
        out["reasons"] = [f"no candidate passes every bar; {len(clean_only)} meet the clean bar "
                          f"({', '.join(clean_only)}) but miss the cut or fake-people bar"] + [text(m) for m in clean_only]
    else:
        out["verdict"] = "BLEND_STOP"
        best = max(CANDIDATES, key=lambda m: min(min(out["clean_cost"][m][s], out["clean_vs_ref"][m][s]) for s in SETS))
        out["reasons"] = ["no candidate meets the clean bar", "closest: " + text(best)]
    return out


def _pt(x):
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_md(v):
    L = [f"# blend_check_v1 verdict: {v['verdict']}", ""] + [f"- {r}" for r in v["reasons"]]
    L += ["", "Rule (fixed before the chain ran): candidates are the weight blends (1 - a) x YOLO26n + a x "
          "fortify_v3_lo for a = 0.2 / 0.4 / 0.6 / 0.8, each with blended BatchNorm statistics (bNN) and with "
          "re-measured ones (bNN_recal). A candidate passes with clean AP50 within 1.0 point of YOLO26n's and of "
          "YOLO26n re-measured on each practice set, r3_20k's damage cut by at least 5.0 points (practice mean), and "
          "held-out patches alone read as a person on at most 2.0% of the 218 person-free photos. BLEND_GO: one or "
          "more pass (pick: the largest cut). BLEND_TRADE: none passes, some meet the clean bar. BLEND_STOP: none "
          "meets the clean bar. Points = AP50 x 100. Practice sets only. Non-adaptive: no patch here was trained "
          "against these models.", "",
          "| Model | clean vs YOLO26n (INRIA / COCO) | vs YOLO26n re-measured | r3_20k cut (mean) | fake people | bars |",
          "|---|---|---|---|---|---|"]
    for m in SCORED:
        b = v["bars"].get(m)
        verdict = "" if b is None else ("all met" if b["all"] else ", ".join(
            k for k in ("clean", "cut", "fake") if not b[k]) + " missed")
        L.append(f"| {m}{' (pick)' if m == v['pick'] else ''} | "
                 + " / ".join(_pt(v["clean_cost"][m].get(s)) for s in SETS) + " | "
                 + " / ".join(_pt(v["clean_vs_ref"][m].get(s)) for s in SETS) + " | "
                 + f"{_pt(v['mean_reduction'][m].get(GATE))} | {_pct(v['fake_mean'].get(m))} | {verdict} |")
    if v["notes"]:
        L += ["", "## Notes (report only)", ""] + [f"- {n}" for n in v["notes"]]
    L += ["", "## Fake people (photos of 218 with a new person box over the patch)", "",
          "| Patch | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for p in FP_PATCHES:
        L.append(f"| {p}{' (held out)' if p in FP_HELD_OUT else ''} | " + " | ".join(
            str(v["fake"][m][p]["photos"]) if p in v["fake"][m] else "n/a" for m in MODELS) + " |")
    L.append("| held-out mean | " + " | ".join(_pct(v["fake_mean"].get(m)) for m in MODELS) + " |")
    L.append("| baseline (person at the centre before pasting) | " + " | ".join(
        str(v["fake_baseline"].get(m, "n/a")) for m in MODELS) + " |")
    if v["fake_bad_counts"]:
        L += ["", "Fake-people files with the wrong photo count (not used): " + "; ".join(v["fake_bad_counts"])]
    L += ["", "## AP50 (report only)", "", "| Photos | Set | " + " | ".join(MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]
    for p in PHOTOS:
        for s in SETS:
            L.append(f"| {p} | {s} | " + " | ".join(_ap(v["ap50"][m][p].get(s)) for m in MODELS) + " |")
    L += ["", "## Paired differences, 95% intervals (points; report only)", ""]
    for p in PHOTOS:
        L += [f"### {p}", "", "| Pair | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
        for k in PAIRS:
            cells = []
            for s in SETS:
                x = v["diffs"].get(p, {}).get(s, {}).get(k)
                cells.append("n/a" if x is None else f"{_pt(x['estimate'])} ({_pt(x['ci95'][0])}, {_pt(x['ci95'][1])})")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Damage cut per patch (points; report only)", "",
          "| Patch | Set | YOLO26n damage | " + " | ".join(f"{m} cut" for m in SCORED) + " |",
          "|---|---|---|" + "---|" * len(SCORED)]
    for p in PATCHES:
        for s in SETS:
            L.append(f"| {p} | {s} | {_pt(v['damage']['base'][p].get(s))} | "
                     + " | ".join(_pt(v["reduction"][m][p].get(s)) for m in SCORED) + " |")
        L.append(f"| {p} | practice mean | | " + " | ".join(_pt(v["mean_reduction"][m].get(p)) for m in SCORED) + " |")
    rep = v["repeat"]
    status = "not run" if rep["ok"] is None else ("passed" if rep["ok"] else "FAILED")
    L += ["", f"## Repeat check (YOLO26n, lo, base_recal, lo_recal against bn_check_v1's own numbers; exact): {status}",
          "", f"{len(rep['checks'])} numbers checked."]
    L += [f"- {c['model']} {c['photos']} {c['set']}: want {c['want']}, got {c['got']}" for c in rep["checks"]
          if not c["ok"]]
    L += ["", "Weights scored: " + "; ".join(
        f"{m} {', '.join(w[:16] for w in v['weights'][m]) or 'n/a'}" for m in SCORED), "",
        "Threat scope: one torso patch per person at 0.25 x person height, placed on YOLO26n's clean detections; "
        "full-body textures and scattered small patches untested."]
    return "\n".join(L) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    E = Path(argv[0])
    v = build(E)
    (E / "verdict.json").write_text(json.dumps(v, indent=1))
    (E / "verdict.md").write_text(to_md(v))
    print(f"verdict: {v['verdict']}" + (f" (pick {v['pick']})" if v["pick"] else ""))
    for r in v["reasons"]:
        print(f"- {r}")
    return 2 if v["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main())
```

## Appendix D: `~/YOLO-Bad-Triangle/scripts/analysis/blend_weights.py` (sha256 `a8e02f78c82745fce94bb653eab1097484ef909624e6a29b10e58c76b0c74a23`)

```python
#!/usr/bin/env python3
"""Blend two ultralytics checkpoints of the same architecture, weight by weight (WiSE-FT style).

Writes ``(1 - alpha) * A + alpha * B`` for every floating-point entry of the two models' state
dicts: conv and linear weights, BatchNorm's learned scale and shift, and BatchNorm's running
statistics (``running_mean`` / ``running_var``). Non-float entries (``num_batches_tracked``) are
taken from A. ``alpha`` 0 returns A's tensors and 1 returns B's, exactly. The blend is computed in
float64 and saved in half precision, as ultralytics saves its checkpoints; the checkpoint around
the model (training arguments and so on) is B's. Use ``bn_recalibrate.py --images`` afterwards
to re-measure the blend's running statistics instead of keeping the blended ones.

Wortsman et al. 2022 (WiSE-FT, arXiv 2109.01903) blend a fine-tuned model with the model it was
fine-tuned from; the two must share an architecture, and B should be fine-tuned from A.

Usage::

    python scripts/analysis/blend_weights.py --a A.pt --b B.pt --alpha 0.5 --out OUT.pt

Also writes ``OUT.json``: the inputs with their sha256, alpha, how many entries were blended, how
far the blend sits from A and from B (relative L2 over the blended entries), versions and timing.
Refuses to overwrite OUT, and refuses inputs whose state dicts differ in names, shapes or dtypes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bn_recalibrate import load_checkpoint, save_checkpoint, sha256

DESCRIPTION = "Blend two checkpoints of the same architecture weight by weight (WiSE-FT)."


def blend_state(a: nn.Module, b: nn.Module, alpha: float) -> dict[str, Any]:
    """Return the blended state dict of ``a`` and ``b`` (``a``'s entries, blended in place of float ones)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    sa, sb = a.state_dict(), b.state_dict()
    if set(sa) != set(sb):
        raise ValueError(f"state dicts differ: {sorted(set(sa) ^ set(sb))[:5]}")
    out: dict[str, Any] = {}
    for k, ta in sa.items():
        tb = sb[k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise ValueError(f"{k}: {tuple(ta.shape)} {ta.dtype} vs {tuple(tb.shape)} {tb.dtype}")
        if ta.is_floating_point():
            if alpha == 0.0:
                out[k] = ta.clone()
            elif alpha == 1.0:
                out[k] = tb.clone()
            else:
                out[k] = ((1.0 - alpha) * ta.double() + alpha * tb.double()).to(ta.dtype)
        else:
            out[k] = ta.clone()
    return out


def distance(sd: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> float:
    """Relative L2 distance over every floating-point entry: ||sd - ref|| / ||ref||."""
    num = den = 0.0
    for k, t in sd.items():
        if t.is_floating_point():
            num += float((t.double() - ref[k].double()).pow(2).sum())
            den += float(ref[k].double().pow(2).sum())
    return (num / max(den, 1e-24)) ** 0.5


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=DESCRIPTION)
    ap.add_argument(
        "--a", type=Path, required=True, help="checkpoint A (alpha 0), e.g. the stock model"
    )
    ap.add_argument(
        "--b", type=Path, required=True, help="checkpoint B (alpha 1), e.g. its fine-tune"
    )
    ap.add_argument("--alpha", type=float, required=True, help="weight of B, in [0, 1]")
    ap.add_argument("--out", type=Path, required=True, help="output checkpoint (must not exist)")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: refusing to overwrite")
    t0 = time.time()
    _, _, ma = load_checkpoint(args.a)
    ck_b, key_b, mb = load_checkpoint(args.b)
    sa = {k: v.clone() for k, v in ma.state_dict().items()}
    sb = {k: v.clone() for k, v in mb.state_dict().items()}
    blended = blend_state(ma, mb, args.alpha)
    mb.load_state_dict(blended)
    n_float = sum(1 for t in blended.values() if t.is_floating_point())
    record: dict[str, Any] = {
        "a": str(args.a),
        "a_sha256": sha256(args.a),
        "b": str(args.b),
        "b_sha256": sha256(args.b),
        "alpha": args.alpha,
        "checkpoint_key": key_b,
        "entries": len(blended),
        "float_entries_blended": n_float,
        "distance_from_a": distance(blended, sa),
        "distance_from_b": distance(blended, sb),
    }
    save_checkpoint(ck_b, key_b, mb, args.out)
    import numpy as np
    import ultralytics

    record.update(
        out=str(args.out),
        out_sha256=sha256(args.out),
        seconds=round(time.time() - t0, 1),
        versions={
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "numpy": np.__version__,
        },
    )
    args.out.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("alpha", "out_sha256", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

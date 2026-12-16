# finder_checks_v1: three report-only checks of selfat_v2's winning finder (rule)

Written 2026-11-27 18:51 PST (NUC clock), before any of these runs started. Colin agreed to the checks on 2026-11-27 ("yes", after the selfat_v2 write-up). Practice sets only; nothing here touches the test sets (inria288, person282).

## Why

`selfat_v2` came back **V2_WINS** (`outputs/defense_research/selfat_v2/verdict.md`): its `selfat_v2_hide` pick is the finder that adaptive attack v2 will target. Before that rule is written, three cheap checks, all on the NUC CPU. They are **report-only**: they can't change selfat_v2's verdict or its pick, and they don't pick anything. Their results feed the adaptive v2 rule.

- **Finder under test:** `outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth` (step 3000, sha256 `bd3d1f46b992f512…`) at threshold **0.7**, with the defense's mask: complete none, min area 16 px, max area 25%, close 2 px, no dilation.
- **Reference finder:** `sac_ft` (`outputs/defense_research/patch_finder_ft/v1_nuc/best.pth`, sha256 `d2ccfb62fc2ce3d7…`) at 0.3 with the same mask: the finder inside `sac_ft_n0`, which `adaptive_v1` broke.
- **Code:** YBT `872cdca` (adds `configs/patch_defenses_selfat_v2.yaml`: rows `none`, `sac_ft_n0`, `selfat_v2_n0`; no other change since `39a3e2c`). Versions, git state and checkpoint hashes are stamped at the top of `chain.log`.
- **Smoke-tested before this rule** (outputs in `/tmp/fc_smoke`, thrown away): the sweep with the new config on 2 images (the resolved configs show each row's checkpoint and threshold), `patch_finder_eval.py` with 2 APDE patches on 2 images per set (the side-by-sides showed patches on every torso and masks over them), and the eval-only check at 2 steps on 1 photo per set (its plain numbers reproduced the held-out check exactly: r3_20k 0.957 / 0.771, clean area 0.0011 / 0.0188 at 0.7).

## Check A: the whole pipeline (YOLO26n + defense)

`defense_baseline_sweep.py`, YOLO26n, practice sets `inria_val100` and `person_val150`, rows `none`, `sac_ft_n0`, `selfat_v2_n0`. Conditions: r3_20k with patch, grey (same-size grey square) and clean; `adaptive_A`, `adaptive_B` and `pilot_cpu` (`outputs/defense_research/adaptive_v1/<name>/patch.png`) with patch. Then paired bootstrap intervals (`bootstrap_ap.py`, 2,000 draws, seed 0) per set: clean `selfat_v2_n0` − `none`, clean `sac_ft_n0` − `none`, clean `selfat_v2_n0` − `sac_ft_n0`, r3_20k `selfat_v2_n0` − `sac_ft_n0`, `adaptive_A` `selfat_v2_n0` − `sac_ft_n0`.

**Reported:** person AP50 for every row × condition × set; clean cost (defended clean − undefended clean); recovered (defended patch − undefended patch); patch vs grey under each defense; the bootstrap intervals; and speed per photo: `defense_preprocess_ms` ÷ images (plus `predict_ms` ÷ images) from each clean run's `metrics.json` (NUC CPU, 4 cores, the stages run one at a time).

**How to read it (fixed now):**

- **Clean cost** of `selfat_v2_n0`, per set: worse than −2.0 AP50 points on either set = **a real cost** (the erase-check bar, `--max-clean-cost 2.0`); −1.0 to −2.0 = **small**; better than −1.0 on both = **negligible**. Give the interval with it.
- **The old patches** (r3_20k, `adaptive_A`, `adaptive_B`, `pilot_cpu`) were made against plain YOLO26n or against `sac_ft_n0`. For `selfat_v2_n0` they are non-adaptive, so they're expected to fail; their rows show how much of the old attack's damage the new finder undoes, next to `sac_ft_n0`. No pass/fail: the fair test is adaptive attack v2 (Bayer 2026).
- **Repeat check:** `sac_ft_n0`'s r3_20k and `adaptive_A` AP50 should match the earlier practice scores (`outputs/defense_research/adaptive_v1/pick.json`: r3_20k 0.6963 / 0.7333, `adaptive_A` 0.3035 / 0.5977, INRIA / COCO; Results Tables §O) within 0.005. If not, say so and find out why before using check A.

## Check C: is 100 attack steps enough?

`train_patch_finder.py --eval-only` on the finder under test, with selfat_v2's final-check attack (each photo attacked with `hide` and with `bce`, keeping the one with the lower mean patch probability; signed-gradient steps of 0.01; full precision; finder only), once at **100** and once at **200** steps, on the same photos: per set, r3_20k photos 51–55 (`--adv-eval-skip 50 --adv-eval-per-set 5`), a subset of the final check's photos.

**Reported:** found at 100 and at 200 steps per set (thresholds 0.3–0.9; 0.7 is the one that counts), with patch counts, and Δ = found@200 − found@100.

**How to read it (fixed now), at 0.7:**

- Δ ≤ −0.10 on either set: **100 steps was not enough.** selfat_v2's final-check numbers (0.529 / 0.188) are optimistic, and adaptive v2's finder checks need more steps or a plateau check.
- −0.10 < Δ ≤ −0.03 on either set: **close, but not converged.** Use at least 200 steps from now on.
- Δ > −0.03 on both sets: **100 steps was enough** on these photos.
- Limits: 10 photos (the smoke run showed photo 51 alone carries 19 INRIA patches, so the counts vary a lot by photo), one start per photo, no restarts.

## Check B: unseen patch styles (finder only)

`patch_finder_eval.py`, all **37 APDE test-split patches** (`~/datasets/APDE/assets/patches`, `"split": "test"` in `manifest.json`), practice sets `inria/val100` and `coco/person_val150`, placed as in every finder check (every person, torso, 0.25 × height), thresholds 0.3–0.9. First the finder under test (report at 0.7, 6 example side-by-sides per set), then `sac_ft` at 0.3 as the reference.

**Reported:** found per patch and set at each finder's working threshold; the mean per family; families split into those with other patches in our fine-tune pool (`patch_pool_v1`: advpatch, DM-NAP, GNAP, TCA, tsea, tsea-mim, tsea-pgd; 27 of the 37) and families not in it (TCEGA, AdvCloak, AdvTshirt, AA, AdvSticker, UPC; 10). SAC-APDE, the base both finders were fine-tuned from, was trained by APDE's authors on APDE's train split, so "unseen" means unseen exact patches.

**How to read it (fixed now):**

- A patch is a **blind spot** if found < 0.50 on either set at the working threshold. Count blind spots per finder.
- **Repeat check:** `AdvCloak__yolov2` for the finder under test must reproduce the held-out check's `advcloak_v2_unseen` (0.963 / 0.792 at 0.7) within 0.005. If not, say so and treat check B as suspect.

## Order, timing, what counts

`~/jobs/finder_checks_v1_chain.sh` (below), launched with `~/jobs/finder_checks_v1_launch.sh`, one stage at a time: A (about 1.3 h), C (about 2.8 h), B with the new finder (about 1.5 h), B with `sac_ft` (about 1.5 h). These are estimates from earlier NUC runs. Every stage writes its done-file, even on failure; a relaunch skips stages whose done-file holds 0. A health check at 03:30 may relaunch failed stages. The write-up at 07:30 on 2026-11-28 reports every stage that has finished by then and lists any still running.

## Findings used / set aside

- **Used:** Tramèr et al. 2020 (`docs/notes/tramer2020_adaptive_attacks.md`), Athalye et al. 2018 (`athalye2018_obfuscated_gradients.md`) and AutoAttack (`croce2020_autoattack_ensemble.md`): an attack has to run until more steps stop helping, or it flatters the defense. That's check C.
- **Used:** the review's rule "every defense reports clean AP with the defense on, time per image, false alarms, and results on unseen patches (APDE)" (`docs/research/next_steps_2026-11-21.md` §5). That's checks A and B.
- **Used:** APRICOT (`braunegg2020_apricot_physical_patch_dataset.md`: a patch detector trained on noise-like patches has to be checked against natural-looking ones) and Carlini & Wagner 2017 (`carlini2017_bypassing_detection_defenses.md`: check whether a detector keys on an artifact of our own patch). That's check B, with its family split.
- **Used:** Bayer et al. 2026 (`bayer2026_higher_order_patches.md`): old patches against a retrained defense are expected to fail; the fair test is a fresh patch. That's why check A's old patches get no pass/fail.
- **Set aside:** restarts and random starts (Tramèr 2020, AutoAttack). The finder attack has no random start yet, so check C measures one trajectory per photo; listed as a limit. To add in the adaptive v2 rule.
- **Set aside:** Bryniarski et al. 2022's selective step (`bryniarski2022_orthogonal_pgd_detection_evasion.md`). It's about attacking YOLO and the finder together, which belongs to adaptive v2, not to these finder-only checks.

## The chain, verbatim

```sh
#!/bin/sh
# finder_checks_v1: three report-only checks of selfat_v2's winning finder on the practice sets.
# Rule, written before the first run: outputs/defense_research/finder_checks_v1/RULE.md
# (copy: AP docs/research/finder_checks_v1_rule_2026-11-27.md). Launch with
# ~/jobs/finder_checks_v1_launch.sh. A stage whose done-file holds 0 is skipped, so relaunching
# (after removing chain.done) re-runs only failed or missing stages.
cd "$HOME/YOLO-Bad-Triangle" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SAC_FT_CHECKPOINT_PATH="$HOME/YOLO-Bad-Triangle/outputs/defense_research/patch_finder_ft/v1_nuc/best.pth"
export SAC_FT_THRESHOLD=0.3
export SELFAT_V2_CHECKPOINT_PATH="$HOME/YOLO-Bad-Triangle/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
E=outputs/defense_research/finder_checks_v1
CFG=configs/patch_defenses_selfat_v2.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
PFE=scripts/analysis/patch_finder_eval.py
P=outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png
AV=outputs/defense_research/adaptive_v1
FT=outputs/defense_research/patch_finder_ft
A="$HOME/datasets/APDE/assets/patches"
WIN="$SELFAT_V2_CHECKPOINT_PATH"
SETS="inria_val100 person_val150"
DEFS="none sac_ft_n0 selfat_v2_n0"
# The 37 APDE test-split patches (manifest.json "split": "test"); AdvCloak__yolov2 is the
# held-out check's advcloak_v2_unseen, kept as a repeat check.
UNSEEN="--patch advpatch__yolov2=$A/advpatch/yolov2.png --patch advpatch__yolov3=$A/advpatch/yolov3.png
 --patch advpatch__mask_rcnn=$A/advpatch/mask_rcnn.png --patch advpatch__ddetr=$A/advpatch/ddetr.png
 --patch TCEGA__yolov7=$A/TCEGA/yolov7.png --patch TCEGA__centernet=$A/TCEGA/centernet.png
 --patch TCEGA__retinanet=$A/TCEGA/retinanet.png --patch TCEGA__ddetr=$A/TCEGA/ddetr.png
 --patch tsea-pgd__yolov5=$A/tsea-pgd/yolov5.png --patch tsea-pgd__yolov7=$A/tsea-pgd/yolov7.png
 --patch tsea-pgd__centernet=$A/tsea-pgd/centernet.png --patch tsea-mim__yolov4=$A/tsea-mim/yolov4.png
 --patch tsea-mim__yolov5=$A/tsea-mim/yolov5.png --patch tsea-mim__mask_rcnn=$A/tsea-mim/mask_rcnn.png
 --patch tsea-mim__ddetr=$A/tsea-mim/ddetr.png --patch TCA__yolov4=$A/TCA/yolov4.png
 --patch TCA__ssd=$A/TCA/ssd.png --patch TCA__faster_rcnn=$A/TCA/faster_rcnn.png
 --patch TCA__ddetr=$A/TCA/ddetr.png --patch tsea__yolov2=$A/tsea/yolov2.png
 --patch tsea__yolov5=$A/tsea/yolov5.png --patch tsea__centernet=$A/tsea/centernet.png
 --patch tsea__retinanet=$A/tsea/retinanet.png --patch GNAP__yolov7=$A/GNAP/yolov7.png
 --patch GNAP__ssd=$A/GNAP/ssd.png --patch GNAP__faster_rcnn=$A/GNAP/faster_rcnn.png
 --patch GNAP__ddetr=$A/GNAP/ddetr.png --patch DM-NAP__yolov4=$A/DM-NAP/yolov4.png
 --patch DM-NAP__yolov5=$A/DM-NAP/yolov5.png --patch DM-NAP__ssd=$A/DM-NAP/ssd.png
 --patch DM-NAP__centernet=$A/DM-NAP/centernet.png --patch AdvCloak__yolov2=$A/AdvCloak/yolov2.png
 --patch AdvCloak__yolov3=$A/AdvCloak/yolov3.png --patch AdvTshirt__yolov2=$A/AdvTshirt/yolov2.png
 --patch AA__yolov2=$A/AA/yolov2.png --patch AdvSticker__yolov3=$A/AdvSticker/yolov3.png
 --patch UPC__yolov3=$A/UPC/yolov3.png"
mkdir -p "$E"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$E/$1.done" 2>/dev/null)" = "0" ]; }
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l)"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
stamp "sha256: selfat_v2_hide $(sha256sum "$WIN" | cut -c1-16), sac_ft $(sha256sum "$SAC_FT_CHECKPOINT_PATH" | cut -c1-16), r3_20k $(sha256sum $P | cut -c1-16)"

# A. The whole pipeline (YOLO26n + defense), practice sets.
if done0 pipeline_r3_20k; then stamp "A1 skipped (done)"; else
  stamp "A1. pipeline: r3_20k (patch, grey, clean) start"
  .venv/bin/python $SWEEP --patch r3_20k=$P --model yolo26n.pt --out $E/pipeline/r3_20k --defense-config $CFG \
    --defenses $DEFS --conditions patch grey clean --datasets $SETS > $E/pipeline_r3_20k.log 2>&1 </dev/null
  echo $? > $E/pipeline_r3_20k.done
  stamp "A1. done ($(cat $E/pipeline_r3_20k.done))"
fi
for a in adaptive_A adaptive_B pilot_cpu; do
  if done0 pipeline_$a; then stamp "A2 $a skipped (done)"; continue; fi
  stamp "A2. pipeline: $a (patch) start"
  .venv/bin/python $SWEEP --patch $a=$AV/$a/patch.png --model yolo26n.pt --out $E/pipeline/$a --defense-config $CFG \
    --defenses $DEFS --conditions patch --datasets $SETS > $E/pipeline_$a.log 2>&1 </dev/null
  echo $? > $E/pipeline_$a.done
  stamp "A2. $a done ($(cat $E/pipeline_$a.done))"
done
if done0 bootstrap; then stamp "A3 skipped (done)"; else
  stamp "A3. paired bootstrap start"
  rc=0
  for s in inria_val100 person_val150; do
    R=$E/pipeline/r3_20k/$s; Q=$E/pipeline/adaptive_A/$s
    .venv/bin/python scripts/analysis/bootstrap_ap.py --out $E/bootstrap/$s --n 2000 --seed 0 \
      --run clean_none=$R/clean__none --run clean_ft=$R/clean__sac_ft_n0 --run clean_v2=$R/clean__selfat_v2_n0 \
      --run r3_ft=$R/patch__sac_ft_n0 --run r3_v2=$R/patch__selfat_v2_n0 \
      --run A_ft=$Q/patch__sac_ft_n0 --run A_v2=$Q/patch__selfat_v2_n0 \
      --diff clean_v2:clean_none --diff clean_ft:clean_none --diff clean_v2:clean_ft \
      --diff r3_v2:r3_ft --diff A_v2:A_ft > $E/bootstrap_$s.log 2>&1 </dev/null || rc=$?
  done
  echo $rc > $E/bootstrap.done
  stamp "A3. done ($(cat $E/bootstrap.done))"
fi

# C. Is 100 attack steps enough? Same photos (r3_20k photos 51-55 per set), 100 vs 200 steps.
for n in 100 200; do
  if done0 steps$n; then stamp "C steps$n skipped (done)"; continue; fi
  stamp "C. attack steps $n start"
  .venv/bin/python scripts/training/train_patch_finder.py --eval-only --init "$WIN" --train-set inria/train514 \
    --patches $FT/patch_pool_v1 --practice-pack $FT/practice_pack_v1 --out $E/steps/steps$n \
    --eval-variants clean r3_20k --thresholds 0.3 0.5 0.7 0.9 --complete none \
    --adv-eval-steps $n --adv-eval-step-size 0.01 --adv-eval-variants r3_20k \
    --adv-eval-per-set 5 --adv-eval-skip 50 --adv-eval-objectives hide bce --rank-patches r3_20k \
    --cpu --threads 4 > $E/steps$n.log 2>&1 </dev/null
  echo $? > $E/steps$n.done
  stamp "C. steps $n done ($(cat $E/steps$n.done))"
done

# B. Unseen patch styles, finder only: the new finder, then sac_ft as the reference.
if done0 unseen_selfat_v2_hide; then stamp "B1 skipped (done)"; else
  stamp "B1. unseen patches: selfat_v2_hide start"
  .venv/bin/python $PFE --finder selfat_v2_hide="$WIN" $UNSEEN \
    --set inria/val100 --set coco/person_val150 --complete none --thresholds 0.3 0.5 0.7 0.9 \
    --report-threshold 0.7 --save-examples 6 --threads 4 --out $E/unseen/selfat_v2_hide \
    > $E/unseen_selfat_v2_hide.log 2>&1 </dev/null
  echo $? > $E/unseen_selfat_v2_hide.done
  stamp "B1. done ($(cat $E/unseen_selfat_v2_hide.done))"
fi
if done0 unseen_sac_ft; then stamp "B2 skipped (done)"; else
  stamp "B2. unseen patches: sac_ft (reference) start"
  .venv/bin/python $PFE --finder sac_ft="$SAC_FT_CHECKPOINT_PATH" $UNSEEN \
    --set inria/val100 --set coco/person_val150 --complete none --thresholds 0.3 0.5 0.7 0.9 \
    --report-threshold 0.3 --save-examples 0 --threads 4 --out $E/unseen/sac_ft \
    > $E/unseen_sac_ft.log 2>&1 </dev/null
  echo $? > $E/unseen_sac_ft.done
  stamp "B2. done ($(cat $E/unseen_sac_ft.done))"
fi
stamp "chain finished"
echo finished > $E/chain.done
```

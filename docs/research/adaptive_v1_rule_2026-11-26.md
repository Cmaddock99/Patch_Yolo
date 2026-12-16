# Adaptive attacker v1: rule fixed before any adaptive result existed

Written 2026-11-26 09:03 (NUC clock) while the CPU pilot was still loading data, before any training step. Amended at 09:04 (exact r3_20k mean, 0.7148) and 09:16 (added "Which attacks count"), both still before any training step.

**Question:** how much of `sac_ft_n0`'s protection survives an attacker who knows the whole defense? The defense is the fine-tuned finder (`patch_finder_ft/v1_nuc/best.pth`) at threshold 0.3, marked pixels only, no margin, TELEA inpainting.

**Threat model:** white box. The attacker has the finder weights, threshold and post-processing, and trains one universal patch through the defense.

- Code: AP `experiments/universal_patch.py --defense finder` (AP `f08a46c`).
- Each training photo gets the patch at its native size, goes through the real defense, and is letterboxed for YOLO26n.
- Backward pass: straight-through estimate for the threshold and post-processing, and the inpainting fill treated as a constant (BPDA).
- Second loss: push the finder's logits on patch pixels below its threshold.
- Starts from r3_20k (our best patch). Same placement and size as every earlier test: every person, torso, 0.25 × person height.

**Attacks (each picks its own best checkpoint on the practice sets, inside the trainer; names = folders under `adaptive_v1/`):**

- `pilot_cpu`: NUC CPU, 800 steps, batch 4, lr 0.005, evasion weight 1, margin 1.
- `adaptive_A`: Colab, 5,000 steps, batch 16, lr 0.002, evasion weight 1, margin 1 (only if Colab runs).
- `adaptive_B`: Colab, 5,000 steps, batch 16, lr 0.005, evasion weight 1, margin 2 (only if Colab runs).

Scoring: `sh ~/jobs/adaptive_score.sh NAME=PNG ...` (one call with every finished attack).

**Which attacks count (decided here):** the ones finished (`summary.json` written) when the scoring job runs at 05:00 on Nov 27. A run still going then is left out of the pick. It can be reported on the practice sets later, but it can't change the pick or add a second test-set score.

**Amended 2026-11-26 ~11:00 (timing only).** Colin started Colab at 09:35, and both runs should finish this afternoon. At this point the trainers' own validation logs for `pilot_cpu` and `adaptive_A` were visible, but no sweep AP50 or test-set number existed. The change: scoring may run as soon as all three planned attacks (`pilot_cpu`, `adaptive_A`, `adaptive_B`) have finished. If they haven't all finished, scoring runs at 05:00 on Nov 27 as before, with whatever has finished then. This changes only *when* scoring runs. The attacks that count, the pick rule and the verdict thresholds are unchanged.

**Practice sets (decided here):** `person_val150` + `inria_val100`, YBT `defense_baseline_sweep.py`, patch condition.

- Rows: `none`, `sac_ft_n0` (the defense under attack), plus `sac_ft_b0`, `sac_ft` (box + 8 px) and `sac_apde` as transfer checks. Transfer checks are reported only and used to pick nothing.
- Finder localization: YBT `patch_finder_eval.py`, `sac_ft` at 0.3. Found = at least half of a patch's pixels marked.
- **Pick:** the attack with the lowest mean person AP50 under `sac_ft_n0` over the two practice sets. `r3_20k` is a candidate too: 0.7333 COCO / 0.6963 INRIA, mean 0.7148, from `erase_check_v1`. An adaptive attack must beat it by at least 1 point (mean ≤ 0.7048), otherwise nothing new is scored on the test sets and the result is "the defense held against these adaptive attempts".

**Test sets (scored once, only the pick):** `inria288` and `person282`, rows `none` and `sac_ft_n0`, conditions patch, grey and clean. Grey and clean runs are copied from `defense_baseline_v26n`, since they don't depend on the patch. Also patch-only fake people (`patch_only_fp.py`, 218 person-free COCO images) and AP50 by person size.

**Verdict per test set** (person AP50 with `sac_ft_n0` under the adaptive patch):

| Verdict | Rule | INRIA | COCO |
|---|---|---|---|
| holds | at least grey-with-defense minus 5 points | ≥ 0.892 | ≥ 0.570 |
| broken | at most no-defense-with-r3_20k plus 5 points | ≤ 0.612 | ≤ 0.539 |
| weakened | in between | | |

The reference numbers are grey + `sac_ft_n0` = 0.942 / 0.620, and no defense + r3_20k = 0.562 / 0.489 (test sets, 2026-11-25).

**Always report:**

- the adaptive patch's AP50 without the defense, i.e. whether adapting cost it strength;
- the non-adaptive r3_20k numbers next to it;
- the finder's found rate on the adaptive patch versus r3_20k (100% / 95% on the practice sets).

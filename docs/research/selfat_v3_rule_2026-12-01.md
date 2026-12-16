# selfat_v3: a finder round against universal patches (MAT pool), adaptive_v2's patches held out (rule)

Fixed 2026-12-01 09:27 PST by Hermes (Claude), before the first training step, from the plan Colin OK'd ("yes please", 2026-11-30; Drive `Reports/Finder Round v3 Plan 2026-11-30.pdf`). Three pool settings changed during the build, each for a reason measured before any training run (see "Changes from the plan"). Colab starts only after Colin's OK on this fixed version: he clicks Run all. Committed copy: AP `docs/research/selfat_v3_rule_2026-12-01.md`, in the same commit as the notebook, its generator and a test that pins the notebook's settings cell (Appendix A) to this file. The git timestamp is the proof it came first. Practice sets only; this study never touches the test sets.

## Why

- **adaptive_v2 came back weakened** (Results Tables §S). Its four universal patches were trained through `selfat_v2_n0` (the `selfat_v2_hide` finder at 0.7) for 6,000 steps each.
    - The finder finds 35% / 15% of the pick's (`v2_A_orth`) copies on the practice sets, and none of the 58 large INRIA ones.
    - The defense kept 42% / 46% of its protection on the test sets.
- **Shape completion didn't help** (`completion_check_v1`, §U: STOP). What's left of adaptive_v2's "weakened" row is a finder round that also trains against universal patches, with v2's patches held out.
- **Why the old training missed them:** selfat_v2's training attack starts every step from a fixed pool patch and gets 50 steps on one crop.
    - The finder learned to beat that: the share still marked after the attack rose from 0.05 at step 50 to 0.71 by step 1,500 and 0.72 at the end (`selfat_v2_hide/train_log.jsonl`).
    - The real attacker spent 6,000 steps on one patch that has to work on every photo and size. A short per-crop attack that restarts every step never gets near such patches.
- **MAT** (Metzen et al. 2021, AP `docs/notes/metzen2021_meta_adversarial_training_universal_patches.md`) closes that gap. It keeps a pool of "meta-patches" that persist across training steps. Each use adapts a copy for a few steps and moves the meta-patch part of the way toward it, so the pool keeps training alongside the model.
    - YOLOv3 traffic-light detector: worst-case universal-patch mAP 0.09 → 0.38, with clean mAP kept (0.41).
    - Tiny ImageNet: worst-case accuracy 0.02 → 0.53.
    - Its patches sat off the objects; ours are worn on the person.

## Question

Does adding a MAT pool to the finder's training make it find universal patches it has never seen better than the same amount of plain self-adversarial training does? The unseen patches are adaptive_v2's four, made against `selfat_v2_hide`. And what does the pool cost on clean photos?

## Known before the run (not results of this study)

- **The incumbent:** `selfat_v2_hide`'s pick, step 3000 at threshold 0.7 (sha256 `bd3d1f46…`).
    - Pick score 0.5665 (mean `r3_20k+pgd50_hide` found: INRIA 0.886, COCO 0.247). Clean marked area 0.0188 on COCO (bar 0.02).
    - Practice pipeline AP50 with its defense row `selfat_v2_n0` (`completion_check_v1`, YBT `cc6c640`; INRIA / COCO): clean 0.7179 / 0.7668, grey 0.6867 / 0.6190, `v2_A_orth` 0.4243 / 0.5998.
- **Patches made against one finder work less well against a retrained one.** adaptive_v1's patches were made against `sac_ft`, yet `selfat_v2_hide` found 0.937 / 0.638 of `adaptive_A`'s copies. So a plain retrain may already find many of v2's copies. That's why there's a control arm and a NO_ROOM verdict: only the difference between the arms says what the pool adds.
- **Per-photo checks need at least 200 steps.** At 100 steps the finder looked stronger than it is: from 100 to 200 steps, found fell 43/48 → 36/48 on INRIA and 4/10 → 1/10 on COCO (finder_checks_v1).
- **T4 speed of this trainer:** 1.13–1.20 s/step for `selfat_v2_hide` (batch 8, AMP, 50-step attack on 70% of patched crops). A 3,000-step arm took about 69 min with its evaluations.

## Changes from the plan (measured before this rule was fixed)

These are design probes on CPU, not results. Each ran the new `adapt_universal` with the incumbent finder on 6 INRIA training crops (10 squares, 20–89 px): copies of a meta-patch took signed-gradient hide steps through the paste. The number is the finder's marked share of the squares' pixels at threshold 0.3, as the trainer logs it (scripts and logs kept in NUC `outputs/defense_research/selfat_v3/probes/`).

1. **Step sizes 0.001–0.005, not 0.002–0.05.** Bigger steps make a meta-patch noisy, and the finder marks noise.
    - Photo-crop starts went from 0.29 marked to 0.97 after one step of 0.02 or 0.05, and swung between 0.31 and 0.87 at 0.01.
    - At 0.002 and 0.005 they fell from 0.29 to 0.07 within 10 steps (0.001: 0.09; 0.0005: 0.15).
    - With the planned range, about half the pool would have trained the finder on noise it already catches. That fits the first pool smoke run (planned settings, `probes/v3_pool_on.log`), where the pool's marked share rose during its inner steps at 4 of 6 training steps.
2. **All 16 meta-patches start as photo crops; none as noise.** Noise starts stayed 0.96–1.00 marked at every step size: the finder has trained on noise patches before. Starting from the fixed pool's patches (`--uni-pool-frac`, built and tested but not used here) stayed 0.99–1.00 marked.
3. **A crop that takes a meta-patch trains on its adapted copy as it is, with no per-crop attack on top** (as in MAT).
    - In the plan, 70% of those crops also got the 50-step per-crop attack. That attack can move each pixel by up to 0.5, which rewrites the universal patch into a per-crop one, so the finder would mostly have seen per-crop patches again.
    - Cost: per step, the pool arm attacks about half as many crops one by one as the control (about 2 vs about 4 of 8). That is part of what's compared. The pick's pgd50 ranking and the final check show what it does to per-photo robustness.

With the fixed settings, an 8-step CPU smoke run on the real data (batch 8, `probes/v3_pool_on2.log`) lowered the pool crops' marked share during the inner steps at every step: 0.71 → 0.62, 0.35 → 0.28, 0.63 → 0.60, 0.09 → 0.06, 0.43 → 0.08, 0.20 → 0.02, 0.42 → 0.01, 0.87 → 0.61.

## The candidates

- `selfat_v2_hide`: the incumbent (no training), step 3000 at threshold 0.7.
- `selfat_v3_ctl` (**control**): `selfat_v2_hide`'s recipe for 3,000 more steps, from its pick.
- `selfat_v3_uni` (**pool**): the control's command plus the `--uni-*` flags in Appendix A, and nothing else.

**Settings for both arms** (Appendix A is the notebook's settings cell, verbatim; trainer YBT `5bfa13e`, pinned by sha256 in `MANIFEST.json`):

- Start: `selfat_v2/colab/selfat_v2_hide/best.pth` (sha256 `bd3d1f46…`). The learning-rate schedule restarts: Adam 1e-4, 200 warm-up steps, cosine down to 2%.
- Data and synthesis as selfat_v2:
    - training sets `inria/train514` + `coco/person_train`;
    - patch pool `patch_pool_v1` (APDE train-split patches minus every TC-EGA variant) + 15% noise patches;
    - 30% clean crops, 320 px crops, batch 8;
    - BCE + 0.5 dice; seed 0; mixed precision (float16) on the T4.
- Per-crop self-adversarial training as `selfat_v2_hide`. Before each update, 70% of the crops with a fixed-pool or noise patch are attacked against the current finder: 50 signed-gradient steps of 0.01, patch pixels only, hide objective, margin 1, rounded to 8-bit.
- 3,000 steps. Evaluations at steps 0, 1000, 2000 and 3000 on practice pack v1, with the defense's mask (`--complete none`) at thresholds 0.3 / 0.5 / 0.7 / 0.9.
- **GPU: a T4.** The notebook's first cell refuses anything else, because A100/L4 run convolutions in TF32 by default.
- **Never in training (either arm):**
    - adaptive_v2's four patches and anything from their runs;
    - r3_20k, AdvCloak, `adaptive_A`, `adaptive_B`, `pilot_cpu`, grey.
    - The fixed pool is unchanged from selfat_v2 (same sha256 in both manifests).

**The pool (pool arm only).** A new trainer option, off by default, built test-first (YBT `c6a3dc9`).

- **The meta-patches:** 16, each 300 × 300 px (the attacker's patch size). All start as random square crops of training photos, with a side between a quarter and all of the photo's short side (MAT's "data init"); seeded.
- **Step sizes:** each meta-patch has its own fixed step size, log-uniform in [0.001, 0.005] (MAT: [0.0001, 0.1]).
- **Use:** each crop takes the meta-patch path with probability 0.5 (MAT's F = 1: the meta-patch is drawn at random).
    - The crop is made like any other: same photo draw and rescale, the same 30% chance of no patch, placement at 0.10–0.35 × person height on the torso with jitter, then crop and flip.
    - But each chosen person gets a plain axis-aligned square, with no aspect, rotation, colour or blur changes (the attacker's patch has none), and the whole crop uses one meta-patch.
    - So about 35% of the crops carry a meta-patch, 35% a fixed-pool or noise patch, and 30% none.
- **Inner steps:** each such crop's copy of its meta-patch gets 5 signed-gradient steps of its step size against the current finder (frozen for these steps), through the paste (resize), with the hide objective and margin 1. It is rounded to 8-bit (MAT: K = 3 for detection, 5 for classification).
    - The finder then trains on that crop as it is, with the squares as the target.
- **Update:** after each training step, meta ← 0.75 · meta + 0.25 · the mean of its adapted copies in the batch (MAT's REPTILE update, β = 0.25).
- **Logged:**
    - the pool crops' marked share before and after the 5 steps (`train_log.jsonl`, every 50 steps); it should stay low if the pool keeps up with the finder;
    - the 16 meta-patches as a picture at every evaluation (`uni_pool_step<N>.png`);
    - the pool and its step sizes in `last.pt`, so a resumed run continues with the same pool. A pool run refuses to resume a run that had no pool.

## Pick (automatic, per arm; `selection.json`; identical to selfat_v2)

- **Bar:** r3_20k found ≥ 0.70 on INRIA and ≥ 0.50 on COCO; clean marked area ≤ 0.02 on both.
- **Ranking:** `r3_20k+pgd50_hide`, the first 50 patched r3_20k photos per practice set, each attacked per photo (50 steps of 0.01, hide).
    - Ties go to the lower clean area.
    - Step 0 (the incumbent itself) is a candidate too.
- adaptive_v2's patches play no part in picking.

## Final check (Colab, once, after both arms; report only)

- Candidates: `selfat_v2_hide` at 0.7, and each arm's pick at its own threshold.
- Photos: only those picking never used (`--adv-eval-skip 50 --adv-eval-per-set 0`).
- Attack: each photo is attacked twice, 200 steps of 0.01 each, with hide and then bce. The attacker keeps the stronger attempt. Full precision (`--no-amp`). Variant `r3_20k+pgd200_hide_bce`.

## Scoring on the NUC (once, after Colab; practice sets only; Appendix B)

1. Copy Drive `colab/runs/selfat_v3_{ctl,uni,final}/` to NUC `outputs/defense_research/selfat_v3/colab/`.
    - The chain checks each Colab stage's `MANIFEST.json` against the one built on the NUC (`selfat_v3/MANIFEST.json`), and records each finder's sha256.
2. **Defense sweeps** with `scripts/sweeps/defense_baseline_sweep.py` and `configs/patch_defenses_selfat_v3.yaml` (YBT `5bfa13e`).
    - Rows: `none`, `selfat_v2_n0`, `selfat_v3_ctl_n0`, `selfat_v3_uni_n0`. Each finder runs at its own pick's threshold (`selfat_v2_n0` at 0.7) and erases only the marked pixels: complete none, 2 px close, min area 16 px, max area 25%, no dilation, then Telea inpainting with radius 7. The new rows differ from `selfat_v2_n0` only in checkpoint and threshold (a YBT test pins this).
    - Setup: YOLO26n, one torso patch per person at 0.25 × height, on `inria_val100` (100 photos, 189 people) and `person_val150` (150 photos, 562 people).
    - Core first: `v2_A_orth` with clean photos and the same-size grey square. Then, report only: `v2_A_sum`, `v2_G_sum`, `v2_pilot_cpu`, r3_20k and `adaptive_A`.
    - Every run is fresh, at one YBT commit, so the rows pair photo by photo.
3. **Bootstrap** with `scripts/analysis/bootstrap_ap.py`: a paired percentile bootstrap over photos, 2,000 draws, seed 0. It refuses a run unless the recomputed AP50 equals `metrics.json`.
4. **The verdict** (below; `~/jobs/selfat_v3_verdict.py`, Appendix C).
5. **Finder alone** (`scripts/analysis/patch_finder_eval.py --complete none`, thresholds 0.3 / 0.5 / 0.7 / 0.9, so each finder is read at its own):
    - found by size for all seven patches and the grey square, for all three finders;
    - the clean-photo marked share;
    - the 37 unseen APDE test-split patches for both new picks (`selfat_v2_hide` has 4 blind spots among them, finder_checks_v1).

## Measures (practice sets; full precision from `bootstrap.json`)

- **G** (per set) = AP50(`v2_A_orth`, pool) − AP50(`v2_A_orth`, control): what the pool adds. **Ḡ** = the mean of the two sets.
- **K** (per set) = AP50(clean, pool) − AP50(clean, `selfat_v2_n0`): the pool finder's clean cost compared with today's defense.
- **Room** (per set) = AP50(grey, control) − AP50(`v2_A_orth`, control): how much more `v2_A_orth` still hurts than a same-size grey square with the control in front.

## Verdict (fixed with this rule; checked in this order; `~/jobs/selfat_v3_verdict.py`, Appendix C)

| Verdict | When | Next (a proposal; Colin decides; each with its own rule) |
|---|---|---|
| INCOMPLETE | A needed result is missing (exit code 2). | Re-run that stage; the rule doesn't change. |
| NO_BAR | The pool arm's pick failed its bar. | Stop and report which bar. |
| NO_ROOM | The mean of Room over the two sets is below 0.030. | v2's patches stopped working against a plain retrain, so this check can't tell the arms apart. Only a fresh adaptive attack on the pool arm's pick can. |
| NO_GAIN | Ḡ < +0.030, or G's 95% interval reaches 0 on both sets. | The pool adds nothing here and the finder line pauses. Next: harden YOLO26n (handoff step 4), where MAT's pool idea applies too. |
| TOO_COSTLY | The gain is met, but K < −0.010 on either set. | As NO_GAIN, and report where the cost comes from. |
| POOL_WINS | Ḡ ≥ +0.030, G's interval is above 0 on at least one set, and K ≥ −0.010 on both. | Adaptive attack v3 against the pool arm's pick: fresh patches (Bayer 2026), a step cap well above 6,000, and MAT's attack grid. |

A value exactly at a bar passes.

**Why these bars:**

- 3 points is about twice the ±1.5-point swing between neighbouring checkpoints on these practice sets, and it's the bar completion_check_v1 used.
- −1 point on clean photos keeps the whole defense's clean cost near 3 points on COCO; the incumbent already costs −1.7 there.
- A POOL_WINS is never reported as robustness, because v2's patches were made against a different finder.

## Always reported (can't change the verdict)

- **Pipeline numbers:**
    - AP50 for every attack × row × set;
    - pool − control and control − incumbent for every attack, with 95% intervals (the second is the retraining effect on its own);
    - the whole defense's clean cost (each row − none);
    - recall, and AP50 by person size.
- **Finder alone:** found by size for every patch (the large v2 copies in particular), the clean marked share, the share of grey squares marked, and the 37 unseen APDE patches.
- **Training:**
    - the final check per candidate and each arm's pick curve;
    - the per-crop attack's marked share before and after, over time;
    - the pool's marked share before and after over time, plus its pictures.
- **Repeat check:** the fresh `selfat_v2_n0` numbers against completion_check_v1's (tolerance 0.002; 16 numbers). A failure is flagged and explained first, but never changes the verdict. completion_check_v1 measured grey in the r3_20k sweep and this study measures it in the `v2_A_orth` sweep, with the same placement.
- **Speed:** time per photo per row, and Colab s/step per arm.
- **Scope:**
    - one torso patch per person at 0.25 × height; YOLO26n; practice sets;
    - adaptive_v2's patches are a transfer check, not an adaptive attack on the new finders.

## Timing

- **Colab T4**, started by Colin (Run all). Each arm takes about 60–80 min (the pool arm attacks fewer crops one by one but adds 5 inner steps on its pool crops). The final check takes about 1.3 h: 3 candidates × 200 steps, where 100 steps took about 13 min per candidate. About 4 h in total, in one session.
    - On a disconnect, Run all again. Training resumes from `last.pt` (pool included), and finished stages are skipped.
- **NUC, after Colab:** about 7 h at nice 10 with 2 threads. The verdict comes after about 1 h; the unseen-patch check takes about 3.3 h of the rest. Started by a scheduled job or a live session with `~/jobs/selfat_v3_launch.sh` (Appendix D), which refuses to start without this file.
- **Cutoff:** both arms and the final check must be done by 2026-12-06 23:59 PST, or the study is INCOMPLETE. Amendments are only for timing, each logged with its time.

## Built and checked before the rule was fixed

- **Trainer option** (YBT `c6a3dc9`), built test-first: every slice was seen failing before its code was written. `tests/test_train_patch_finder.py` has 53 tests, among them pinned batches and draws for the pool-off path. The full YBT suite passed (658), as did ruff, ruff format and the mypy hook.
- **Defense config** (YBT `5bfa13e`), with a test that the new rows differ from `selfat_v2_n0` only in checkpoint and threshold.
- **Notebook** (AP `experiments/make_selfat_v3_notebook.py` → `experiments/selfat_v3_colab.ipynb` and Drive `colab/selfat_v3_colab.ipynb`). Its test checks that every code cell compiles, that the settings cell is Appendix A of this file, that the arms differ only in `--uni-*` flags, that the GPU cell refuses anything but a T4, and that the trainer parses both arms and the final check with these values.
- **Inputs:** Drive `colab/selfat_v3/selfat_v3_inputs.tar` (sha256 `7e7e8f36d4dba4ee92d91551bbab79122ef86cbf186c2f2fdfe4fb8ce274fa91`) and its `MANIFEST.json` (sha256 `6808e68bf08e79745784f0bd3345c394616a41c65857db24ed45eecc8f8a2884`), built from the committed HEADs. The data pins (both training sets, the patch pool, the practice pack) equal selfat_v2's, so Drive's `patchsets_v2.tar` and `selfat_v2/practice_pack_v1.tar` are reused and still verify.
- **Verdict script, tested on fake results** (`~/jobs/test_selfat_v3_verdict.py`, 19 cases, each seen failing first against a stub):
    - POOL_WINS; NO_BAR, checked before NO_ROOM; NO_ROOM, checked before NO_GAIN;
    - NO_GAIN for a small gain and for an interval that reaches 0 on both sets, checked before TOO_COSTLY; TOO_COSTLY on one set;
    - values exactly at the bars (pass); the means reported;
    - a missing bootstrap set or pool selection (INCOMPLETE, exit 2); both files written and exit 0 otherwise; the picks reported;
    - the repeat check passing and flagging without changing the verdict;
    - extras that are reported but can neither change nor rescue a verdict.
- **Pool off = the trainer before the pool** (`probes/v3_offcheck.{sh,log}`): 4 real training steps (batch 4) on the real photos from the incumbent, once with YBT `5bfa13e` and once with `cc6c640`, gave identical weights, train logs (timing left out), evaluation results and picks.
- **Notebook pre-flight** (`~/jobs/selfat_v3_preflight.py`, log `probes/v3_preflight.log`): the notebook's own code cells after the GPU and Drive cells, run on the NUC CPU with tiny settings against a copy of the Drive layout and the real inputs tar.
    - The inputs matched the manifest, both arms trained and picked, and the final check and the summary ran.
    - A second Run all after a cut-off skipped the finished control, resumed the pool arm from `last.pt` with its pool, and finished (PREFLIGHT OK).
- **A longer cut-off for the pool arm** (`probes/v3_resume_check.{sh,log}`): real photos, the incumbent, batch 8 and the pool settings of Appendix A; stopped after step 4 and restarted to step 10.
    - Every step after the restart used the pool (2–5 pool crops each), and their marked share fell during the inner steps every time (0.43 → 0.08, 0.20 → 0.02, 0.42 → 0.01, 0.87 → 0.61, 0.56 → 0.12, 0.86 → 0.28).
    - The 12 meta-patches drawn after the restart moved. The other 4 stayed bit-identical to step 4, and the step sizes were unchanged, so the pool came back from `last.pt` exactly.
    - Steps 1–8 of its train log equal those of the uninterrupted 8-step run with the same training settings (`probes/v3_pool_on2_train_log.jsonl`), timing aside: a restart doesn't change what the run trains on.
- **Scoring chain smoke** (`V3_SMOKE=1`: 2 photos per set, on the pre-flight's Colab outputs, NUC `/tmp/v3_chain_smoke`; logs `probes/v3_chain_smoke_*`): every stage exited 0 in 23 min.
    - Both tiny arms had picked step 0, so the two new rows were the same finder, and the verdict came back NO_GAIN at +0.0 points, as it must.
    - The copy check also compared two plain files in the final check's folder and flagged them. It now checks folders only. A re-run (finished stages skipped; the header and the verdict re-run) reported all five Colab folders matching.

## Findings used / set aside

- **Used: MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`). From it: the pool, data init, F = 1, REPTILE with β = 0.25, and per-patch step sizes. Our changes:
    - a pretrained finder is fine-tuned, not a detector trained from scratch;
    - the hide loss (patch-pixel evasion) replaces a targeted class loss;
    - 16 meta-patches and 5 steps;
    - step sizes 0.001–0.005 and photo starts only, both chosen by the probes above for 8-bit photos and this finder;
    - the patches are worn on the person, where MAT's sat off the objects.
- **Used: SAC** (`liu2022_sac_segment_complete.md`) and selfat_v2's lesson: keep per-crop self-adversarial training with the attacker's own (hide) objective in both arms.
- **Used: Bayer 2026** (`bayer2026_higher_order_patches.md`): a retrained defense has to face fresh patches made against it. So this study is only a screen (v2's patches are a transfer check), and a POOL_WINS leads to adaptive attack v3.
- **Used: Tramèr 2020 and Athalye 2018** (`tramer2020_adaptive_attacks.md`, `athalye2018_obfuscated_gradients.md`): no robustness claim from patches that never saw the defense.
- **Used: finder_checks_v1:** per-photo checks need at least 200 steps, so the final check uses 200.
- **Used: the review's rule** (`next_steps_2026-11-21.md` §5) **and DetectorGuard** (`xiang2021_detectorguard_certified_detection.md`): report clean AP with the defense on, time per photo, false alarms (the clean marked share) and unseen patches.
- **For the next rule (adaptive v3), not this one:**
    - MAT's evaluation grid: random vs data init, low-pass patches, several step sizes, the worst case reported, plus a gradient-free check;
    - Feng 2022 (`feng2022_ood_smoothing_semprior.md`): a separate finder loss plus the detector loss, and long runs.
- **Set aside: a detector (YOLO) term in the pool's updates.**
    - The pool attacks the finder alone. That makes it a harsher opponent for the finder than the real attacker, who must also keep fooling YOLO.
    - Adding YOLO to the finder trainer would tie it to one detector and roughly double the step cost.
- **Set aside: MAT's loss-based draw (F > 1).** It needs extra forward passes, and MAT's detection default is F = 1.
- **Set aside: a NUC CPU pilot as an extra candidate.** The NUC runs this trainer about 20–30× slower than a T4, so a pilot short enough to finish would say little.
- **Set aside: shape completion** (completion_check_v1: STOP).

## Files

- **Drive:** `colab/selfat_v3/` (inputs tar, `MANIFEST.json`), `colab/selfat_v3_colab.ipynb`, and `colab/runs/selfat_v3_{ctl,uni,final}/` (written by Colab).
- **NUC** `outputs/defense_research/selfat_v3/`: `RULE.md` (this file), `MANIFEST.json`, `colab/`, `pipeline/`, `bootstrap/`, `bootstrap_extra/`, `finder/`, `unseen/`, `verdict.{json,md,log}`, `chain.log` and the done-files.
- **Jobs:** `~/jobs/selfat_v3_chain.sh` (Appendix B), `~/jobs/selfat_v3_verdict.py` (Appendix C), `~/jobs/selfat_v3_launch.sh` (Appendix D), `~/jobs/test_selfat_v3_verdict.py`, `~/jobs/selfat_v3_build_inputs.sh`, `~/jobs/selfat_v3_preflight.py`.
- **AP:** `docs/research/selfat_v3_rule_2026-12-01.md`, `experiments/make_selfat_v3_notebook.py`, `experiments/selfat_v3_colab.ipynb`, `tests/patch_tests/test_selfat_v3_notebook.py`.

## Appendix A: the notebook's settings cell (verbatim; AP `experiments/make_selfat_v3_notebook.py`)

```python
# ---- fixed by the rule (AP docs/research/selfat_v3_rule_2026-12-01.md): do not edit -------------
TRAINER = f'python {C}/ybt/scripts/training/train_patch_finder.py'
DATA = (f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
        f'--patches {C}/patch_pool_v1 --practice-pack {C}/practice_pack_v1 '
        f'--sac-root {C}/SegmentAndComplete --complete none --thresholds 0.3 0.5 0.7 0.9 '
        '--eval-variants clean r3_20k advcloak_v2_unseen grey')
TRAIN = (f'--init {C}/weights/selfat_v2_hide_best.pth --steps 3000 --batch 8 --crop 320 --seed 0 '
         '--eval-every 1000 --save-every 250 '
         '--adv-steps 50 --adv-step-size 0.01 --adv-frac 0.7 --adv-objective hide --adv-margin 1 '
         '--adv-eval-steps 50 --adv-eval-step-size 0.01 --adv-eval-variants r3_20k '
         '--adv-eval-per-set 50 --adv-eval-objectives hide --rank-patches r3_20k+pgd50_hide')
ARMS = {
    'selfat_v3_ctl': '',
    'selfat_v3_uni': ('--uni-pool 16 --uni-frac 0.5 --uni-steps 5 --uni-step-min 0.001 '
                      '--uni-step-max 0.005 --uni-beta 0.25 --uni-data-frac 1.0 --uni-size 300 '
                      '--uni-objective hide'),
}
FINAL = ('--eval-only --no-amp --adv-eval-steps 200 --adv-eval-step-size 0.01 '
         '--adv-eval-variants r3_20k --adv-eval-skip 50 --adv-eval-per-set 0 '
         '--adv-eval-objectives hide bce --adv-margin 1 --rank-patches r3_20k+pgd200_hide_bce')
FINAL_VARIANT = 'r3_20k+pgd200_hide_bce'
V2_THRESHOLD = 0.7  # selfat_v2_hide's pick: step 3000 at threshold 0.7
print(TRAINER, DATA, TRAIN, ARMS, FINAL, sep='\n')
```

## Appendix B: `~/jobs/selfat_v3_chain.sh` (verbatim)

```sh
#!/bin/sh
# selfat_v3 after Colab: does the meta-patch pool make the retrained finder catch adaptive_v2's universal patches
# better than the same amount of plain retraining, and at what clean cost? Rows none / selfat_v2_n0 /
# selfat_v3_ctl_n0 / selfat_v3_uni_n0, YOLO26n, practice sets only, no test sets. Rule, fixed before the first
# training step: outputs/defense_research/selfat_v3/RULE.md (copy: AP docs/research/selfat_v3_rule_2026-12-01.md).
# Needs <study>/colab/selfat_v3_{ctl,uni,final}/ copied from Drive colab/runs/. Launch with
# ~/jobs/selfat_v3_launch.sh. A stage whose done-file holds 0 is skipped, so relaunching (after removing
# chain.done) re-runs only failed or missing stages; the verdict always re-runs.
# Smoke run: V3_OUT=/tmp/<dir> V3_SMOKE=1 sh this-file (2 photos per set, otherwise the same commands).
cd "$HOME/YOLO-Bad-Triangle" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src
export SAC_ROOT="$HOME/third_party/SegmentAndComplete"
export SELFAT_V2_CHECKPOINT_PATH="$HOME/YOLO-Bad-Triangle/outputs/defense_research/selfat_v2/colab/selfat_v2_hide/best.pth"
export SELFAT_V2_THRESHOLD=0.7
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
E="${V3_OUT:-outputs/defense_research/selfat_v3}"
SMOKE_SWEEP=""
SMOKE_PFE=""
if [ -n "$V3_SMOKE" ]; then SMOKE_SWEEP="--set runner.max_images=2"; SMOKE_PFE="--max-images 2"; fi
PY="nice -n 10 .venv/bin/python"
CFG=configs/patch_defenses_selfat_v3.yaml
SWEEP=scripts/sweeps/defense_baseline_sweep.py
PFE=scripts/analysis/patch_finder_eval.py
BOOT=scripts/analysis/bootstrap_ap.py
VERDICT="$HOME/jobs/selfat_v3_verdict.py"
V2=outputs/defense_research/adaptive_v2
R3=outputs/defense_research/universal_v26n/r3_20k/patches/patch_best.png
AA=outputs/defense_research/adaptive_v1/adaptive_A/patch.png
GREY=outputs/defense_research/occlusion_sweep/control_patches/grey.png
A="$HOME/datasets/APDE/assets/patches"
WIN="$SELFAT_V2_CHECKPOINT_PATH"
CTL="$E/colab/selfat_v3_ctl"
UNI="$E/colab/selfat_v3_uni"
SETS="inria_val100 person_val150"
DEFS="none selfat_v2_n0 selfat_v3_ctl_n0 selfat_v3_uni_n0"
# The 37 APDE test-split patches (manifest.json "split": "test"), as finder_checks_v1 used them.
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
verdict() {
  $PY "$VERDICT" "$E" > "$E/verdict.log" 2>&1 </dev/null
  echo $? > "$E/verdict.done"
  stamp "verdict ($(cat "$E/verdict.done")): $(head -n 1 "$E/verdict.log")"
}
# the threshold an arm picked (its selection.json)
thr() { .venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["best"]["threshold"])' "$1/selection.json" </dev/null; }
# put PNG into folder DIR as patch.png, refusing a different file already there
put() {
  mkdir -p "$2"
  if [ -f "$2/patch.png" ]; then
    cmp -s "$1" "$2/patch.png" || { stamp "REFUSED: $2/patch.png differs from $1"; return 1; }
  else
    cp "$1" "$2/patch.png"
  fi
}
# sweep NAME PNG CONDITION...: YOLO26n with the four rows on both practice sets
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
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $E${V3_SMOKE:+ (SMOKE)}"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1 </dev/null)"
if [ ! -f "$CTL/best.pth" ] || [ ! -f "$UNI/best.pth" ] || [ ! -f "$CTL/selection.json" ] || [ ! -f "$UNI/selection.json" ]; then
  stamp "a Colab run is missing under $E/colab/ (best.pth + selection.json of selfat_v3_ctl and selfat_v3_uni)"
  verdict
  stamp "chain finished"
  echo finished > "$E/chain.done"
  exit 1
fi
SELFAT_V3_CTL_CHECKPOINT_PATH="$(cd "$CTL" && pwd)/best.pth"
SELFAT_V3_UNI_CHECKPOINT_PATH="$(cd "$UNI" && pwd)/best.pth"
SELFAT_V3_CTL_THRESHOLD="$(thr "$CTL")"
SELFAT_V3_UNI_THRESHOLD="$(thr "$UNI")"
export SELFAT_V3_CTL_CHECKPOINT_PATH SELFAT_V3_UNI_CHECKPOINT_PATH SELFAT_V3_CTL_THRESHOLD SELFAT_V3_UNI_THRESHOLD
stamp "finders: selfat_v2_hide $(sha256sum "$WIN" | cut -c1-16) at 0.7; ctl $(sha256sum "$SELFAT_V3_CTL_CHECKPOINT_PATH" | cut -c1-16) at $SELFAT_V3_CTL_THRESHOLD; uni $(sha256sum "$SELFAT_V3_UNI_CHECKPOINT_PATH" | cut -c1-16) at $SELFAT_V3_UNI_THRESHOLD"
stamp "sha256: verdict script $(sha256sum "$VERDICT" | cut -c1-16), config $(sha256sum $CFG | cut -c1-16)"
# every Colab stage copies the inputs' MANIFEST.json into its folder: all must equal the one built on the NUC
for m in "$CTL" "$UNI" "$E"/colab/selfat_v3_final/*/; do
  m=${m%/}
  if cmp -s "$m/MANIFEST.json" "$E/MANIFEST.json"; then stamp "manifest: $m matches"; else stamp "manifest: $m DIFFERS or is missing"; fi
done
for n in v2_A_orth v2_A_sum v2_G_sum v2_pilot_cpu; do stamp "sha256: $n $(sha256sum $V2/$n/patch.png | cut -c1-16)"; done
stamp "sha256: r3_20k $(sha256sum $R3 | cut -c1-16), adaptive_A $(sha256sum $AA | cut -c1-16), grey $(sha256sum $GREY | cut -c1-16)"

# A. Core: adaptive_v2's pick, clean photos and the grey square, through YOLO26n + each row.
sweep v2_A_orth $V2/v2_A_orth/patch.png patch clean grey

# B. Core error bars: paired bootstrap per set (G = orth_uni - orth_ctl, K = clean_uni - clean_v2,
#    Room = grey_ctl - orth_ctl decide; the rest is reported).
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  stamp "bootstrap (core) start"
  rc=0
  for s in $SETS; do
    P=$E/pipeline/v2_A_orth/$s
    $PY $BOOT --out "$E/bootstrap/$s" --n 2000 --seed 0 \
      --run "clean_none=$P/clean__none" --run "clean_v2=$P/clean__selfat_v2_n0" \
      --run "clean_ctl=$P/clean__selfat_v3_ctl_n0" --run "clean_uni=$P/clean__selfat_v3_uni_n0" \
      --run "grey_v2=$P/grey__selfat_v2_n0" --run "grey_ctl=$P/grey__selfat_v3_ctl_n0" \
      --run "grey_uni=$P/grey__selfat_v3_uni_n0" \
      --run "orth_none=$P/patch__none" --run "orth_v2=$P/patch__selfat_v2_n0" \
      --run "orth_ctl=$P/patch__selfat_v3_ctl_n0" --run "orth_uni=$P/patch__selfat_v3_uni_n0" \
      --diff orth_uni:orth_ctl --diff clean_uni:clean_v2 --diff grey_ctl:orth_ctl \
      --diff orth_ctl:orth_v2 --diff orth_uni:orth_v2 --diff clean_uni:clean_ctl --diff clean_ctl:clean_v2 \
      --diff grey_uni:orth_uni \
      --diff clean_v2:clean_none --diff clean_ctl:clean_none --diff clean_uni:clean_none \
      > "$E/bootstrap_$s.log" 2>&1 </dev/null || rc=$?
  done
  echo $rc > "$E/bootstrap.done"
  stamp "bootstrap (core) done ($rc)"
fi

# C. The verdict (reads only colab/selfat_v3_uni/selection.json and B).
verdict

# D. Report only: adaptive_v2's other three patches, r3_20k and adaptive_A under the same rows, with error bars.
for n in v2_A_sum v2_G_sum v2_pilot_cpu; do sweep $n $V2/$n/patch.png patch; done
sweep r3_20k $R3 patch
sweep adaptive_A $AA patch
if done0 bootstrap_extra; then stamp "bootstrap_extra skipped (done)"; else
  stamp "bootstrap (extras) start"
  rc=0
  for s in $SETS; do
    P=$E/pipeline
    RUNS=""
    DIFFS=""
    for nk in v2_A_sum:asum v2_G_sum:gsum v2_pilot_cpu:pilot r3_20k:r3 adaptive_A:A; do
      n=${nk%%:*}
      k=${nk##*:}
      RUNS="$RUNS --run ${k}_v2=$P/$n/$s/patch__selfat_v2_n0 --run ${k}_ctl=$P/$n/$s/patch__selfat_v3_ctl_n0"
      RUNS="$RUNS --run ${k}_uni=$P/$n/$s/patch__selfat_v3_uni_n0"
      DIFFS="$DIFFS --diff ${k}_uni:${k}_ctl --diff ${k}_ctl:${k}_v2"
    done
    # shellcheck disable=SC2086
    $PY $BOOT --out "$E/bootstrap_extra/$s" --n 2000 --seed 0 $RUNS $DIFFS \
      > "$E/bootstrap_extra_$s.log" 2>&1 </dev/null || rc=$?
  done
  echo $rc > "$E/bootstrap_extra.done"
  stamp "bootstrap (extras) done ($rc)"
fi

# E. Report only: the finder alone (share of patch copies found by size, clean marked share), all three
#    finders, the defense's mask; all four thresholds are kept, so each finder is read at its own.
if done0 finder; then stamp "finder skipped (done)"; else
  stamp "finder alone start"
  $PY $PFE --finder "selfat_v2_hide=$WIN" --finder "selfat_v3_ctl=$SELFAT_V3_CTL_CHECKPOINT_PATH" \
    --finder "selfat_v3_uni=$SELFAT_V3_UNI_CHECKPOINT_PATH" --patch "v2_A_orth=$V2/v2_A_orth/patch.png" \
    --patch "v2_A_sum=$V2/v2_A_sum/patch.png" --patch "v2_G_sum=$V2/v2_G_sum/patch.png" \
    --patch "v2_pilot_cpu=$V2/v2_pilot_cpu/patch.png" --patch "r3_20k=$R3" --patch "adaptive_A=$AA" \
    --patch "grey=$GREY" --set inria/val100 --set coco/person_val150 --complete none \
    --thresholds 0.3 0.5 0.7 0.9 --report-threshold 0.7 --save-examples 6 --threads 2 $SMOKE_PFE \
    --out "$E/finder" > "$E/finder.log" 2>&1 </dev/null
  echo $? > "$E/finder.done"
  stamp "finder alone done ($(cat "$E/finder.done"))"
fi

# F. Report only: the 37 unseen APDE test-split patches, both new finders (selfat_v2_hide's are in finder_checks_v1).
if done0 unseen; then stamp "unseen skipped (done)"; else
  stamp "unseen patches start"
  # shellcheck disable=SC2086
  $PY $PFE --finder "selfat_v3_ctl=$SELFAT_V3_CTL_CHECKPOINT_PATH" --finder "selfat_v3_uni=$SELFAT_V3_UNI_CHECKPOINT_PATH" \
    $UNSEEN --set inria/val100 --set coco/person_val150 --complete none --thresholds 0.3 0.5 0.7 0.9 \
    --report-threshold 0.7 --save-examples 3 --threads 2 $SMOKE_PFE --out "$E/unseen" > "$E/unseen.log" 2>&1 </dev/null
  echo $? > "$E/unseen.done"
  stamp "unseen patches done ($(cat "$E/unseen.done"))"
fi

# G. The verdict again, now with the extras in its report (same verdict: it reads only the pick's selection and B).
verdict
stamp "chain finished"
echo finished > "$E/chain.done"
```

## Appendix C: `~/jobs/selfat_v3_verdict.py` (verbatim)

```python
#!/usr/bin/env python3
"""selfat_v3 verdict (rule: outputs/defense_research/selfat_v3/RULE.md, fixed before the first training
step). Reads the study folder's colab/selfat_v3_uni/selection.json (the pool arm's pick and its bar) and
bootstrap/<set>/bootstrap.json (bootstrap_ap.py over the core runs) and decides, in this order:
INCOMPLETE / NO_BAR / NO_ROOM / NO_GAIN / TOO_COSTLY / POOL_WINS. Everything else it reads is report only.
Usage: python selfat_v3_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PICK = "v2_A_orth"  # adaptive_v2's pick: the held-out patch the verdict is about
GAIN_MIN = 0.030  # G: mean over the sets of AP50(pick, pool row) - AP50(pick, control row)
COST_LIMIT = -0.010  # K: AP50(clean, pool row) - AP50(clean, selfat_v2_n0), each set
ROOM_MIN = 0.030  # Room: mean over the sets of AP50(grey, control row) - AP50(pick, control row)
REPEAT_TOL = 0.002  # report only: selfat_v2_n0 AP50 now vs completion_check_v1
ROWS = ("none", "selfat_v2_n0", "selfat_v3_ctl_n0", "selfat_v3_uni_n0")
ARMS = ("selfat_v3_ctl", "selfat_v3_uni")
# bootstrap run-name prefixes: the core runs (decide), the extras (report only)
CORE = {"v2_A_orth": "orth", "v2_A_sum": "asum", "v2_G_sum": "gsum", "v2_pilot_cpu": "pilot"}
EXTRA = {"r3_20k": "r3", "adaptive_A": "A"}
# where each attack's AP50 sits: attack -> (pipeline folder, sweep condition)
WHERE = {"clean": (PICK, "clean"), "grey": (PICK, "grey"), **{n: (n, "patch") for n in CORE},
         **{n: (n, "patch") for n in EXTRA}}
# selfat_v2_n0 practice AP50 in completion_check_v1 (YBT cc6c640; it repeated adaptive_v2 and
# finder_checks_v1 exactly): attack -> (inria_val100, person_val150)
REPEAT = {
    "clean": (0.7179, 0.7668),
    "grey": (0.6867, 0.6190),
    "v2_A_orth": (0.4243, 0.5998),
    "v2_A_sum": (0.4748, 0.6105),
    "v2_G_sum": (0.4626, 0.6210),
    "v2_pilot_cpu": (0.7078, 0.6716),
    "r3_20k": (0.6911, 0.6815),
    "adaptive_A": (0.6934, 0.6762),
}


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def _diffs(boot):
    return {(d["a"], d["b"]): {"estimate": d["estimate"], "ci95": d["ci95"]} for d in boot.get("diffs", [])}


def _mean(per_set):
    return sum(per_set[s]["estimate"] for s in SETS) / len(SETS)


def decide(bar_passed, gain, cost, room):
    """gain, cost, room: {set: {"estimate": x, "ci95": [lo, hi]}} (G, K, Room per set). A value
    exactly at a bar passes."""
    if not bar_passed:
        return "NO_BAR", ["the pool arm's pick failed its bar (colab/selfat_v3_uni/selection.json)"]
    room_mean = _mean(room)
    if room_mean < ROOM_MIN:
        return "NO_ROOM", [
            f"with the control in front, {PICK} hurts only {100 * room_mean:+.1f} AP50 points more than a "
            f"same-size grey square (practice mean; bar +{100 * ROOM_MIN:.1f}), so this check can't tell "
            "the arms apart"
        ]
    gain_mean = _mean(gain)
    above = [s for s in SETS if gain[s]["ci95"][0] > 0]
    if gain_mean < GAIN_MIN:
        return "NO_GAIN", [
            f"the pool finder wins back {100 * gain_mean:+.1f} AP50 points more than the control against "
            f"{PICK} (practice mean), under the +{100 * GAIN_MIN:.1f}-point bar"
        ]
    if not above:
        return "NO_GAIN", [
            f"the practice mean ({100 * gain_mean:+.1f} points) clears the bar, but the 95% interval "
            "reaches 0 on both sets"
        ]
    costly = [s for s in SETS if cost[s]["estimate"] < COST_LIMIT]
    if costly:
        worst = ", ".join(f"{s} {100 * cost[s]['estimate']:+.1f}" for s in costly)
        return "TOO_COSTLY", [
            f"the pool finder wins back {100 * gain_mean:+.1f} points more than the control against {PICK}, "
            f"but costs more than {-100 * COST_LIMIT:.1f} point on clean photos next to selfat_v2_n0 ({worst})"
        ]
    return "POOL_WINS", [
        f"the pool finder wins back {100 * gain_mean:+.1f} points more than the control against {PICK} "
        f"(practice mean; interval above 0 on {', '.join(above)}), at a clean cost no worse than "
        f"{100 * COST_LIMIT:+.1f} point next to selfat_v2_n0 on each set; {PICK} still hurt "
        f"{100 * room_mean:+.1f} points more than grey against the control. A transfer check, not "
        "robustness: the next step is a fresh adaptive attack on the pool arm's pick"
    ]


def build(E):
    E = Path(E)
    out = {"study": "selfat_v3", "pick_patch": PICK, "verdict": None, "reasons": [],
           "rule": {"gain_min": GAIN_MIN, "cost_limit": COST_LIMIT, "room_min": ROOM_MIN,
                    "repeat_tol": REPEAT_TOL, "sets": list(SETS)},
           "picks": {}, "gain": {}, "cost": {}, "room": {}, "missing": [],
           "report": {"pool_vs_control": {}, "control_vs_v2": {}, "ap50": {}, "clean_total": {},
                      "final_check": None},
           "repeat": {"ok": None, "checks": []}}
    selections = {arm: _load(E / "colab" / arm / "selection.json") for arm in ARMS}
    for arm, sel in selections.items():
        if sel is not None:
            best = sel.get("best", {})
            out["picks"][arm] = {"passed": sel.get("passed"), "step": best.get("step"),
                                 "threshold": best.get("threshold"), "score": best.get("score"),
                                 "max_clean_area": best.get("max_clean_area")}
    if selections["selfat_v3_uni"] is None:
        out["missing"].append("colab/selfat_v3_uni/selection.json")
    core = {s: _load(E / "bootstrap" / s / "bootstrap.json") for s in SETS}
    extra = {s: _load(E / "bootstrap_extra" / s / "bootstrap.json") for s in SETS}
    results = {n: _load(E / "pipeline" / n / "results.json") for n in (*CORE, *EXTRA)}
    # decision inputs: G, K and Room per set, from the core bootstrap
    wanted = {"gain": ("orth_uni", "orth_ctl"), "cost": ("clean_uni", "clean_v2"), "room": ("grey_ctl", "orth_ctl")}
    for s in SETS:
        if core[s] is None:
            out["missing"].append(f"bootstrap/{s}/bootstrap.json")
            continue
        d = _diffs(core[s])
        for slot, key in wanted.items():
            if key in d:
                out[slot][s] = d[key]
            else:
                out["missing"].append(f"bootstrap/{s}: diff {key[0]}:{key[1]}")
        for row in ("v2", "ctl", "uni"):
            if (f"clean_{row}", "clean_none") in d:
                out["report"]["clean_total"].setdefault(row, {})[s] = d[(f"clean_{row}", "clean_none")]
    # report only: pool - control and control - selfat_v2 for every attack, AP50 per row, the repeat check
    for boots, names in ((core, {"clean": "clean", PICK: "orth"}),
                         (extra, {n: k for n, k in {**CORE, **EXTRA}.items() if n != PICK})):
        for n, k in names.items():
            for s in SETS:
                d = _diffs(boots[s]) if boots[s] else {}
                if (f"{k}_uni", f"{k}_ctl") in d:
                    out["report"]["pool_vs_control"].setdefault(n, {})[s] = d[(f"{k}_uni", f"{k}_ctl")]
                if (f"{k}_ctl", f"{k}_v2") in d:
                    out["report"]["control_vs_v2"].setdefault(n, {})[s] = d[(f"{k}_ctl", f"{k}_v2")]
    for attack, (folder, cond) in WHERE.items():
        r = results.get(folder)
        for s in SETS:
            rows = r["datasets"].get(s, {}) if r else {}
            vals = {row: rows.get(row, {}).get(cond) for row in ROWS}
            if any(v is not None for v in vals.values()):
                out["report"]["ap50"].setdefault(attack, {})[s] = vals
            now = vals["selfat_v2_n0"]
            if now is not None:
                ref = REPEAT[attack][SETS.index(s)]
                out["repeat"]["checks"].append({"attack": attack, "set": s, "before": ref, "now": now,
                                                "diff": round(now - ref, 4), "ok": abs(now - ref) <= REPEAT_TOL})
    checks = out["repeat"]["checks"]
    out["repeat"]["ok"] = all(c["ok"] for c in checks) if checks else None
    final = _load(E / "colab" / "selfat_v3_final" / "summary.json")
    if final is not None:
        out["report"]["final_check"] = final
    if out["missing"]:
        out["verdict"], out["reasons"] = "INCOMPLETE", ["missing: " + "; ".join(out["missing"])]
        return out
    bar_passed = bool(selections["selfat_v3_uni"].get("passed"))
    out["verdict"], out["reasons"] = decide(bar_passed, out["gain"], out["cost"], out["room"])
    out["gain"]["mean"] = _mean(out["gain"])
    out["room"]["mean"] = _mean(out["room"])
    return out


def _pts(x):
    return f"{100 * x:+.1f}"


def _ci(c):
    return f"({100 * c[0]:+.1f}, {100 * c[1]:+.1f})"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def to_md(v):
    L = [f"# selfat_v3 verdict: {v['verdict']}", ""]
    L += [f"- {r}" for r in v["reasons"]]
    L += ["", f"Rule (fixed before the first training step), checked in this order: INCOMPLETE if a needed "
          f"result is missing; NO_BAR if the pool arm's pick failed its bar; NO_ROOM if, with the control "
          f"in front, {PICK} hurts less than {100 * ROOM_MIN:.1f} AP50 points more than grey (practice mean); "
          f"NO_GAIN if the pool row wins back less than +{100 * GAIN_MIN:.1f} points more than the control "
          f"against {PICK} (practice mean) or that gain's 95% interval reaches 0 on both sets; TOO_COSTLY if "
          f"the pool row's clean AP50 is more than {-100 * COST_LIMIT:.1f} point below selfat_v2_n0's on "
          "either set; else POOL_WINS. A value exactly at a bar passes. Points = AP50 x 100. Practice sets "
          f"only; {PICK} and the other adaptive_v2 patches were made against selfat_v2_n0, so this is a "
          "transfer check, not an adaptive attack on the new finders.", ""]
    for arm, p in v["picks"].items():
        L.append(f"- {arm} pick: step {p['step']} at threshold {p['threshold']}, bar passed = {p['passed']}, "
                 f"score {p['score']}, max clean area {p['max_clean_area']}")
    if all(s in v["gain"] and s in v["cost"] and s in v["room"] for s in SETS):
        L += ["", f"| Set | G = pool - control vs {PICK} | 95% interval | K = clean, pool - selfat_v2 | "
              "95% interval | Room = grey - pick, control row |", "|---|---|---|---|---|---|"]
        for s in SETS:
            g, k, r = v["gain"][s], v["cost"][s], v["room"][s]
            L.append(f"| {s} | {_pts(g['estimate'])} | {_ci(g['ci95'])} | {_pts(k['estimate'])} | "
                     f"{_ci(k['ci95'])} | {_pts(r['estimate'])} |")
        if "mean" in v["gain"]:
            L.append(f"| practice mean | {_pts(v['gain']['mean'])} | | | | {_pts(v['room']['mean'])} |")
    L += ["", "## Every attack (report only; AP50 per defense row)", "",
          "| Attack | Set | none | selfat_v2_n0 | selfat_v3_ctl_n0 | selfat_v3_uni_n0 | pool - control | "
          "95% interval | control - selfat_v2 | 95% interval |", "|---|---|---|---|---|---|---|---|---|---|"]
    for attack, per in v["report"]["ap50"].items():
        for s, vals in per.items():
            g = v["report"]["pool_vs_control"].get(attack, {}).get(s)
            c = v["report"]["control_vs_v2"].get(attack, {}).get(s)
            L.append(f"| {attack} | {s} | " + " | ".join(_ap(vals[r]) for r in ROWS) + " | "
                     f"{_pts(g['estimate']) if g else 'n/a'} | {_ci(g['ci95']) if g else ''} | "
                     f"{_pts(c['estimate']) if c else 'n/a'} | {_ci(c['ci95']) if c else ''} |")
    for row, per in v["report"]["clean_total"].items():
        for s, c in per.items():
            L.append(f"\nClean cost of the whole defense, {row} row - none, {s}: {_pts(c['estimate'])} {_ci(c['ci95'])}")
    if v["report"]["final_check"]:
        L += ["", "Colab final check (report only): " + json.dumps(v["report"]["final_check"])]
    rep = v["repeat"]
    bad = [c for c in rep["checks"] if not c["ok"]]
    L += ["", f"Repeat check (selfat_v2_n0 now vs completion_check_v1, tolerance {REPEAT_TOL}): "
          + ("not run" if rep["ok"] is None else "passed" if rep["ok"] else "FAILED") + f" ({len(rep['checks'])} numbers)"]
    L += [f"- {c['attack']} {c['set']}: before {c['before']}, now {c['now']}" for c in bad]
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

## Appendix D: `~/jobs/selfat_v3_launch.sh` (verbatim)

```sh
#!/bin/sh
# Launch the selfat_v3 NUC chain in the background. Refuses if there's no RULE.md yet, or if the chain is
# running or finished.
E="$HOME/YOLO-Bad-Triangle/outputs/defense_research/selfat_v3"
mkdir -p "$E"
if [ ! -f "$E/RULE.md" ]; then echo "no $E/RULE.md: the rule comes first"; exit 1; fi
if [ -f "$E/chain.done" ]; then echo "chain.done exists: finished (remove it to re-run failed stages)"; exit 0; fi
if ps -eo cmd | grep -q '[s]elfat_v3_chain'; then echo "chain already running"; exit 0; fi
nohup sh "$HOME/jobs/selfat_v3_chain.sh" >> "$E/chain.log" 2>&1 < /dev/null &
echo "launched: pid $!"
```

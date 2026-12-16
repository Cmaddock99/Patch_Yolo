# fortify_v3: hardening with a much smaller learning rate and background patches on every photo (rule)

Fixed 2026-12-10 12:13 PST by Hermes (Claude), before the Colab run, with Colin's OK ("ok. thank you", 2026-12-10 12:13, given on the review copy of this rule). Committed copy: AP `docs/research/fortify_v3_rule_2026-12-10.md`; the git timestamp is the proof it came first. Practice sets only; no test set is touched.

## Question

The second hardening try `fortify_v2` (Dec 9, Results Tables §AA) kept the protection and shrank the fake-person shortcut, but it came back STOP on two of its three bars:

- **Cut: met.** It cut `r3_20k`'s damage by +30.1 points (bar +5.0; the pilot +28.8).
- **Clean cost: missed.** It lost 3.35 points of clean COCO AP50 (95% −4.60 to −1.96; bar 1.0), the same as the pilot (−3.35; v2 − pilot +0.01, 95% −1.07 to +1.08).
- **Fake people: missed.** A held-out patch alone on the 218 person-free photos drew a person on 4.6% of them (bar 2%; the pilot 19.4%).

Its extra runs show where the clean cost comes from (COCO practice set, paired 95% intervals):

- **The fine-tune itself:** v2's control (the same fine-tune, no patches) lost 1.32 points (−2.20 to −0.31), over the bar on its own.
- **Training with patches** added 2.02 more (v2's candidate − its control, −3.35 to −0.71).
- **v2's fix 1** (no warm-up, held loss) moved neither measurably: control − the pilot's control +0.35 (−0.62 to +1.50); patches without background − the pilot −0.35 (−1.43 to +0.76). It did take fake people from 19.4% to 8.1%.
- **Background patches on half the photos** took fake people from 8.1% to 4.6% (TC-EGA alone: 26 → 15 of 218 photos), with no measurable change in the cut (+30.1 vs +29.7) or the clean cost (+0.36, −0.59 to +1.31).

fortify_v2's rule named the next step for each miss: for the clean cost, the options PDF's settings-only fixes (a lower lr or fewer epochs), read against the control's cost; for fake people, InsCAT's contrastive feature loss (SICA, new code) or more background patches (`--bg-frac 1.0`). In Colin's status check on 2026-12-10, Hermes recommended the two settings-only fixes together, and Colin said to go ahead. This study asks v2's three questions again:

1. Does the candidate stay within 1 point of YOLO26n on clean photos, on both practice sets?
2. Does it still cut `r3_20k`'s damage by at least 5 points?
3. Does a patch on its own stay under 2% fake people?

## The four runs (Colab T4; notebook `experiments/fortify_v3_colab.ipynb`, AP `committed with this rule`; YBT `lab.fortify` at `a294918`, unchanged since fortify_v2)

| Setting | All four runs (changes from fortify_v2 in bold) |
|---|---|
| Start | YOLO26n (`yolo26n.pt`, sha256 `9b09cc8b…`, the weights every lab score uses) |
| Training photos | the pilot's 2,577 (the same build, below); 15 epochs, batch 16 with an optimizer step every 64 photos (`nbs` 64), 640 px |
| Optimizer | SGD, **lr0 0.0003 (`lo`, `ctl`, `half`) or 0.0008 (`mid`)**, falling linearly to a tenth of that (`lrf` 0.1); v2: 0.002. Ultralytics' default momentum 0.937 and weight decay 0.0005; no warm-up (`--warmup-epochs 0`, as in v2) |
| Loss | YOLO26's end-to-end loss held at the end of its schedule from the first step (`--loss-schedule final`: one-to-many weight 0.1, one-to-one 0.9), as in v2. A resumed run holds it too |
| Augmentation | ultralytics 8.4.23 defaults: mosaic (off for the last 3 epochs), left-right flips, HSV jitter, scale ±50%, shift 10% |
| Precision | T4 GPU (the notebook refuses any other); mixed precision (fp16) for the training step; the adversary's inner steps in fp32 |
| Validation | only after the last epoch (ultralytics always runs that one), so no checkpoint is picked on practice photos. The scored weights are `weights/last.pt` (ultralytics' EMA weights at the end) |
| Seed | 0, `deterministic=True` (warn-only for GPU ops without a deterministic kernel; Colab GPU runs aren't bit-reproducible) |
| Software | ultralytics 8.4.23 (pinned by the notebook, the version the lab scores with) on Colab's own torch; both versions are recorded in each run's `fortify_args.json` |

**The main change: a learning rate near where YOLO26n's own training ended.**

- **Why:** v2's control lost 1.3 points on clean COCO with no patches at all, so the fine-tune itself has to move YOLO26n less.
    - YOLO26n's own training (`train_args` in `yolo26n.pt`: MuSGD, 245 epochs, batch 128, linear decay from lr0 0.0054 with `lrf` 0.0495) ran its last epoch at lr 0.00029; its schedule ends at lr0 × `lrf` = 0.00027. MuSGD is a different optimizer, so the match is approximate.
    - v2's runs started about 7 times higher (0.002) and ran their last epoch at 0.00032 (`results.csv`), about where stock training ended.
- **`lo` (the candidate): 0.0003,** the stock end lr rounded to one figure. It is 6.7 times smaller than v2's at every step, so summed over the run the model gets 15% of v2's learning rate.
- **`mid`: 0.0008,** the geometric middle between 0.0003 and v2's 0.002 (√(0.0003 × 0.002) ≈ 0.00077).
- **What it may cost: the patch learning slows too.** v2's training log shows how fast the model caught up with its pool:
    - the pool's hiding loss before its inner steps (higher = the model resists the patches more) rose from 1.28 in epoch 1 to 1.79 in epoch 5, most of the way to its level over epochs 6–15 (mean 1.91, range 1.68–2.28; the last 3 epochs, without mosaic, patch about half as many people per step);
    - those first 5 epochs had about half of v2's summed learning rate (4.4 of 8.7 lr0-epochs);
    - `lo`'s whole run sums to about v2's first 1.3 epochs. So its cut may be well under v2's +30.1. The 5-point bar leaves room, and `mid` shows what a middle lr keeps.
- **Kept from v2 on purpose:**
    - **15 epochs.** The pool gets the same number of updates as in v2; only the size of the model's steps changes. Fewer epochs would change both.
    - No warm-up, the held loss, `lrf` 0.1, mosaic, and the pool and its settings.

**Background patches on every photo** (`--bg-frac 1.0` in `lo` and `mid`; v2: 0.5; `half` keeps 0.5).

- **Which photos:** every training photo, with or without people, gets background patches in every batch.
- **Where:** up to 2 squares that overlap no person box, no torso patch and each other (`lab.fortify.patches.background_squares`). Sides are log-uniform in [16 px, 0.25 × the photo's shorter side]. Each square gets 50 random tries, then is skipped, so a crowded photo can get fewer or none.
- **Which patch:** a photo that also has torso patches gets its own adapted copy, the same patch as on its people, so the only difference is that nobody is under it. Other photos get a random meta-patch from the pool as it stands.
- **Labels:** none. A person box there counts against the model.
- **Randomness:** a separate random stream (`bg_rng`, saved with the adversary), so the torso patches get exactly the draws they would get without background patches (tested in fortify_v2).

**The runs:**

- **`fortify_v3_lo` (the candidate; the verdict is about it):** lr0 0.0003, the patch pool, background patches on every photo.
- **`fortify_v3_ctl` (report only):** lr0 0.0003 without patches (`NoAdversary`). It shows the plain fine-tune's clean cost at the new lr (v2's control: +0.4 INRIA / −1.3 COCO).
- **`fortify_v3_mid` (report only):** `lo` with lr0 0.0008. It shows how the cut, the clean cost and fake people move with the lr. If `lo` misses the cut, `mid` shows whether a middle lr keeps it.
- **`fortify_v3_half` (report only):** `lo` with background patches on half the photos, as in v2. `lo` − `half` is what the extra background patches change; `half` − v2's candidate is what the lr alone changes.
- **The patch pool (every patch run, unchanged from the pilot and v2):** 64 meta-patches stored at 300 px.
    - **Starts:** the 50 APDE training-split patches in `patch_pool_v1` (every TC-EGA variant left out, so `r3_20k`'s ancestor isn't in it), plus 7 uniform-noise and 7 mid-grey starts.
    - **Step sizes:** each meta-patch has a fixed step size, log-uniform in [0.004, 0.016].
    - **Placement:** each photo with a labelled person gets patches with probability 0.5 per batch. A copy of one random meta-patch goes on every labelled person's torso: side 0.25 × box height (at least 16 px), centred at 35% of the box height, smallest person first. That is the lab's `all_persons_torso`.
    - **Inner steps:** the copy takes 5 signed-gradient steps of its step size against the boxmax hiding loss of its people (top raw one-to-one person logit per box, hinged at −1.5), with the model in eval mode.
    - **Meta update:** REPTILE with β = 0.25.
    - **Labels:** unchanged.
- **Order:** lo, ctl, mid, half, in one Run all, so the candidate and its control finish first. Each run resumes from its `last.pt` and adversary state if Colab stops.

The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/fortify_v3_rule_2026-12-10.md): do not edit -------------
TRAINER = f'PYTHONPATH={C}/ybt/src PYTHONDONTWRITEBYTECODE=1 python {C}/ybt/scripts/training/train_fortify.py'
COMMON = (f'--data {C}/fortify_data/data.yaml --model {C}/weights/yolo26n.pt --out {q(RUNS)} '
          '--epochs 15 --batch 16 --nbs 64 --imgsz 640 --optimizer SGD --lrf 0.1 '
          '--warmup-epochs 0 --loss-schedule final --close-mosaic 3 --seed 0 --workers 2 --amp 1 --log-every 20')
POOL = (f'--adversary patch_pool --pool-dir {C}/patch_pool_v1 --pool-noise 7 --pool-grey 7 '
        '--patch-frac 0.5 --inner-steps 5 --step-min 0.004 --step-max 0.016 --beta 0.25 '
        '--person-scale 0.25 --min-patch-px 16 --margin -1.5 --patch-size 300')
BG = '--bg-count 2 --bg-min-px 16 --bg-max-frac 0.25'
ARMS = {
    'fortify_v3_lo': f'--lr0 0.0003 {POOL} --bg-frac 1.0 {BG}',
    'fortify_v3_ctl': '--lr0 0.0003 --adversary none',
    'fortify_v3_mid': f'--lr0 0.0008 {POOL} --bg-frac 1.0 {BG}',
    'fortify_v3_half': f'--lr0 0.0003 {POOL} --bg-frac 0.5 {BG}',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

## Training photos (the pilot's build: `scripts/training/build_fortify_data.py`, YBT `286ea5a`; NUC `outputs/defense_research/fortify_v1/data/`, unchanged)

- **COCO `person_train`, 2,063 photos,** with their full Ultralytics 80-class labels, and **INRIA `train514`, 514 photos.** INRIA's labels miss many people, so its 1,048 labelled people are joined by 1,214 that YOLO26n detects at conf ≥ 0.4 and that overlap no label at IoU ≥ 0.5.
- **Validation:** the practice photos (`inria_val100` + `person_val150`, person labels). They feed only ultralytics' own end-of-run report.
- **Not trained on:** no practice or test photo (the build refuses any training photo whose sha256 matches one). No patch these runs are judged on is in the pool: `r3_20k`, TC-EGA, `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`.
- **On Colab:** the photo folders are rebuilt from Drive's `patchsets_v2.tar`. The MANIFEST pins every code, data, weight and pool input byte for byte to fortify_v2's (all 17 pins equal, checked when the inputs were built), and the notebook checks every input before any GPU time.

## Measures (NUC, `~/jobs/fortify_v3_chain.sh`, Appendix B, after the runs)

- **Same photos:** every model scores the practice photos the lab already attacked YOLO26n with. These are the same saved photos, with the patches placed on YOLO26n's clean detections, and the same validation settings (`scripts/analysis/bootstrap_ap.py --model`). YOLO26n's own numbers must reproduce the official ones exactly; `bootstrap_ap.py` refuses otherwise.
- **Models:** YOLO26n (`base`); this study's four runs (`lo`, `ctl`, `mid`, `half`, each `weights/last.pt`); and v2's candidate and control (`v2mat`, `v2ctl`), so every comparison with v2 is paired on the same photos.

| Photos | Run dir (per practice set) | YOLO26n AP50 (INRIA / COCO) |
|---|---|---|
| clean | `completion_check_v1/pipeline/v2_A_orth/<set>/clean__none` | 0.7159 / 0.7836 |
| `r3_20k` | `completion_check_v1/pipeline/r3_20k/<set>/patch__none` | 0.2468 / 0.5579 |
| grey square | `completion_check_v1/pipeline/r3_20k/<set>/grey__none` | 0.6753 / 0.6346 |
| `v2_A_orth` (report only) | `completion_check_v1/pipeline/v2_A_orth/<set>/patch__none` | 0.3409 / 0.6001 |
| `v3_R_orth_s12000` (report only) | `adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none` | 0.3586 / 0.6032 |
| `fa1_r3_s4000` (report only; the strongest patch trained against the pilot) | `fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none` | 0.3117 / 0.5925 |

- **Damage** of a patch for a model = AP50(clean) − AP50(patched), with the same model on the same photos.
- **C** (per set) = AP50(`lo`, clean) − AP50(YOLO26n, clean).
- **R** (per set) = damage(YOLO26n, `r3_20k`) − damage(`lo`, `r3_20k`): how much of the patch's damage the hardening removes. **R̄** = the mean of the two sets.
- **F (fake people):**
    - **How a photo counts:** `scripts/patch_only_fp.py` with its defaults pastes each patch alone, centred, with side 0.25 × the photo's shorter side, on the 218 person-free COCO photos (`coco/val2017_subset500` minus every photo with a person label). A photo counts when the model draws more person boxes over the patch (conf 0.25) than it did on that photo with no patch.
    - **F** = the mean, over the three held-out patches (`r3_20k`, TC-EGA yolov5 and `fa1_r3_s4000`), of the share of the 218 photos that count. None of the three was in the training pool.
    - **Report only:** a grey and a uniform-noise square. The pool starts from such squares, so they don't count as held out.
    - **Patch files:** those of `fortify_v1_attack`'s post-hoc check, as in v2. The chain compares them byte for byte with their sources.
- **Precision and intervals:** AP50 = person AP50 at full precision. The paired 95% intervals (2,000 photo resamples, seed 0) are reported, not used by the verdict.

## Verdict (fixed now; `~/jobs/fortify_v3_verdict.py`, Appendix C)

| Verdict | When |
|---|---|
| **GO** (worth the full hardening run) | C ≥ −0.010 on both sets **and** R̄ ≥ +0.050 **and** F ≤ 0.020 |
| **STOP** | C < −0.010 on either set (more than 1 point lost on clean photos) |
| **STOP** | R̄ < +0.050 |
| **STOP** | F > 0.020 (a held-out patch alone reads as a person on more than 2% of the person-free photos, on average) |
| INCOMPLETE | a needed number is missing, or a fake-people file covers other than the 218 photos (exit code 2; fix and re-run the scoring, nothing else) |

A STOP lists every bar it missed. A number within 1e-9 of a bar meets it (float noise from the subtractions). The verdict is about `lo` only: `mid` and `half` are report only, so a report-only run that meets every bar can't stand in for a candidate that misses one (tested).

**Why these bars:** v2's, unchanged, so v3 is judged the way v1 and v2 were. 1 point clean and 5 points cut are the pilot's. 2% fake people is about twice the plain fine-tunes' level (the pilot's control 0.9%, v2's 1.1%) and a tenth of the pilot's 19.4%: a hardened detector that draws people around patches is easy to abuse with false alarms. The 3 × 218 = 654 tries make 13 photos pass and 14 fail.

**What each verdict leads to** (a proposal; Colin decides; each step needs its own rule):

- **GO:** the full hardening run with `lo`'s settings (longer, possibly a bigger pool). Then the test that counts: a fresh patch trained against the hardened model and scored once on the test sets with MAT's evaluation grid, random starts and a gradient-free check. A GO here is never reported as robustness, because no patch in this study was made against a v3 model.
- **STOP on the clean cost:** the learning rate isn't enough. Read `ctl`:
    - if the plain fine-tune still costs about a point at lr0 0.0003, the training set is the suspect (2,577 photos, every one with people, against YOLO26n's training on all of COCO): more and broader COCO photos, as InsCAT trains on all of COCO train2017;
    - if only the patch runs cost, a loss that keeps clean outputs near stock YOLO26n's, or HARP's add-on modules (both new code).
- **STOP on the cut, with the clean bar met:** `lo` is too gentle. If `mid` meets all three bars, a confirmation run at `mid`'s lr; otherwise an lr between the two.
- **STOP on fake people, with the other bars met:** background patches alone aren't enough (`lo` − `half` shows what doubling them did). Next: InsCAT's contrastive feature loss (SICA; new code).

## Always reported (can't change the verdict)

- **Every AP50:** 7 models × 6 photo sets × 2 practice sets, with paired 95% intervals for:
    - `lo`, `ctl`, `mid` and `half` − YOLO26n;
    - `lo` − `ctl` (what the patches cost and buy at the new lr);
    - `lo` − `mid` (the lr, with background patches on every photo);
    - `lo` − `half` (the extra background patches);
    - `ctl` − `v2ctl` (the lr, without patches) and `half` − `v2mat` (the lr, with background patches on half the photos);
    - `lo` − `v2mat` (both changes together).
- **The report-only runs:** the cut, clean cost and fake people of `ctl`, `mid`, `half` and v2's candidate next to `lo`'s.
- **The control:** if it also clears the 5-point bar, the write-up says this study doesn't show the cut comes from the patches.
- **The adaptive patches:** damage cuts for `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`, which no v3 model saw (Bayer 2026: a new defense faces the old patches too).
- **Patch vs grey square** for each model (AP50 grey − AP50 patched).
- **Fake people:** all 5 patches × 7 models, with each model's baseline (photos already drawing a person at the centre without a patch).
- **Training:**
    - the adversary's hiding loss before → after its inner steps over the run (does the pool still bite at the smaller lr?);
    - background patches per step;
    - the held loss weight in each run's log;
    - seconds per step, GPU minutes and compute units used;
    - ultralytics' end-of-run person AP50 on the practice photos (its own validator).
- **Repeat check:** 36 AP50 numbers (YOLO26n and v2's candidate and control on the 6 photo sets) against the lab's earlier runs (tolerance 0.002), and 15 fake-people counts against fortify_v2's (exact).
- **Threat scope:** one torso patch per person at 0.25 × person height. Full-body textures and scattered small patches are untested.

## Order and timing

1. **After Colin's OK:** Hermes opens the notebook in Colin's Colab tab. Colin picks the T4, clicks Run all and approves Drive. It takes about 3.5 hours, an estimate from v2 (59.0 and 59.5 min per patch run, 15.4 min for the control), and uses about 5 of the 250.2 compute units left. The tab must stay open; if the page freezes, a reload is safe (the runs keep going on Colab's machine).
2. **Then on the NUC:** Hermes copies `colab/runs/fortify_v3_{lo,ctl,mid,half}/` from Drive to `fortify_v3/colab/` and launches the scoring (`~/jobs/fortify_v3_launch.sh`, Appendix A; the scoring smoke took 62 min).
3. Verdict and write-up.
4. **Cutoff:** the Colab runs count only if all four finish by 2026-12-17 23:59 PST. After that, this rule lapses and a new OK is needed.

## Built and checked before launch

- **YBT: no new code.** Every option these runs use is in `lab.fortify` at `a294918` (merged 2026-12-09 for fortify_v2; its tests and the full suite passed then). `--bg-frac` accepts any share in [0, 1].
- **AP `committed with this rule`:** the notebook generator, the notebook, and `tests/patch_tests/test_fortify_v3_notebook.py` (10 tests: the 9 that don't read this rule passed before it was fixed; the one that reads its settings block runs in the rule's commit). The test checks:
    - the settings cell equals this rule's;
    - the real trainer's argument parser reads all four runs as above;
    - `lo` and `mid` differ only in the lr, `lo` and `half` only in the share of photos with background patches, and `lo` and `ctl` only in the patches;
    - against v2's notebook, the lr is the only change in `ctl` and `half`, and the lr plus the background share in `lo` and `mid`;
    - the notebook refuses any GPU but a T4 and any ultralytics but 8.4.23;
    - run order, resume and skip work;
    - the input check covers everything the runs read;
    - the output helper shows at most one progress-bar line every 30 s on screen (plus each bar's 100% line) and writes every line to `console.log`.
    - **Mutation check:** 39 one-line breakages of the generator, every one caught (`fortify_v3/build/notebook_test_mutants.{py,log}`; no bytecode, the generator's cached `.pyc` removed before each).
- **The output helper is new in this notebook.** v2's Colab page stopped responding during its second run (found frozen at 14:11 on 2026-12-09; the runs went on unaffected, and a reload fixed the page). Each v2 patch run printed about 2,500 progress-bar lines (385 KB in its `console.log`). The thinning changes only what the page shows.
- **Verdict:** fake-result test `~/jobs/test_fortify_v3_verdict.py`, 38 checks passed. They cover:
    - every branch, and each bar exactly met and just missed (fake people: 13 of 654 passes, 14 fails);
    - grey and noise not counting;
    - a report-only run that meets every bar not rescuing a failing candidate, and report-only runs that miss every bar not sinking a passing one;
    - a fake-people file over the wrong photos giving INCOMPLETE;
    - missing files giving INCOMPLETE while report-only gaps don't block;
    - the attribution notes;
    - repeat failures showing without changing the verdict.
    - **Mutation check:** 24 one-line breakages of the verdict, every one caught (`fortify_v3/build/script_mutants.{py,log}`; each in a fresh folder without bytecode).
- **Inputs:** `fortify_v3_inputs.tar` (17.3 MB, sha256 `b1c17a753b6c66afd14dc4c45fdfd510f33069dc7bac66ff30511c56dfa3e7b8`) and its MANIFEST (`3d784d341510bcf1ab7608f08cc9da698f42b6834d292170aeee5f4e8b4e6d8e`).
    - Both are built from committed HEADs by `~/jobs/fortify_v3_build_inputs.sh`, which also checks that every training-set photo is a byte copy of the photo `sources.json` names.
    - Against fortify_v2's MANIFEST, all 17 pins are equal: code, data, weights and pool.
    - Copied to Drive `colab/fortify_v3/` 2026-12-10 09:23 (sha256 checked on the copies).
- **Pre-flight** (`~/jobs/fortify_v3_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`, tiny CPU settings): passed on 2026-12-10, 09:25.
    - **Inputs:** every Run all printed `ALL INPUTS MATCH` after rebuilding the training set.
    - **Cut-off and resume:** Run all #1 was cut during the `lo` run's epoch 2 of 3 (after 17 s). Run all #2 resumed it (ultralytics: "Resuming training … from epoch 2 to 3") with the loss weight held at 0.1.
        - **Pool:** restored exactly. The 55 meta-patches not drawn since the cut came back bit-identical to the saved pool; 7 of the 9 drawn ones moved (a patch whose people are all hidden already gets a zero step). Step sizes unchanged.
        - **Background patches:** their random stream came back and advanced.
        - Run all #2 then trained the `ctl`, `mid` and `half` runs (73 s in all).
    - **Each run's settings:** every run's first-epoch learning rate was exactly its lr0 in all three parameter groups (0.0003 in `lo`, `ctl` and `half`; 0.0008 in `mid`), so no warm-up; every log shows the held weight 0.1; each run's recorded settings carry its background share (1.0, 0, 1.0, 0.5).
    - **Background patches:** `lo` logged 55, `mid` 47 and `half` 20; the control logged no adversary step.
    - **Output helper:** the page showed 35 of the runs' 54 progress-bar lines; every `console.log` kept all of them.
    - **Skip:** Run all #3 skipped all four runs (6 s).
- **Scoring smoke** (`F3_OUT=/tmp/f3_smoke`, YOLO26n's own weights standing in for all four runs): 2026-12-10, 09:32–10:34 (62 min), every stage exited 0.
    - **Same scores:** all 48 stand-in AP50s (4 runs × 6 photo sets × 2 practice sets) equalled YOLO26n's at full precision; all 84 paired differences among the stand-ins and YOLO26n, and both ends of every interval, were exactly 0.
    - **v2 as reference rows:** the 36 AP50s of YOLO26n and v2's candidate and control equalled fortify_v2's official ones exactly, and the 36 comparisons of a stand-in with a v2 model (`ctl` − `v2ctl`, `half` − `v2mat`, `lo` − `v2mat`) were exact mirrors of fortify_v2's own estimates and intervals.
    - **Fake people:** every stand-in's counts equalled YOLO26n's, over 218 photos; YOLO26n's and v2's candidate's and control's equalled fortify_v2's files.
    - **Repeat check:** passed on 51 numbers.
    - **Verdict:** STOP, its only reason a +0.0 cut, as it must be with unchanged weights. So the chain scores other weights exactly as the lab scores YOLO26n. Smoke files: `fortify_v3/probes/smoke/` (without the stand-in weights); check `fortify_v3/build/smoke_check.{py,log}`.

## Findings used / set aside

- **Used**
    - **YOLO26n's own training record** (`train_args` in `yolo26n.pt`): the lr anchor. Its last epoch ran at 0.00029; `lo` starts at 0.0003.
    - **Metzen 2021 MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): the method, as in the pilot and v2 (meta-patch pool, fixed log-uniform step sizes, a few signed-gradient inner steps, REPTILE with β = 0.25). Their detection setup placed every patch off the objects (Sec. C.4); background patches on every photo bring that placement to every training photo, next to the lab's on-person threat.
    - **Huang 2026 InsCAT** (`huang2026_inscat_shortcut_resistant_at.md`): the "patch texture shortcut" and its required false-positive metric (the F bar). Their guard (Sec. 3.6) reweights the losses during training to keep clean validation within 0.03 of its epoch-0 value, the same worry as the C bar. Their ablation without SICA kept the shortcut; v2 showed plain unlabelled negatives cut it by 43% at half coverage (8.1% → 4.6%), and `lo` − `half` measures full coverage.
    - **Li 2025 PBCAT** (`li2025_pbcat_patch_composite_at.md`): a patch on the person boxes with a 50% chance (theirs per box, ours per photo), as before. Its warning still stands: detector adversarial training wants an adversarially pre-trained backbone, which YOLO26n lacks.
    - **Tramèr 2020 and Athalye 2018:** a non-adaptive check can rule a defense out, never in. GO leads to a fresh patch trained against the hardened model and never to a robustness claim.
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the hardened model also faces the old adaptive patches, including `fa1_r3_s4000`, the one trained against the pilot (report only).
- **Set aside**
    - **Fewer epochs** (the other settings-only fix): it would also cut the pool's updates. Keeping 15 epochs makes the lr the only difference from v2 in `ctl` and `half`.
    - **InsCAT's SICA loss** (new loss code, with the backbone frozen): the next step if F fails. Their full method also renders 3D clothing, which doesn't fit our 2D torso-patch threat.
    - **InsCAT's guard:** new code, and it would steer training with validation photos, which here are the practice photos the verdict scores.
    - **InsCAT's training on all of COCO, a clean-output loss, and HARP add-on modules** (`cai2023_harp_hyperplasia_modules.md`): new data or new code, for a STOP on the clean cost that this lr doesn't fix.
    - **MAT's full evaluation grid and a fresh adaptive attack:** they belong to the full run's exam, not to this decision test.
    - **PBCAT's global L∞ noise, sub-patch selection and free-AT replay:** as before, one adversary keeps the result readable.
    - **Training on any patch the runs are judged on,** which would make this test meaningless.

## Changes from the plan (Hermes's recommendation in Colin's status check, START HERE 2026-12-10 08:45: a gentler fine-tune, lower lr0 and/or fewer epochs, plus `--bg-frac 1.0`; existing flags only; the same three-run layout; about 2.5 T4 hours / 3.5 units)

1. **The learning rate, not the epochs** (the plan left both open): fewer epochs would also cut the pool's updates (see Set aside).
2. **A fourth run, `mid`** (report only). `lo`, `half` and `ctl` are the plan's three runs: the candidate, the candidate with v2's background share, and the control. `mid` shows what a middle lr does, so a STOP on the cut points at the next lr without another exploratory round. The candidate is fixed in advance, so `mid` can't change the verdict.
3. **Cost:** about 3.5 T4 hours and 5 units, instead of 2.5 hours and 3.5.
4. **The notebook thins progress-bar lines on screen** (`console.log` keeps every line), after v2's page froze.

Colin said to go ahead on 2026-12-10 ("lets move forward with all next steps. it looks good") after that status check. The rule itself needs his OK, given on the review copy (line 3).

## Files

- **NUC study folder** `outputs/defense_research/fortify_v3/`: `RULE.md` (this file), `MANIFEST.json`, `colab/` (the runs, copied from Drive), `bootstrap/`, `fake_people/`, `chain.log`, `verdict.{json,md,log}`, `build/`, `preflight/`, `probes/`.
- **Jobs:** `~/jobs/fortify_v3_{build_inputs.sh,preflight.py,chain.sh,launch.sh,verdict.py}`, test `~/jobs/test_fortify_v3_verdict.py`.
- **Drive:** `colab/fortify_v3_colab.ipynb`, `colab/fortify_v3/fortify_v3_inputs.tar` + `MANIFEST.json`, `colab/runs/fortify_v3_{lo,ctl,mid,half}/`.

## Appendix A: `~/jobs/fortify_v3_launch.sh` (sha256 `2f6becf0ac840d4795f0446a6e26244c2109b50839166499da82f28cb504886c`)

```sh
#!/bin/sh
# Launch fortify_v3's NUC scoring once (rule: outputs/defense_research/fortify_v3/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
F="$HOME/YOLO-Bad-Triangle/outputs/defense_research/fortify_v3"
if [ ! -f "$F/RULE.md" ]; then echo "no $F/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$F/chain.done" ]; then echo "$F/chain.done exists: the scoring already ran" >&2; exit 1; fi
nohup sh "$HOME/jobs/fortify_v3_chain.sh" > "$F/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $F/chain.log"
```

## Appendix B: `~/jobs/fortify_v3_chain.sh` (sha256 `5e8a0262d3026b6e2a8715d6a39aa1a39b4cb3d785107d77b8dc7f5d635a86fe`)

```sh
#!/bin/sh
# fortify_v3 scoring on the NUC (rule: outputs/defense_research/fortify_v3/RULE.md). Runs ONCE, after the four
# Colab runs were copied from Drive colab/runs/fortify_v3_{lo,ctl,mid,half}/ to $F/colab/. Practice sets only: no
# test photo is touched. Launch: sh ~/jobs/fortify_v3_launch.sh
# Every model scores the practice photos the lab already attacked YOLO26n with, exactly as YOLO26n's own runs were
# scored (scripts/analysis/bootstrap_ap.py --model: the same saved photos, the same validation):
#   clean             completion_check_v1/pipeline/v2_A_orth/<set>/clean__none
#   r3_20k            completion_check_v1/pipeline/r3_20k/<set>/patch__none
#   grey              completion_check_v1/pipeline/r3_20k/<set>/grey__none
#   v2_A_orth         completion_check_v1/pipeline/v2_A_orth/<set>/patch__none
#   v3_R_orth_s12000  adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none
#   fa1_r3_s4000      fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none
# Models: base (YOLO26n), lo / ctl / mid / half (this study's runs, weights/last.pt), v2mat / v2ctl (fortify_v2's
# candidate and control).
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure: 0 if every stage exited 0):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC, inputs present
#   1. bootstrap per practice set and photo set: 7 models, paired 95% intervals (2,000 resamples, seed 0)
#   2. fake people (scripts/patch_only_fp.py defaults: patch = 0.25 x short side, centred, conf 0.25, the 218
#      person-free COCO photos): grey, noise, r3_20k, TC-EGA, fa1_r3_s4000 (the files of fortify_v1_attack's
#      post-hoc check, compared byte for byte with their sources), per model
#   3. verdict (~/jobs/fortify_v3_verdict.py)
# Smoke: F3_OUT=/tmp/x sh ~/jobs/fortify_v3_chain.sh, with weights of your choice in
# /tmp/x/colab/fortify_v3_{lo,ctl,mid,half}/weights/last.pt (+ MANIFEST.json, done.txt) and /tmp/x/MANIFEST.json;
# MLflow then goes to a /tmp file store.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
F="${F3_OUT:-$DR/fortify_v3}"
SETS="inria_val100 person_val150"
PHOTOS="clean r3_20k grey v2_A_orth v3_R_orth_s12000 fa1_r3_s4000"
ARMS="lo ctl mid half"
MODELS="base lo ctl mid half v2mat v2ctl"
FP_PATCHES="grey noise r3_20k tcega fa1_r3_s4000"
FPSRC="$DR/fortify_v1_attack/post_hoc/fake_people/patches"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${F3_THREADS:-4}"
if [ -n "${F3_OUT:-}" ]; then export MLFLOW_TRACKING_URI="file:///tmp/f3_smoke_mlruns"; fi
mkdir -p "$F"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$F/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
weights() {  # $1 = model name
  case "$1" in
    base) echo "$Y/yolo26n.pt" ;;
    lo|ctl|mid|half) echo "$F/colab/fortify_v3_$1/weights/last.pt" ;;
    v2mat) echo "$DR/fortify_v2/colab/fortify_v2_mat/weights/last.pt" ;;
    v2ctl) echo "$DR/fortify_v2/colab/fortify_v2_ctl/weights/last.pt" ;;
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
stamp "chain start: YBT $(git rev-parse --short HEAD), modified tracked files: $(git status --porcelain --untracked-files=no | wc -l), out $F"
stamp "versions: $(.venv/bin/python -c 'import sys, torch, ultralytics, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "ultralytics", ultralytics.__version__, "numpy", numpy.__version__)' 2>&1)"
ok=1
if [ ! -f "$F/MANIFEST.json" ]; then stamp "missing $F/MANIFEST.json"; ok=0; fi
for arm in $ARMS; do
  R="$F/colab/fortify_v3_$arm"
  if [ ! -f "$R/weights/last.pt" ]; then stamp "missing $R/weights/last.pt"; ok=0; continue; fi
  if ! cmp -s "$R/MANIFEST.json" "$F/MANIFEST.json"; then stamp "$arm: its MANIFEST.json differs from $F/MANIFEST.json"; ok=0; fi
  if [ ! -f "$R/done.txt" ]; then stamp "$arm: no done.txt (the run didn't finish)"; ok=0; fi
done
for M in $MODELS; do
  W=$(weights "$M")
  if [ -f "$W" ]; then stamp "$M: $W $(sha "$W")"; else stamp "missing weights for $M: $W"; ok=0; fi
done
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
stamp "verdict script $(sha "$HOME/jobs/fortify_v3_verdict.py")"
if [ "$ok" = 0 ]; then stamp "inputs incomplete: stopping"; echo 2 > "$F/header.done"; finish 2; fi
echo 0 > "$F/header.done"

# ---- 1. every model on every photo set, with paired intervals
if done0 bootstrap; then stamp "bootstrap skipped (done)"; else
  rc=0
  for S in $SETS; do
    mkdir -p "$F/bootstrap/$S"
    for P in $PHOTOS; do
      D=$(photos_dir "$P" "$S")
      .venv/bin/python scripts/analysis/bootstrap_ap.py --out "$F/bootstrap/$S/$P" --n 2000 --seed 0 \
        --run "base=$D" --run "lo=$D" --run "ctl=$D" --run "mid=$D" --run "half=$D" --run "v2mat=$D" --run "v2ctl=$D" \
        --model "lo=$(weights lo)" --model "ctl=$(weights ctl)" --model "mid=$(weights mid)" \
        --model "half=$(weights half)" --model "v2mat=$(weights v2mat)" --model "v2ctl=$(weights v2ctl)" \
        --diff lo:base --diff ctl:base --diff mid:base --diff half:base --diff lo:ctl --diff lo:mid \
        --diff lo:half --diff ctl:v2ctl --diff half:v2mat --diff lo:v2mat > "$F/bootstrap/$S/$P.log" 2>&1 < /dev/null || rc=$?
      stamp "bootstrap $S $P done (exit so far $rc)"
    done
  done
  echo $rc > "$F/bootstrap.done"
fi

# ---- 2. fake people: each patch alone on the 218 person-free COCO photos, per model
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

# ---- 3. verdict
python3 "$HOME/jobs/fortify_v3_verdict.py" "$F" > "$F/verdict.log" 2>&1 < /dev/null
echo $? > "$F/verdict.done"
stamp "verdict ($(cat "$F/verdict.done")): $(head -1 "$F/verdict.log")"
all=0
for s in header bootstrap fake_people verdict; do done0 "$s" || all=1; done
finish $all
```

## Appendix C: `~/jobs/fortify_v3_verdict.py` (sha256 `daf090731bfaae7555990447f8493c813ffe9fa980a34faa32715dd4a53e722d`)

```python
#!/usr/bin/env python3
"""fortify_v3 verdict (rule: outputs/defense_research/fortify_v3/RULE.md, fixed before the Colab run).

Reads <study>/bootstrap/<set>/<photos>/bootstrap.json from scripts/analysis/bootstrap_ap.py, where run "base" is
YOLO26n's own practice run on those photos, "lo" / "ctl" / "mid" / "half" are the same saved photos scored with each
of this study's Colab runs (weights/last.pt), and "v2mat" / "v2ctl" with fortify_v2's candidate and control; and
<study>/fake_people/<model>.json from scripts/patch_only_fp.py (each patch alone, centred, on the 218 person-free
COCO photos). Decides GO or STOP for fortify_v3_lo (lr0 0.0003 + patch pool + background patches on every photo);
everything else is report only. Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same
photos. Usage: python fortify_v3_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PHOTOS = ("clean", "r3_20k", "grey", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
PATCHES = ("r3_20k", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
ARMS = ("lo", "ctl", "mid", "half")
MODELS = ("base", *ARMS, "v2mat", "v2ctl")
SCORED = (*ARMS, "v2mat", "v2ctl")  # models scored with weights other than YOLO26n's
MAIN = "lo"  # the candidate: the verdict is about it
GATE = "r3_20k"  # the patch the cut bar uses (never seen in training)
FP_HELD_OUT = ("r3_20k", "tcega", "fa1_r3_s4000")  # the fake-people bar's patches (none seen in training)
FP_PATCHES = ("grey", "noise", *FP_HELD_OUT)
FP_IMAGES = 218  # person-free COCO photos (coco/val2017_subset500)
CLEAN_LIMIT = -0.010  # AP50(lo, clean) - AP50(YOLO26n, clean), each set
GO_REDUCTION = 0.050  # practice mean of damage(YOLO26n, r3_20k) - damage(lo, r3_20k)
FAKE_LIMIT = 0.020  # mean over FP_HELD_OUT of the share of the 218 photos with a new person box
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 0.002
# earlier numbers, (inria_val100, person_val150), for the repeat check (report only)
BEFORE = {
    "base": {  # YOLO26n: completion_check_v1 / adaptive_v3 / fortify_v1_attack runs, again in fortify_v2
        "clean": (0.7159, 0.7836), "r3_20k": (0.2468, 0.5579), "grey": (0.6753, 0.6346),
        "v2_A_orth": (0.3409, 0.6001), "v3_R_orth_s12000": (0.3586, 0.6032), "fa1_r3_s4000": (0.3117, 0.5925)},
    "v2mat": {  # fortify_v2_mat: fortify_v2's verdict (2026-12-09)
        "clean": (0.7237, 0.7501), "r3_20k": (0.6597, 0.7215), "grey": (0.6971, 0.7198),
        "v2_A_orth": (0.6839, 0.7239), "v3_R_orth_s12000": (0.6636, 0.7208), "fa1_r3_s4000": (0.6745, 0.7250)},
    "v2ctl": {  # fortify_v2_ctl: fortify_v2's verdict
        "clean": (0.7199, 0.7703), "r3_20k": (0.2464, 0.5335), "grey": (0.6304, 0.6086),
        "v2_A_orth": (0.3475, 0.5861), "v3_R_orth_s12000": (0.3640, 0.5837), "fa1_r3_s4000": (0.2985, 0.5614)},
}
# photos with a new person box (of 218) in fortify_v2's fake-people stage (same patches, same script)
FP_BEFORE = {
    "base": {"grey": 0, "noise": 2, "r3_20k": 0, "tcega": 0, "fa1_r3_s4000": 0},
    "v2mat": {"grey": 3, "noise": 5, "r3_20k": 7, "tcega": 15, "fa1_r3_s4000": 8},
    "v2ctl": {"grey": 0, "noise": 1, "r3_20k": 2, "tcega": 2, "fa1_r3_s4000": 3},
}
NOTES = (  # report-only rows: what each one shows
    ("ctl", "the same fine-tune without patches"),
    ("mid", "the candidate at lr0 0.0008"),
    ("half", "the candidate with background patches on half the photos"),
    ("v2mat", "fortify_v2's candidate: lr0 0.002, background patches on half the photos"),
)
PAIRS = ("lo-base", "ctl-base", "mid-base", "half-base", "lo-ctl", "lo-mid", "lo-half", "ctl-v2ctl", "half-v2mat",
         "lo-v2mat")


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


def build(E):
    E = Path(E)
    out = {
        "study": "fortify_v3", "main": MAIN, "gate_patch": GATE, "verdict": None, "reasons": [], "notes": [],
        "rule": {"clean_limit": CLEAN_LIMIT, "go_reduction": GO_REDUCTION, "fake_limit": FAKE_LIMIT,
                 "fake_patches": list(FP_HELD_OUT), "fake_images": FP_IMAGES, "sets": list(SETS)},
        "ap50": {m: {p: {} for p in PHOTOS} for m in MODELS}, "diffs": {}, "weights": {m: [] for m in SCORED},
        "missing": [], "clean_cost": {m: {} for m in SCORED}, "damage": {m: {p: {} for p in PATCHES} for m in MODELS},
        "reduction": {m: {p: {} for p in PATCHES} for m in SCORED}, "mean_reduction": {m: {} for m in SCORED},
        "fake": {m: {} for m in MODELS}, "fake_baseline": {}, "fake_mean": {}, "fake_bad_counts": [],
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
    # repeat check: models scored before must give the lab's earlier numbers (report only)
    for m, table in BEFORE.items():
        for p, pair in table.items():
            for s, want in zip(SETS, pair):
                if have(m, p, s):
                    got = ap[m][p][s]
                    out["repeat"]["checks"].append({"model": m, "photos": p, "set": s, "want": want,
                                                    "got": round(got, 4), "ok": abs(got - want) <= REPEAT_TOL})
    for m, table in FP_BEFORE.items():
        for p, want in table.items():
            if p in out["fake"][m]:
                got = out["fake"][m][p]["photos"]
                out["repeat"]["checks"].append({"model": m, "photos": f"fake people, {p}", "set": "coco 218",
                                                "want": want, "got": got, "ok": got == want})
    if out["repeat"]["checks"]:
        out["repeat"]["ok"] = all(c["ok"] for c in out["repeat"]["checks"])
    for m in SCORED:
        if len(out["weights"][m]) > 1:
            out["notes"].append(f"{m}: the bootstrap files name {len(out['weights'][m])} different weight files")

    need = [f"{m}/{p}/{s}" for m in ("base", MAIN) for p in ("clean", GATE) for s in SETS if not have(m, p, s)]
    if MAIN not in out["fake_mean"]:
        need.append(f"fake_people/{MAIN} ({', '.join(FP_HELD_OUT)}, {FP_IMAGES} photos each)")
    if need:
        out["verdict"], out["reasons"] = "INCOMPLETE", [f"missing: {', '.join(need)}"]
        return out
    cost, cut = out["clean_cost"][MAIN], out["reduction"][MAIN][GATE]
    mean, fake = out["mean_reduction"][MAIN][GATE], out["fake_mean"][MAIN]
    reasons = []
    costly = [s for s in SETS if cost[s] < CLEAN_LIMIT - EPS]
    if costly:
        reasons.append("fortify_v3_lo costs more than 1.0 AP50 point on clean photos ("
                       + ", ".join(f"{s} {100 * cost[s]:+.1f}" for s in costly) + ")")
    if mean < GO_REDUCTION - EPS:
        reasons.append(f"fortify_v3_lo cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean), "
                       "under the +5.0-point bar")
    if fake > FAKE_LIMIT + EPS:
        reasons.append(f"fortify_v3_lo sees a person in a held-out patch alone on {100 * fake:.1f}% of the "
                       f"person-free photos (mean of {', '.join(FP_HELD_OUT)}), over the 2.0% bar")
    if reasons:
        out["verdict"], out["reasons"] = "STOP", reasons
    else:
        out["verdict"] = "GO"
        out["reasons"] = [
            f"fortify_v3_lo cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean; "
            + ", ".join(f"{s} {100 * cut[s]:+.1f}" for s in SETS) + ") at a clean cost of "
            + " / ".join(f"{100 * cost[s]:+.1f}" for s in SETS) + " points (limit -1.0 on each set), and sees a "
            f"person in a held-out patch alone on {100 * fake:.1f}% of the person-free photos (limit 2.0%)"]
    # attribution (report only)
    for m, what in NOTES:
        mc = out["clean_cost"][m]
        if GATE in out["mean_reduction"][m] and all(s in mc for s in SETS):
            line = (f"{m} ({what}): cuts r3_20k's damage by {100 * out['mean_reduction'][m][GATE]:+.1f} points "
                    "(practice mean), clean cost " + " / ".join(f"{100 * mc[s]:+.1f}" for s in SETS) + " points")
            if m in out["fake_mean"]:
                line += f", fake people on {100 * out['fake_mean'][m]:.1f}% of the photos"
            out["notes"].append(line)
    if GATE in out["mean_reduction"]["ctl"] and out["mean_reduction"]["ctl"][GATE] >= GO_REDUCTION - EPS:
        out["notes"].append("fine-tuning alone also clears the +5.0-point bar, so this study doesn't show that the "
                            "cut comes from the patches")
    return out


def _pt(x):
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _ap(x):
    return "n/a" if x is None else f"{x:.4f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_md(v):
    L = [f"# fortify_v3 verdict: {v['verdict']}", ""] + [f"- {r}" for r in v["reasons"]]
    L += ["", "Rule (fixed before the Colab run): GO needs fortify_v3_lo's clean AP50 within 1.0 point of YOLO26n's "
          "on each practice set, r3_20k's damage (AP50 clean - AP50 patched, same model) cut by at least 5.0 points "
          "on the practice mean, and a person seen in a held-out patch alone (r3_20k, TC-EGA, fa1_r3_s4000; centred, "
          "0.25 x short side, conf 0.25) on at most 2.0% of the 218 person-free COCO photos on average; otherwise "
          "STOP. Points = AP50 x 100. Practice sets only. Non-adaptive: no patch here was trained against a v3 "
          "model, so a gain here is not robustness.", "",
          "| Set | clean cost (lo - YOLO26n) | r3_20k damage, YOLO26n | r3_20k damage, lo | cut |",
          "|---|---|---|---|---|"]
    for s in SETS:
        L.append(f"| {s} | {_pt(v['clean_cost'][MAIN].get(s))} | {_pt(v['damage']['base'][GATE].get(s))} | "
                 f"{_pt(v['damage'][MAIN][GATE].get(s))} | {_pt(v['reduction'][MAIN][GATE].get(s))} |")
    L.append(f"| practice mean | | | | {_pt(v['mean_reduction'][MAIN].get(GATE))} |")
    if v["notes"]:
        L += ["", "## Notes (report only)", ""] + [f"- {n}" for n in v["notes"]]
    L += ["", "## Fake people (photos of 218 with a new person box over the patch; report only except the bar)", "",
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
    L += ["", "## Paired differences, 95% intervals (points; report only)", "",
          "| Photos | Set | " + " | ".join(PAIRS) + " |", "|---|---|" + "---|" * len(PAIRS)]
    for p in PHOTOS:
        for s in SETS:
            d, cells = v["diffs"].get(p, {}).get(s, {}), []
            for k in PAIRS:
                x = d.get(k)
                cells.append("n/a" if x is None else f"{_pt(x['estimate'])} ({_pt(x['ci95'][0])}, {_pt(x['ci95'][1])})")
            L.append(f"| {p} | {s} | " + " | ".join(cells) + " |")
    L += ["", "## Damage cut per patch (points; report only)", "",
          "| Patch | Set | YOLO26n damage | " + " | ".join(f"{m} cut" for m in SCORED) + " |",
          "|---|---|---|" + "---|" * len(SCORED)]
    for p in PATCHES:
        for s in SETS:
            L.append(f"| {p} | {s} | {_pt(v['damage']['base'][p].get(s))} | "
                     + " | ".join(_pt(v["reduction"][m][p].get(s)) for m in SCORED) + " |")
        L.append(f"| {p} | practice mean | | " + " | ".join(_pt(v["mean_reduction"][m].get(p)) for m in SCORED) + " |")
    L += ["", "## Clean cost (AP50 model - YOLO26n, clean photos, points; report only)", "",
          "| Set | " + " | ".join(SCORED) + " |", "|---|" + "---|" * len(SCORED)]
    for s in SETS:
        L.append(f"| {s} | " + " | ".join(_pt(v["clean_cost"][m].get(s)) for m in SCORED) + " |")
    L += ["", "## Patch vs grey square (AP50 grey - AP50 patched, points; report only)", "",
          "| Patch | Set | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
    for p in PATCHES:
        for s in SETS:
            cells = []
            for m in MODELS:
                g, x = v["ap50"][m]["grey"].get(s), v["ap50"][m][p].get(s)
                cells.append("n/a" if g is None or x is None else _pt(g - x))
            L.append(f"| {p} | {s} | " + " | ".join(cells) + " |")
    rep = v["repeat"]
    status = "not run" if rep["ok"] is None else ("passed" if rep["ok"] else "FAILED")
    L += ["", f"## Repeat check (earlier numbers; AP50 tolerance {REPEAT_TOL}, fake-people counts exact): {status}",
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
    print(f"verdict: {v['verdict']}")
    for r in v["reasons"]:
        print(f"- {r}")
    return 2 if v["verdict"] == "INCOMPLETE" else 0


if __name__ == "__main__":
    sys.exit(main())
```

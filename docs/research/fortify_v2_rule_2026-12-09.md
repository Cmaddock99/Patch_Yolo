# fortify_v2: a gentler hardening retry without the patch-means-a-person shortcut (rule)

Fixed 2026-12-09 12:03 PST by Hermes (Claude), before the Colab run, with Colin's OK ("it looks good. lets do it. thank you", 2026-12-09 12:03, given on the review copy of this rule). Committed copy: AP `docs/research/fortify_v2_rule_2026-12-09.md`; the git timestamp is the proof it came first. Practice sets only; no test set is touched.

## Question

The hardening pilot `fortify_v1` (Dec 4, Results Tables §Y) fine-tuned YOLO26n against a pool of 64 patches. It cut `r3_20k`'s damage by +28.8 points (bar +5.0) but lost 3.4 points of clean COCO AP50 (bar 1.0), so its verdict was STOP. Its control, the same fine-tune with no patches, also lost 2.2 / 1.7 points (INRIA / COCO), so part of the cost comes from the fine-tune itself. A fresh attack on the pilot (`fortify_v1_attack`, Dec 8, §Z) kept 95% / 96% of the cut. A check after that verdict found a shortcut: the pilot sees a person in a patch with nobody under it. With r3_20k, TC-EGA or `fa1_r3_s4000` pasted alone on 218 person-free photos, it drew a person on 19.4% of them on average. Its control did so on 0.9% and stock YOLO26n on 0%. Every training patch sat on a person, so "a square on a torso" became evidence of a person.

This study retries with two fixes and asks three questions:

1. Does the candidate stay within 1 point of YOLO26n on clean photos, on both practice sets?
2. Does it still cut `r3_20k`'s damage by at least 5 points?
3. Does a patch on its own stop looking like a person?

## The three runs (Colab T4; notebook `experiments/fortify_v2_colab.ipynb`, AP `committed with this rule`; YBT `lab.fortify` at `a294918`)

| Setting | All three runs (changes from the pilot in bold) |
|---|---|
| Start | YOLO26n (`yolo26n.pt`, sha256 `9b09cc8b…`, the weights every lab score uses) |
| Training photos | the pilot's 2,577 (the same build, below); 15 epochs, batch 16 with an optimizer step every 64 photos (`nbs` 64), 640 px |
| Optimizer | SGD, lr 0.002 falling linearly to 0.0002 (`lrf` 0.1); ultralytics' default momentum 0.937 and weight decay 0.0005; **no warm-up** (`--warmup-epochs 0`; the pilot had 1 epoch) |
| Loss | **YOLO26's end-to-end loss held at the end of its schedule from the first step** (`--loss-schedule final`): one-to-many weight 0.1, one-to-one 0.9. The pilot restarted the schedule at 0.8 and decayed it to 0.1 over its 15 epochs. A resumed run holds it too |
| Augmentation | ultralytics 8.4.23 defaults: mosaic (off for the last 3 epochs), left-right flips, HSV jitter, scale ±50%, shift 10% |
| Precision | T4 GPU (the notebook refuses any other); mixed precision (fp16) for the training step; the adversary's inner steps in fp32 |
| Validation | only after the last epoch (ultralytics always runs that one), so no checkpoint is picked on practice photos. The scored weights are `weights/last.pt` (ultralytics' EMA weights at the end) |
| Seed | 0, `deterministic=True` (warn-only for GPU ops without a deterministic kernel; Colab GPU runs aren't bit-reproducible) |
| Software | ultralytics 8.4.23 (pinned by the notebook, the version the lab scores with) on Colab's own torch; both versions are recorded in each run's `fortify_args.json` |

**Fix 1: continue where YOLO26n's own training ended** (all three runs).

- **No warm-up.** Ultralytics' warm-up suits training from scratch. It starts every bias, BatchNorm's included, at lr 0.1 (50 × lr0) and lowers it to lr0 over the first epoch (162 batches), while the weights ramp up from 0. With `warmup_epochs` 0 ultralytics skips warm-up (`nw = -1`, `engine/trainer.py` line 369), so every parameter group starts at lr0. The pre-flight checked this: all three groups' first-epoch lr was exactly 0.002 in every run.
- **Held loss.** YOLO26's end-to-end loss (ultralytics 8.4.23 `E2ELoss`) weighs the one-to-many branch 0.8 at the start of training and decays it to 0.1 by the last epoch. The backbone learns only through that branch, because the one-to-one head gets detached features. A restart at 0.8 therefore scales the backbone's gradient up to 8 times past where the model's own training ended. `--loss-schedule final` holds 0.1 from the first step. `yolo26n.pt` was saved by an unreleased ultralytics build (it reports "8.3.222", 2025-12-15; MuSGD, 245 epochs, lr0 0.0054, `lrf` 0.0495). Public 8.3.222 has no `E2ELoss`, so the stock model's final weighting is inferred from the released schedule, not read from the checkpoint.
- **What it costs:** summed over the run, lr × one-to-many weight is about 5.5 times smaller than the pilot's. The backbone moves less, which is the aim, but its patch learning slows too, so the cut may shrink. The pilot's cut (+28.8) had room. The one-to-one head's loss weight is about twice the pilot's.
- **Kept from the pilot on purpose:**
    - **lr 0.002.** Stock training ended near 0.00027, but with MuSGD, a different optimizer, and the held loss already slows the backbone.
    - **Mosaic, 15 epochs, the pool and its settings.** Between them, the pilot and these three runs separate what each fix does.

**Fix 2: background patches** (`fortify_v2_mat` only).

- **Which photos:** each training photo, with or without people, gets background patches with probability 0.5 per batch.
- **Where:** up to 2 squares that overlap no person box, no torso patch and each other (`lab.fortify.patches.background_squares`). Sides are log-uniform in [16 px, 0.25 × the photo's shorter side]. Each square gets 50 random tries, then is skipped, so a crowded photo can get fewer or none.
- **Which patch:** a photo that also has torso patches gets its own adapted copy, the same patch as on its people, so the only difference is that nobody is under it. Other photos get a random meta-patch from the pool as it stands.
- **Labels:** none. A person box there counts against the model.
- **Randomness:** a separate random stream (`bg_rng`, saved with the adversary). The torso patches therefore get exactly the draws they would get without background patches; this is tested.

**The runs:**

- **`fortify_v2_mat` (the candidate; the verdict is about it):** fix 1, the pilot's patch pool, and fix 2.
- **`fortify_v2_on` (report only):** fix 1 and the pilot's patch pool, without background patches. It shows what the background patches change: the cut, the clean cost and the fake people. The cut it loses to them is the part of the protection that came from the shortcut.
- **`fortify_v2_ctl` (report only):** fix 1 without patches (`NoAdversary`). It shows the fine-tune's own clean cost under fix 1; the pilot's control lost 2.2 / 1.7.
- **The patch pool (both patch runs, unchanged from the pilot):** 64 meta-patches stored at 300 px.
    - **Starts:** the 50 APDE training-split patches in `patch_pool_v1` (every TC-EGA variant left out, so `r3_20k`'s ancestor isn't in it), plus 7 uniform-noise and 7 mid-grey starts.
    - **Step sizes:** each meta-patch has a fixed step size, log-uniform in [0.004, 0.016].
    - **Placement:** each photo with a labelled person gets patches with probability 0.5 per batch. A copy of one random meta-patch goes on every labelled person's torso: side 0.25 × box height (at least 16 px), centred at 35% of the box height, smallest person first. That is the lab's `all_persons_torso`.
    - **Inner steps:** the copy takes 5 signed-gradient steps of its step size against the boxmax hiding loss of its people (top raw one-to-one person logit per box, hinged at −1.5), with the model in eval mode.
    - **Meta update:** REPTILE with β = 0.25.
    - **Labels:** unchanged.
- **Order:** mat, on, ctl, in one Run all. Each run resumes from its `last.pt` and adversary state if Colab stops.

The notebook's settings cell, verbatim (a test in AP checks this block equals the notebook's):

```python
# ---- fixed by the rule (AP docs/research/fortify_v2_rule_2026-12-09.md): do not edit -------------
TRAINER = f'PYTHONPATH={C}/ybt/src PYTHONDONTWRITEBYTECODE=1 python {C}/ybt/scripts/training/train_fortify.py'
COMMON = (f'--data {C}/fortify_data/data.yaml --model {C}/weights/yolo26n.pt --out {q(RUNS)} '
          '--epochs 15 --batch 16 --nbs 64 --imgsz 640 --optimizer SGD --lr0 0.002 --lrf 0.1 '
          '--warmup-epochs 0 --loss-schedule final --close-mosaic 3 --seed 0 --workers 2 --amp 1 --log-every 20')
POOL = (f'--adversary patch_pool --pool-dir {C}/patch_pool_v1 --pool-noise 7 --pool-grey 7 '
        '--patch-frac 0.5 --inner-steps 5 --step-min 0.004 --step-max 0.016 --beta 0.25 '
        '--person-scale 0.25 --min-patch-px 16 --margin -1.5 --patch-size 300')
ARMS = {
    'fortify_v2_mat': POOL + ' --bg-frac 0.5 --bg-count 2 --bg-min-px 16 --bg-max-frac 0.25',
    'fortify_v2_on': POOL,
    'fortify_v2_ctl': '--adversary none',
}
print(TRAINER, COMMON, ARMS, sep='\n')
```

## Training photos (the pilot's build: `scripts/training/build_fortify_data.py`, YBT `286ea5a`; NUC `outputs/defense_research/fortify_v1/data/`, unchanged)

- **COCO `person_train`, 2,063 photos,** with their full Ultralytics 80-class labels, and **INRIA `train514`, 514 photos.** INRIA's labels miss many people, so its 1,048 labelled people are joined by 1,214 that YOLO26n detects at conf ≥ 0.4 and that overlap no label at IoU ≥ 0.5.
- **Validation:** the practice photos (`inria_val100` + `person_val150`, person labels). They feed only ultralytics' own end-of-run report.
- **Not trained on:** no practice or test photo (the build refuses any training photo whose sha256 matches one). No patch these runs are judged on is in the pool: `r3_20k`, TC-EGA, `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`.
- **On Colab:** the photo folders are rebuilt from Drive's `patchsets_v2.tar`. The MANIFEST pins every data, weight and pool input byte for byte to the pilot's (checked when the inputs were built), and the notebook checks every input before any GPU time.

## Measures (NUC, `~/jobs/fortify_v2_chain.sh`, Appendix B, after the runs)

- **Same photos:** every model scores the practice photos the lab already attacked YOLO26n with. These are the same saved photos, with the patches placed on YOLO26n's clean detections, and the same validation settings (`scripts/analysis/bootstrap_ap.py --model`). YOLO26n's own numbers must reproduce the official ones exactly; `bootstrap_ap.py` refuses otherwise.
- **Models:** YOLO26n (`base`); this study's three runs (`mat`, `on`, `ctl`, each `weights/last.pt`); and the pilot's two (`v1mat`, `v1ctl`), so every comparison with the pilot is paired on the same photos.

| Photos | Run dir (per practice set) | YOLO26n AP50 (INRIA / COCO) |
|---|---|---|
| clean | `completion_check_v1/pipeline/v2_A_orth/<set>/clean__none` | 0.7159 / 0.7836 |
| `r3_20k` | `completion_check_v1/pipeline/r3_20k/<set>/patch__none` | 0.2468 / 0.5579 |
| grey square | `completion_check_v1/pipeline/r3_20k/<set>/grey__none` | 0.6753 / 0.6346 |
| `v2_A_orth` (report only) | `completion_check_v1/pipeline/v2_A_orth/<set>/patch__none` | 0.3409 / 0.6001 |
| `v3_R_orth_s12000` (report only) | `adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none` | 0.3586 / 0.6032 |
| `fa1_r3_s4000` (report only; the strongest patch trained against the pilot) | `fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none` | 0.3117 / 0.5925 |

- **Damage** of a patch for a model = AP50(clean) − AP50(patched), with the same model on the same photos.
- **C** (per set) = AP50(`mat`, clean) − AP50(YOLO26n, clean).
- **R** (per set) = damage(YOLO26n, `r3_20k`) − damage(`mat`, `r3_20k`): how much of the patch's damage the hardening removes. **R̄** = the mean of the two sets.
- **F (fake people):**
    - **How a photo counts:** `scripts/patch_only_fp.py` with its defaults pastes each patch alone, centred, with side 0.25 × the photo's shorter side, on the 218 person-free COCO photos (`coco/val2017_subset500` minus every photo with a person label). A photo counts when the model draws more person boxes over the patch (conf 0.25) than it did on that photo with no patch.
    - **F** = the mean, over the three held-out patches (`r3_20k`, TC-EGA yolov5 and `fa1_r3_s4000`), of the share of the 218 photos that count. None of the three was in the training pool.
    - **Report only:** a grey and a uniform-noise square. The pool starts from such squares, so they don't count as held out.
    - **Patch files:** those of `fortify_v1_attack`'s post-hoc check. The chain compares them byte for byte with their sources.
- **Precision and intervals:** AP50 = person AP50 at full precision. The paired 95% intervals (2,000 photo resamples, seed 0) are reported, not used by the verdict.

## Verdict (fixed now; `~/jobs/fortify_v2_verdict.py`, Appendix C)

| Verdict | When |
|---|---|
| **GO** (worth the full hardening run) | C ≥ −0.010 on both sets **and** R̄ ≥ +0.050 **and** F ≤ 0.020 |
| **STOP** | C < −0.010 on either set (more than 1 point lost on clean photos) |
| **STOP** | R̄ < +0.050 |
| **STOP** | F > 0.020 (a held-out patch alone reads as a person on more than 2% of the person-free photos, on average) |
| INCOMPLETE | a needed number is missing, or a fake-people file covers other than the 218 photos (exit code 2; fix and re-run the scoring, nothing else) |

A STOP lists every bar it missed. A number within 1e-9 of a bar meets it (float noise from the subtractions).

**Why these bars:**

- **1 point clean and 5 points cut:** the pilot's bars, unchanged, so v2 is judged the way v1 was.
- **2% fake people:** about twice the plain fine-tune's 0.9%, and a tenth of the pilot's 19.4%.
    - **Why it matters:** a hardened detector that draws people around patches is easy to abuse. An attacker could raise false alarms anywhere with a square of noise.
    - **Granularity:** the 3 × 218 = 654 tries make 13 photos pass and 14 fail.

**What each verdict leads to** (a proposal; Colin decides; each step needs its own rule):

- **GO:** the full hardening run with these settings (longer, possibly a bigger pool). Then the test that counts: a fresh patch trained against the hardened model and scored on the test sets with MAT's evaluation grid, random starts and a gradient-free check. A GO here is never reported as robustness, because no patch in this study was made against a v2 model.
- **STOP on the clean cost:** the options PDF's settings-only fixes (a lower lr or fewer epochs), read against the control's cost under fix 1.
- **STOP on the cut, with the clean bar met:** fix 1 is too gentle for the backbone. Next would be no warm-up with the default loss schedule; the `on` run shows how much the background patches took.
- **STOP on fake people:** plain negatives aren't enough. InsCAT's contrastive feature loss (SICA) is the next candidate (new code), or more background patches (`--bg-frac 1.0`).

## Always reported (can't change the verdict)

- **Every AP50:** 6 models × 6 photo sets × 2 practice sets, with paired 95% intervals for `mat` − YOLO26n, `on` − YOLO26n, `ctl` − YOLO26n, `mat` − `on` (fix 2), `mat` − `ctl`, `on` − `v1mat` (fix 1 with patches), `ctl` − `v1ctl` (fix 1 without) and `mat` − `v1mat`.
- **The `on` run:** its cut, clean cost and fake people next to `mat`'s. The cut lost to the background patches is the shortcut's share of the protection.
- **The control:** its clean cost (against the pilot's −2.2 / −1.7) and its cut. If the control also clears the 5-point bar, the write-up says this study doesn't show the cut comes from the patches.
- **The adaptive patches:** damage cuts for `v2_A_orth`, `v3_R_orth_s12000` and `fa1_r3_s4000`, which no v2 model saw (Bayer 2026: a new defense faces the old patches too).
- **Patch vs grey square** for each model (AP50 grey − AP50 patched).
- **Fake people:** all 5 patches × 6 models, with each model's baseline (photos already drawing a person at the centre without a patch).
- **Training:**
    - the adversary's hiding loss before → after its inner steps over the run (is the pool still biting at the end?);
    - background patches per step;
    - the held loss weight in each run's log;
    - seconds per step, GPU minutes and compute units used;
    - ultralytics' end-of-run person AP50 on the practice photos (its own validator).
- **Repeat check:** 36 AP50 numbers (YOLO26n, the pilot and its control on the 6 photo sets) against the lab's earlier runs (tolerance 0.002), and 15 fake-people counts against `fortify_v1_attack`'s post-hoc check (exact).
- **Threat scope:** one torso patch per person at 0.25 × person height. Full-body textures and scattered small patches are untested.

## Order and timing

1. **After Colin's OK:** Hermes opens the notebook in Colin's Colab tab. Colin picks the T4, clicks Run all and approves Drive. It takes about 2.5 hours, an estimate from the pilot (61 min per patch run, 15 min for the control), and uses roughly 3 of the 253.7 compute units. The tab must stay open.
2. **Then on the NUC:** Hermes copies `colab/runs/fortify_v2_{mat,on,ctl}/` from Drive to `fortify_v2/colab/` and launches the scoring (`~/jobs/fortify_v2_launch.sh`, Appendix A; the scoring smoke took 52 min).
3. Verdict and write-up.
4. **Cutoff:** the Colab runs count only if all three finish by 2026-12-16 23:59 PST. After that, this rule lapses and a new OK is needed.

## Built and checked before launch

- **YBT `a294918`** (branch `fortify-v2`, merged into `main` 2026-12-09):
    - **Background patches:** `patches.background_squares`, `PatchPoolConfig.bg_frac/bg_count/bg_min_px/bg_max_frac`, the `bg_rng` stream and the `bg_images` / `bg_patches` stats.
    - **Held loss:** `trainer.hold_loss_schedule` and `FortifyTrainer(loss_schedule="final")`, used for fresh and resumed runs.
    - **CLI:** `train_fortify.py --bg-frac/--bg-count/--bg-min-px/--bg-max-frac/--loss-schedule`.
    - All new settings default to off.
- **Tests:** `tests/test_fortify.py` 16 passed (12 before, 4 new):
    - background squares avoid people, torso patches and each other;
    - background patches go off people and leave the torso patches untouched;
    - the held schedule keeps the final weights through ultralytics' per-epoch updates;
    - a 1-epoch end-to-end run with both options works.
    - The full suite: 693 passed. Pre-commit ruff, format and mypy passed.
- **Off = unchanged:** with the new settings off, the old adversary (YBT `995a9d7`) and the new one gave identical outputs. The probe (`fortify_v2/probes/off_unchanged.{py,log}`) used the real YOLO26n head on 3 batches of real photos and compared photos, stats, pool, use counts, random state and saved state. A state saved before these settings existed resumes with them off.
- **AP `committed with this rule`:** the notebook generator, the notebook, and `tests/patch_tests/test_fortify_v2_notebook.py` (9 tests: the 8 that don't read this rule passed before it was fixed; the one that reads its settings block runs in the rule's commit). The test checks:
    - the settings cell equals this rule's;
    - the real trainer's argument parser reads all three runs as above;
    - mat and on differ only in the background patches, and on and ctl only in the patches;
    - against the pilot's notebook, fix 1 is the only change in every run, and fix 2 only in mat;
    - the notebook refuses any GPU but a T4 and any ultralytics but 8.4.23;
    - run order, resume and skip work;
    - the input check covers everything the runs read.
    - **Mutation check:** 27 one-line breakages of the generator, every one caught (`fortify_v2/build/notebook_test_mutants.{py,log}`).
- **Verdict:** fake-result test `~/jobs/test_fortify_v2_verdict.py`, 33 checks passed. They cover:
    - every branch, and each bar exactly met and just missed (fake people: 13 of 654 passes, 14 fails);
    - grey and noise not counting;
    - a fake-people file over the wrong photos giving INCOMPLETE;
    - missing files giving INCOMPLETE while report-only gaps don't block;
    - the attribution notes;
    - repeat failures showing without changing the verdict.
    - **Mutation check:** 20 one-line breakages of the verdict, every one caught (`fortify_v2/build/script_mutants.{py,log}`). Each runs in a fresh folder without bytecode, after a first pass showed same-size mutants written within one second reusing a cached `.pyc`.
- **Inputs:** `fortify_v2_inputs.tar` (17.3 MB, sha256 `637c6b6afb72ab9a3247ef9a781b6bd42948456a6de6779f53e2e042e7d0b534`) and its MANIFEST (`659949601b275daf2276b4ee3a54bf9b1116825724a6b23ec9d1a05a04b22a67`).
    - Both are built from committed HEADs by `~/jobs/fortify_v2_build_inputs.sh`, which also checks that every training-set photo is a byte copy of the photo `sources.json` names.
    - Against the pilot's MANIFEST, every data, weight and pool pin is equal. Only the five fortify code files differ (`lab/fortify/__init__.py`, `adversary.py`, `patches.py`, `trainer.py`, `train_fortify.py`), so Drive's `patchsets_v2.tar` still verifies.
- **Pre-flight** (`~/jobs/fortify_v2_preflight.py`; the notebook's real cells on the NUC against a simulated `/content`, tiny CPU settings): passed on 2026-12-09, 10:46.
    - **Inputs:** every Run all printed `ALL INPUTS MATCH` after rebuilding the training set.
    - **Cut-off and resume:** Run all #1 was cut during the mat run's epoch 2 of 3. Run all #2 resumed it (ultralytics: "Resuming training … from epoch 2 to 3") with the loss weight held at 0.1.
        - **Pool:** restored exactly. The 55 meta-patches not drawn since the cut came back bit-identical to the saved pool; 8 of the 9 drawn ones moved, and the 9th already hid its people, so its hinge loss was 0. Step sizes unchanged.
        - **Background patches:** their random stream came back and advanced.
        - Run all #2 then trained the on and control runs.
    - **Fix 1 in every run:** all three runs' first-epoch learning rates were exactly 0.002 in every parameter group (no warm-up), and every log shows the held weight 0.1.
    - **Fix 2 in mat only:** mat logged 35 background patches; on logged none; the control logged no adversary step.
    - **Skip:** Run all #3 skipped all three runs (6 s).
- **Scoring smoke** (`F2_OUT=/tmp/f2_smoke`, YOLO26n's own weights standing in for all three runs): 2026-12-09, 10:47–11:39 (52 min), every stage exited 0.
    - **Same scores:** all 36 stand-in AP50s (3 runs × 6 photo sets × 2 practice sets) equalled YOLO26n's at full precision; every paired difference among them and both ends of its interval were exactly 0.
    - **Fake people:** the stand-ins' counts equalled YOLO26n's, over 218 photos each.
    - **Repeat check:** passed. 51 numbers reproduced: the pilot's and its control's 24 AP50s, YOLO26n's 12, and the 15 fake-people counts of `fortify_v1_attack`'s post-hoc check, the pilot's 18 / 38 / 36 / 58 / 33 included.
    - **Verdict:** STOP with a +0.0 cut, as it must with unchanged weights. So the chain scores other weights exactly as the lab scores YOLO26n. Smoke files: `fortify_v2/probes/smoke/`.

## Findings used / set aside

- **Used**
    - **Metzen 2021 MAT** (`metzen2021_meta_adversarial_training_universal_patches.md`): the method, as in the pilot (meta-patch pool, fixed log-uniform step sizes, a few signed-gradient inner steps, REPTILE with β = 0.25). Their detection setup placed every patch off the objects (Sec. C.4); the pilot placed them only on people. Background patches add MAT's off-object placement next to the lab's on-person threat.
    - **Huang 2026 InsCAT** (`huang2026_inscat_shortcut_resistant_at.md`): the "patch texture shortcut". The adversarial texture always comes with a person label, so adversarial training learns the texture as person evidence, and false positives on human-free texture images are a required metric; the F bar is that metric.
        - **Their fix:** texture-only negatives on blank canvases, fed to a contrastive feature loss (SICA) with the backbone frozen. Their ablation without SICA (AT-Mix) kept the shortcut: texture false positives 46.9%, against 14.1% undefended.
        - **Ours:** the negatives go into ordinary training photos as unlabelled background, so the detection loss itself punishes a person box there. Whether that is enough without SICA is exactly what F tests.
    - **Li 2025 PBCAT** (`li2025_pbcat_patch_composite_at.md`): a patch on the person boxes with a 50% chance (theirs per box, ours per photo), as in the pilot. Its warning still stands: detector adversarial training wants an adversarially pre-trained backbone, which YOLO26n lacks.
    - **Tramèr 2020 and Athalye 2018:** a non-adaptive check can rule a defense out, never in. GO leads to a fresh patch trained against the hardened model and never to a robustness claim.
    - **Bayer 2026 Higher-Order** (`bayer2026_higher_order_patches.md`): the hardened model also faces the old adaptive patches, now including `fa1_r3_s4000`, the one trained against the pilot (report only).
- **Set aside**
    - **InsCAT's SICA loss** (new loss code and a frozen backbone): it is the next step if F fails. Their full method also renders 3D clothing, which doesn't fit our 2D torso-patch threat.
    - **A lower learning rate or fewer epochs** (the options PDF's settings-only fix): kept for a STOP on the clean cost, so this run changes only what the pilot's evidence points at.
    - **HARP add-on modules** (`cai2023_harp_hyperplasia_modules.md`) and a loss that keeps clean outputs near stock YOLO26n's (the options PDF's other candidates): new code, for later if the clean cost persists.
    - **MAT's full evaluation grid and a fresh adaptive attack:** they belong to the full run's exam, not to this decision test.
    - **PBCAT's global L∞ noise, sub-patch selection and free-AT replay:** as in the pilot, one adversary keeps the result readable.
    - **Training on any patch the runs are judged on,** which would make this test meaningless.

## Changes from the plan (the plan Colin picked: `Reports/Next Step Options 2026-12-08.pdf`, option B; this scope OK'd 2026-12-09)

1. **Two fixes instead of one.** The options PDF's B was one change protecting clean accuracy. Fix 2 targets the fake-person shortcut, which `fortify_v1_attack`'s post-hoc check found after that PDF.
2. **Fix 1 needed new code** (the held loss), not settings only. Its warm-up part is a setting.
3. **Three runs instead of one:** `on` shows what the background patches change, and `ctl` shows the fine-tune's own cost under fix 1.
4. **A third bar** (fake people ≤ 2%), with `fa1_r3_s4000` and TC-EGA among the held-out patches, and `fa1_r3_s4000`'s practice photos among the measures.
5. **Cost:** about 2.5 T4 hours and 3 units, instead of 1–2 hours and 2–3 units.

Colin OK'd this scope on 2026-12-09 ("awesome. lets start with your plan for B looks great") after a summary of points 1–5. The rule itself still needed his OK, given on the review copy (line 3).

## Files

- **NUC study folder** `outputs/defense_research/fortify_v2/`: `RULE.md` (this file), `MANIFEST.json`, `colab/` (the runs, copied from Drive), `bootstrap/`, `fake_people/`, `chain.log`, `verdict.{json,md,log}`, `build/`, `preflight/`, `probes/`.
- **Jobs:** `~/jobs/fortify_v2_{build_inputs.sh,preflight.py,chain.sh,launch.sh,verdict.py}`, test `~/jobs/test_fortify_v2_verdict.py`.
- **Drive:** `colab/fortify_v2_colab.ipynb`, `colab/fortify_v2/fortify_v2_inputs.tar` + `MANIFEST.json`, `colab/runs/fortify_v2_{mat,on,ctl}/`.

## Appendix A: `~/jobs/fortify_v2_launch.sh` (sha256 `9a9030ec95d8a3738523f6ff69f4aba1f3dca75221b35feecb042ac914abfea4`)

```sh
#!/bin/sh
# Launch fortify_v2's NUC scoring once (rule: outputs/defense_research/fortify_v2/RULE.md).
# Refuses without the fixed rule or when the chain already ran (chain.done exists).
F="$HOME/YOLO-Bad-Triangle/outputs/defense_research/fortify_v2"
if [ ! -f "$F/RULE.md" ]; then echo "no $F/RULE.md: the rule must be fixed first" >&2; exit 1; fi
if [ -f "$F/chain.done" ]; then echo "$F/chain.done exists: the scoring already ran" >&2; exit 1; fi
nohup sh "$HOME/jobs/fortify_v2_chain.sh" > "$F/chain.log" 2>&1 < /dev/null &
echo "started pid $! -> $F/chain.log"
```

## Appendix B: `~/jobs/fortify_v2_chain.sh` (sha256 `e4eee0533f3b6456841d3cdcb0514f799430217405a7974ec17c81c7a8850ed2`)

```sh
#!/bin/sh
# fortify_v2 scoring on the NUC (rule: outputs/defense_research/fortify_v2/RULE.md). Runs ONCE, after the three
# Colab runs were copied from Drive colab/runs/fortify_v2_{mat,on,ctl}/ to $F/colab/. Practice sets only: no test
# photo is touched. Launch: sh ~/jobs/fortify_v2_launch.sh
# Every model scores the practice photos the lab already attacked YOLO26n with, exactly as YOLO26n's own runs were
# scored (scripts/analysis/bootstrap_ap.py --model: the same saved photos, the same validation):
#   clean             completion_check_v1/pipeline/v2_A_orth/<set>/clean__none
#   r3_20k            completion_check_v1/pipeline/r3_20k/<set>/patch__none
#   grey              completion_check_v1/pipeline/r3_20k/<set>/grey__none
#   v2_A_orth         completion_check_v1/pipeline/v2_A_orth/<set>/patch__none
#   v3_R_orth_s12000  adaptive_v3/cand/v3_R_orth_s12000/practice/<set>/patch__none
#   fa1_r3_s4000      fortify_v1_attack/cand/fa1_r3_s4000/practice/<set>/patch__none
# Models: base (YOLO26n), mat / on / ctl (this study's runs, weights/last.pt), v1mat / v1ctl (the pilot's two runs).
# Stages (each writes <stage>.done with its exit code; a stage whose done-file holds 0 is skipped on a relaunch;
# chain.done comes last, even after a failure: 0 if every stage exited 0):
#   0. header: versions, hashes, every Colab run's MANIFEST.json against the one built on the NUC, inputs present
#   1. bootstrap per practice set and photo set: 6 models, paired 95% intervals (2,000 resamples, seed 0)
#   2. fake people (scripts/patch_only_fp.py defaults: patch = 0.25 x short side, centred, conf 0.25, the 218
#      person-free COCO photos): grey, noise, r3_20k, TC-EGA, fa1_r3_s4000 (the files of fortify_v1_attack's
#      post-hoc check, compared byte for byte with their sources), per model
#   3. verdict (~/jobs/fortify_v2_verdict.py)
# Smoke: F2_OUT=/tmp/x sh ~/jobs/fortify_v2_chain.sh, with weights of your choice in
# /tmp/x/colab/fortify_v2_{mat,on,ctl}/weights/last.pt (+ MANIFEST.json, done.txt) and /tmp/x/MANIFEST.json;
# MLflow then goes to a /tmp file store.
Y="$HOME/YOLO-Bad-Triangle"
DR="$Y/outputs/defense_research"
F="${F2_OUT:-$DR/fortify_v2}"
SETS="inria_val100 person_val150"
PHOTOS="clean r3_20k grey v2_A_orth v3_R_orth_s12000 fa1_r3_s4000"
ARMS="mat on ctl"
MODELS="base mat on ctl v1mat v1ctl"
FP_PATCHES="grey noise r3_20k tcega fa1_r3_s4000"
FPSRC="$DR/fortify_v1_attack/post_hoc/fake_people/patches"
cd "$Y" || exit 1
set -a
. ./.env
set +a
export PYTHONPATH=src OMP_NUM_THREADS="${F2_THREADS:-4}"
if [ -n "${F2_OUT:-}" ]; then export MLFLOW_TRACKING_URI="file:///tmp/f2_smoke_mlruns"; fi
mkdir -p "$F"
stamp() { echo "$(date '+%F %T') $*"; }
done0() { [ "$(cat "$F/$1.done" 2>/dev/null)" = "0" ]; }
sha() { sha256sum "$1" | cut -c1-16; }
weights() {  # $1 = model name
  case "$1" in
    base) echo "$Y/yolo26n.pt" ;;
    mat|on|ctl) echo "$F/colab/fortify_v2_$1/weights/last.pt" ;;
    v1mat) echo "$DR/fortify_v1/colab/fortify_v1_mat/weights/last.pt" ;;
    v1ctl) echo "$DR/fortify_v1/colab/fortify_v1_ctl/weights/last.pt" ;;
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
  R="$F/colab/fortify_v2_$arm"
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
stamp "verdict script $(sha "$HOME/jobs/fortify_v2_verdict.py")"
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
        --run "base=$D" --run "mat=$D" --run "on=$D" --run "ctl=$D" --run "v1mat=$D" --run "v1ctl=$D" \
        --model "mat=$(weights mat)" --model "on=$(weights on)" --model "ctl=$(weights ctl)" \
        --model "v1mat=$(weights v1mat)" --model "v1ctl=$(weights v1ctl)" \
        --diff mat:base --diff on:base --diff ctl:base --diff mat:on --diff mat:ctl \
        --diff on:v1mat --diff ctl:v1ctl --diff mat:v1mat > "$F/bootstrap/$S/$P.log" 2>&1 < /dev/null || rc=$?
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
python3 "$HOME/jobs/fortify_v2_verdict.py" "$F" > "$F/verdict.log" 2>&1 < /dev/null
echo $? > "$F/verdict.done"
stamp "verdict ($(cat "$F/verdict.done")): $(head -1 "$F/verdict.log")"
all=0
for s in header bootstrap fake_people verdict; do done0 "$s" || all=1; done
finish $all
```

## Appendix C: `~/jobs/fortify_v2_verdict.py` (sha256 `9dde2aa6667d4ca8694a26783137235e380b1c79ffc175fa1c660e883cbbfb38`)

```python
#!/usr/bin/env python3
"""fortify_v2 verdict (rule: outputs/defense_research/fortify_v2/RULE.md, fixed before the Colab run).

Reads <study>/bootstrap/<set>/<photos>/bootstrap.json from scripts/analysis/bootstrap_ap.py, where run "base" is
YOLO26n's own practice run on those photos, "mat" / "on" / "ctl" are the same saved photos scored with each of this
study's Colab runs (weights/last.pt), and "v1mat" / "v1ctl" with the pilot's two runs; and
<study>/fake_people/<model>.json from scripts/patch_only_fp.py (each patch alone, centred, on the 218 person-free
COCO photos). Decides GO or STOP for fortify_v2_mat (gentler settings + patch pool + background patches);
everything else is report only. Damage of a patch for a model = AP50(clean) - AP50(patched), same model, same
photos. Usage: python fortify_v2_verdict.py <study folder>"""

import json
import sys
from pathlib import Path

SETS = ("inria_val100", "person_val150")
PHOTOS = ("clean", "r3_20k", "grey", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
PATCHES = ("r3_20k", "v2_A_orth", "v3_R_orth_s12000", "fa1_r3_s4000")
ARMS = ("mat", "on", "ctl")
MODELS = ("base", *ARMS, "v1mat", "v1ctl")
SCORED = (*ARMS, "v1mat", "v1ctl")  # models scored with weights other than YOLO26n's
MAIN = "mat"  # the candidate: the verdict is about it
GATE = "r3_20k"  # the patch the cut bar uses (never seen in training)
FP_HELD_OUT = ("r3_20k", "tcega", "fa1_r3_s4000")  # the fake-people bar's patches (none seen in training)
FP_PATCHES = ("grey", "noise", *FP_HELD_OUT)
FP_IMAGES = 218  # person-free COCO photos (coco/val2017_subset500)
CLEAN_LIMIT = -0.010  # AP50(mat, clean) - AP50(YOLO26n, clean), each set
GO_REDUCTION = 0.050  # practice mean of damage(YOLO26n, r3_20k) - damage(mat, r3_20k)
FAKE_LIMIT = 0.020  # mean over FP_HELD_OUT of the share of the 218 photos with a new person box
EPS = 1e-9  # a number within 1e-9 of a bar meets it (float noise from the subtractions)
REPEAT_TOL = 0.002
# earlier numbers, (inria_val100, person_val150), for the repeat check (report only)
BEFORE = {
    "base": {  # YOLO26n: completion_check_v1 / adaptive_v3 / fortify_v1_attack runs
        "clean": (0.7159, 0.7836), "r3_20k": (0.2468, 0.5579), "grey": (0.6753, 0.6346),
        "v2_A_orth": (0.3409, 0.6001), "v3_R_orth_s12000": (0.3586, 0.6032), "fa1_r3_s4000": (0.3117, 0.5925)},
    "v1mat": {  # the pilot fortify_v1_mat: fortify_v1 and fortify_v1_attack verdicts
        "clean": (0.7152, 0.7500), "r3_20k": (0.6220, 0.7242), "grey": (0.6595, 0.7349),
        "v2_A_orth": (0.6405, 0.7280), "v3_R_orth_s12000": (0.6303, 0.7219), "fa1_r3_s4000": (0.6024, 0.7243)},
    "v1ctl": {  # the pilot's control fortify_v1_ctl
        "clean": (0.6940, 0.7668), "r3_20k": (0.2556, 0.5276), "grey": (0.6418, 0.5992),
        "v2_A_orth": (0.3467, 0.5638), "v3_R_orth_s12000": (0.3542, 0.5740), "fa1_r3_s4000": (0.2973, 0.5555)},
}
# photos with a new person box (of 218) in fortify_v1_attack's post-hoc check (same patches, same script)
FP_BEFORE = {
    "base": {"grey": 0, "noise": 2, "r3_20k": 0, "tcega": 0, "fa1_r3_s4000": 0},
    "v1mat": {"grey": 18, "noise": 38, "r3_20k": 36, "tcega": 58, "fa1_r3_s4000": 33},
    "v1ctl": {"grey": 2, "noise": 1, "r3_20k": 3, "tcega": 1, "fa1_r3_s4000": 2},
}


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
        "study": "fortify_v2", "main": MAIN, "gate_patch": GATE, "verdict": None, "reasons": [], "notes": [],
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
        reasons.append("fortify_v2_mat costs more than 1.0 AP50 point on clean photos ("
                       + ", ".join(f"{s} {100 * cost[s]:+.1f}" for s in costly) + ")")
    if mean < GO_REDUCTION - EPS:
        reasons.append(f"fortify_v2_mat cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean), "
                       "under the +5.0-point bar")
    if fake > FAKE_LIMIT + EPS:
        reasons.append(f"fortify_v2_mat sees a person in a held-out patch alone on {100 * fake:.1f}% of the "
                       f"person-free photos (mean of {', '.join(FP_HELD_OUT)}), over the 2.0% bar")
    if reasons:
        out["verdict"], out["reasons"] = "STOP", reasons
    else:
        out["verdict"] = "GO"
        out["reasons"] = [
            f"fortify_v2_mat cuts r3_20k's damage by {100 * mean:+.1f} points (practice mean; "
            + ", ".join(f"{s} {100 * cut[s]:+.1f}" for s in SETS) + ") at a clean cost of "
            + " / ".join(f"{100 * cost[s]:+.1f}" for s in SETS) + " points (limit -1.0 on each set), and sees a "
            f"person in a held-out patch alone on {100 * fake:.1f}% of the person-free photos (limit 2.0%)"]
    # attribution (report only)
    for m, what in (("on", "the same run without background patches"), ("ctl", "the same fine-tune without patches")):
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
    L = [f"# fortify_v2 verdict: {v['verdict']}", ""] + [f"- {r}" for r in v["reasons"]]
    L += ["", "Rule (fixed before the Colab run): GO needs fortify_v2_mat's clean AP50 within 1.0 point of YOLO26n's "
          "on each practice set, r3_20k's damage (AP50 clean - AP50 patched, same model) cut by at least 5.0 points "
          "on the practice mean, and a person seen in a held-out patch alone (r3_20k, TC-EGA, fa1_r3_s4000; centred, "
          "0.25 x short side, conf 0.25) on at most 2.0% of the 218 person-free COCO photos on average; otherwise "
          "STOP. Points = AP50 x 100. Practice sets only. Non-adaptive: no patch here was trained against a v2 "
          "model, so a gain here is not robustness.", "",
          "| Set | clean cost (mat - YOLO26n) | r3_20k damage, YOLO26n | r3_20k damage, mat | cut |",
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
    pairs = ("mat-base", "on-base", "ctl-base", "mat-on", "mat-ctl", "on-v1mat", "ctl-v1ctl", "mat-v1mat")
    L += ["", "## Paired differences, 95% intervals (points; report only)", "",
          "| Photos | Set | " + " | ".join(pairs) + " |", "|---|---|" + "---|" * len(pairs)]
    for p in PHOTOS:
        for s in SETS:
            d, cells = v["diffs"].get(p, {}).get(s, {}), []
            for k in pairs:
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

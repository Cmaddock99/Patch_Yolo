# kd_attack_v1 rule addendum (2026-12-17 22:33 PST, committed c21d295 seconds before the scoring chain started at 22:33:40)

Written by Hermes (Claude) with Colin's OK ("ok to score all 6", 2026-12-17 ~22:30), before candidates were picked or any patch was scored on the NUC. RULE.md itself is unchanged; this file adds to it.

## What happened on Colab

- **Session 1** (Colin's Run all, about 10:30): `ka1_r3` and `ka1_tcega` finished and were saved to Drive `colab/runs/`. `ka1_rs` stopped at step 4,500 (14:30) when the browser window running Colab closed. `ka1_rand` never started.
- **Session 2** (a new T4 runtime, about 16:00): the Drive mount cell failed ("Mountpoint must not already contain files"). The notebook went on and wrote to the VM's own disk under `/content/drive/...`. It couldn't see session 1's checkpoints there, so it trained **all four** runs again from scratch: `ka1_r3` 16:00-17:09, `ka1_tcega` to 18:37, `ka1_rs` 18:39-19:14 (stopped at step 6,000), `ka1_rand` 19:16-20:28. All four finished.
- Session 2's 137 files were pulled off the VM before it was released (Jupyter contents API, one tar), kept on the PC and on Drive `colab/runs_second_session_2026-12-17/`. The two copies of `ka1_r3` and of `ka1_tcega` are not byte-identical (GPU training isn't bit-exact), so they count as different attacks.

## What changes

- **Six runs count:** session 1's `ka1_r3` and `ka1_tcega`; session 2's `ka1_rs` and `ka1_rand`; and session 2's copies of `ka1_r3` and `ka1_tcega`, renamed `ka1_r3b` and `ka1_tcegab`. Session 1's unfinished `ka1_rs` (step 4,500, no summary.json) doesn't count, as the rule already says for unfinished runs.
- **Candidates** come from all six runs, picked by the rule's unchanged procedure (each run's best check and last check). The **worst case** and the **pick** are taken over all of them. `ka1_r3b` and `ka1_tcegab` count as gradient runs in the report-only gradient-free check, and `ka1_r3b` as a same-start run.
- **Why all six:** the rule's decision is the worst case over attacks. Counting every patch that was trained can only lower the kept share, so it can't make `w30_b80` look stronger. Choosing one copy after the fact would be a choice made with the trainer's practice-set numbers visible.
- **Everything else is unchanged:** the bars (at most 22.4 points of damage on INRIA and 15.4 on COCO on `w30_b80`), the test-set exam after a GO only, the cutoff, the report-only models.
- **Code:** `~/jobs/kd_attack_v1_candidates.py` (RUNS), `kd_attack_v1_verdict.py` (GRADIENT_RUNS, same-start), `kd_attack_v1_chain.sh` (RUNS); originals kept as `*.pre_addendum`. Fake-result test: 27 of 27 passed with the six-run list.

## Lesson for later notebooks

The mount cell must stop the notebook when `/content/drive/MyDrive` isn't a real Drive mount, and the training cells must refuse to run without it. A failed mount shouldn't quietly train onto a disk that disappears when the runtime ends.

# Patch_Yolo: the record of the patch studies

> **New here? Start with [YOLO-Bad-Triangle](https://github.com/Cmaddock99/YOLO-Bad-Triangle).** It has the main results in one place, and new code lands there. This repo is the record behind them: the capstone, the patch trainer, each study's rule and Colab notebook, and the literature notes.

An adversarial patch is a small image region, optimized via gradient descent,
that causes a detector to stop recognizing objects when the patch is present in
the scene, either overlaid digitally or printed and placed physically.

| To see | Go to |
|---|---|
| Results of the YOLO26n studies (Nov–Dec 2026) | [the follow-up section](#update-novemberdecember-2026-follow-up-to-the-capstone), below |
| The rules, each committed before its study's first training step (in the private working repo, so the dates here are later) | [`docs/research/*_rule_*.md`](docs/research/) |
| The current patch trainer | [`experiments/universal_patch.py`](experiments/universal_patch.py) (new work uses its port in YOLO-Bad-Triangle, `scripts/training/train_universal_patch.py`) |
| Paper notes and the evidence table | [`docs/notes/`](docs/notes/), [`docs/research/defense_evidence_matrix.md`](docs/research/defense_evidence_matrix.md) |
| The capstone (January–May 2026) | [Results](#results) and everything after it |

`create_adv_patch.py` and `experiments/ultralytics_patch.py` are the spring 2026 trainers, kept so the capstone tables can be rebuilt.

## Update: November–December 2026 (follow-up to the capstone)

The capstone work below (January–May 2026) is unchanged and still reproducible with `experiments/ultralytics_patch.py`. Since then this repo has also grown a second line of work, aimed at **YOLO26n**: a universal "hiding" patch, patch defenses, hardening the detector itself, and adaptive re-attacks against each defense. The defense and scoring code lives in [YOLO-Bad-Triangle](https://github.com/Cmaddock99/YOLO-Bad-Triangle); the patch trainer, the Colab notebooks, and the study rules live here.

**Correction to the capstone's YOLO26n result.** The 16.3% YOLO26n suppression in the tables below was a measurement problem, not evidence that YOLO26n resists patches. A fairer test (a same-size grey-square control, scored on held-out photos) showed YOLO26n can be attacked about as easily as YOLOv8n: per-patch damage beyond a grey square correlates 0.93 (INRIA) and 0.97 (COCO) between the two models. Read the YOLO26n rows and the "Why YOLO26n is hard" note below with that in mind.

All numbers are person AP50 on held-out test photos (INRIA, 288 photos; COCO person subset, 282 photos) unless a row says otherwise, digital patches only. **Protection left** is the share of the original patch's damage to stock YOLO26n that is still blocked against the strongest patch tried (100% = the patch does nothing, 0% = no better than undefended).

| Step | Result |
|---|---|
| Universal hiding patch for YOLO26n (`experiments/universal_patch.py`, 20,000 steps on a Colab T4, started from a published patch) | INRIA 0.962 → 0.562 (same-size grey square: 0.924). COCO 0.742 → 0.489 (grey square: 0.574). No fake people in 218 patch-only checks. |
| Transfer of the patch (INRIA) | YOLOv8n 0.777 (grey 0.894), YOLO11n 0.733 (grey 0.931); a 10,000-step version on YOLO26s 0.733 (grey 0.926) and YOLO26m 0.809 (grey 0.908). |
| Classic input defenses (JPEG, bit-depth reduction, median filter, U-Net denoiser) | Win back 0–2 AP50 points. |
| Learned patch finder (fine-tuned SAC-APDE U-Net) that erases and fills in the marked pixels | Against the *fixed* patch: INRIA 0.562 → 0.951 (97% of the damage undone), COCO 0.489 → 0.663 (69%). |
| Adaptive attack made through that defense | The defense's gain fell from +39.0 to +2.2 points (INRIA) and from +17.4 to +1.5 (COCO). A self-adversarially retrained finder held up better against a second attack but, against a longer third one, kept only 26% (INRIA) / 27% (COCO) of its protection: weakened on INRIA, broken on COCO by the rule fixed in advance. **Never quote the 97% without this line next to it.** |
| Hardening YOLO26n itself: adversarial fine-tuning against a pool of 64 patches that kept attacking it, then a weight blend with the stock model (60% stock, 40% hardened, no extra training) | No clean-accuracy cost on the test photos (0.0 INRIA, −0.1 COCO). Four fresh patches were then trained against the blended model itself (one with a gradient-free search); the strongest does 16.5 / 17.1 points of damage (INRIA / COCO), where it does 52.0 / 26.9 to stock YOLO26n. **Protection left: 59% (95% range 53 to 65) on INRIA, 32% (27 to 38) on COCO.** An earlier version of this page led with "kept 80% / 94% of its protection"; that compares the blend with itself, not with an undefended model, and reads better than the defense is. |
| Final exam of that blend, `b40` ([rule](docs/research/b40_final_v1_rule_2026-12-19.md)): 400 locked Open Images photos, scored once | Clean cost none (+0.5 points, −0.2 to +1.2). The original patch's damage falls from 28.2 to 14.5 points; the patch made against `b40` does 15.7. **Protection left: 44% (39 to 49)**, so it blocks less than half. The same recipe with two other seeds gave the same result on the practice photos. |
| Same hardening plus a distillation term (stock YOLO26n as a frozen teacher, so the hardened model's features drift less), blended 20% stock / 80% hardened ([`kd_v1`](docs/research/kd_v1_rule_2026-12-16.md)) | On the practice photos (not the test sets) it beat the first blend: it takes 49.1 / 14.4 points (INRIA / COCO) off the original patch's damage, where the first blend takes 30.5 / 9.8, at a clean cost of 0.6 / 0.9 points. Fresh patches were then trained against it ([`kd_attack_v1`](docs/research/kd_attack_v1_rule_2026-12-17.md)). On the test photos the strongest does 5.8 / 13.9 points: **protection left 85% (80 to 91) on INRIA, 45% (37 to 52) on COCO.** It costs 1.8 points on normal COCO test photos, which misses the 1-point limit. |

This means "held against these attacks", not "robust": one threat model (one universal patch, pasted on each person's torso at 0.25 × the person's height), one detector family, digital patches only, no physical tests. The attacks had few restarts and a weak gradient-free check. With bigger patches (0.35 × height) `b40` blocks only 17% / 33% of the damage on the practice photos (INRIA / COCO). With a patch on every labelled person (the rule for all newer work) and the worst of 12 patches, protection left on the practice photos is 38% / 35% for `b40` and 60% / 46% for the distilled blend, lower than the test-photo rows above. Those test photos also helped choose between models, so they count as development data; only the locked exam is a clean test.

**How the studies were run.** Each main study wrote its pass/fail rule down and committed it to git before the first training step ([`docs/research/*_rule_*.md`](docs/research/)); choices were made on separate practice photos; the test photos were scored at most once per study. The rule documents were drafted with an AI assistant (Hermes, running Claude) and fixed on the author's approval. They cite report PDFs that are not in this repo. Colab notebooks (`experiments/*_colab.ipynb`) are produced by the `experiments/make_*_notebook.py` generators and read their inputs from Google Drive; the INRIA and COCO photo subsets are not included (see the dataset notes in the rule documents). Patches train under this repo (ultralytics 8.4.41) and are scored in YOLO-Bad-Triangle (ultralytics 8.4.23).

---

## Reproducing this work

```bash
./scripts/bootstrap.sh
./.venv/bin/python scripts/verify_setup.py
./.venv/bin/pytest -q tests
```

That bootstraps `.venv`, verifies imports and critical paths, and runs the full
test suite. The full training pipeline runs in Colab; see
[Training Pipeline](#training-pipeline). The local demo defaults to the
best-performing YOLOv8n patch in `outputs/yolov8n_patch_v2/patches/patch.png`;
see [Live Demo](#live-demo).

Shortcut:

```bash
make bootstrap verify test
```

Track-specific test entrypoints:

```bash
make test-patch
make test-research
```

Notes for reviewers:
- Model weights (`yolov8n.pt`, `yolo11n.pt`, `yolo26n.pt`) download automatically on first use via `ultralytics`.
- `outputs/` intentionally contains the checked-in artifacts used to support the reported results and default demos.
- `data/custom_images/` contains the 48 captured source images used by the shared manifests in `data/manifests/`.
- `outputs/nuc_handoff/` is gitignored; the `.sh` wrappers it contains are machine-specific and regenerated by `python scripts/run_nuc_handoff.py`.
- For broader attack/defense runtime integration, see `YOLO-Bad-Triangle`. This repo is the primary artifact for the patch experiments documented here.

## Repository Split

This repo is intentionally divided into two tracks:

- Patch pipeline: training, evaluation, demo, run orchestration, manifests, captured images, and checked-in attack artifacts.
- Research loop: paper ingestion, candidate ranking, draft-note generation, verified notes, and longer-form synthesis documents.
- Shared layer: bootstrap, dependency verification, and third-party code used by one or both tracks.

Boundary rules:

- `experiments/`, top-level `configs/`, top-level `data/`, and `outputs/` belong to the patch pipeline.
- `research/` owns the machine-assisted literature loop and should not become a dependency of the patch runtime.
- `docs/operations/` documents the patch workflow; `docs/notes/`, `docs/research/`, and `docs/papers/` belong to the literature track.
- `tests/patch_tests/` covers patch code; `tests/research_tests/` covers the research loop.

---

## Results

### Direct Training (patch trained and evaluated on the same model)

| Model | Suppression | Clean → Patched |
|---|---|---|
| YOLOv8n | **90.0%** | 20 → 2 detections |
| YOLO11n | **72.7%** | 33 → 9 detections |
| YOLO26n | **16.3%** | 43 → 36 detections |

YOLO26n's low suppression despite full loss convergence (`final_det_loss: 0.108`) is a structural finding: training optimizes the auxiliary `one2many` head, but inference uses the `one2one` (Hungarian matching) head. These are architecturally separate.

### Transfer Matrix (patch from one model evaluated on another)

| Patch Source → Eval Model | Suppression |
|---|---|
| v8n → v11n | 33.3% |
| v11n → v8n | 55.0% |
| v26n → v8n | 45.0% |
| v26n → v11n | 24.2% |
| v8n → v26n | 14.0% |
| v11n → v26n | 9.3% |

### Joint Patches (one patch trained against two models simultaneously)

| Joint Patch → Eval Model | Suppression |
|---|---|
| v8n + v11n → v8n | 90.0% |
| v8n + v11n → v11n | 66.7% |
| v8n + v26n → v26n | 18.6% |

### Warm-Start Experiment (v26n initialized from v8n 90% patch, 2000 epochs)

| Direction | Suppression |
|---|---|
| v26n warmstart → v26n | 14.0% |
| v26n warmstart → v8n | 95.0% |
| v26n warmstart → v11n | 36.4% |

Warm-starting confirmed that the v26n barrier is initialization-independent — the optimizer finds the same local minimum regardless of where it starts.

---

## Live Demo

### Setup

```bash
./scripts/bootstrap.sh
source .venv/bin/activate
```

### Digital split-screen demo (no printing needed)

Shows a split-screen: clean YOLO detections on the left, the same frame with the patch digitally overlaid on the right. A running suppression percentage updates every 30 frames.

```bash
python experiments/live_demo.py \
  --patch outputs/yolov8n_patch_v2/patches/patch.png \
  --mode digital
```

Press **Q** to quit.

### Physical demo (print and hold patch in front of camera)

First, generate the print-ready file:

```bash
python experiments/live_demo.py \
  --patch outputs/yolov8n_patch_v2/patches/patch.png \
  --export-print 300
```

This saves `outputs/yolov8n_patch_v2/patches/patch_print_300dpi.png` — an 8" × 8" patch at 300 DPI.

**Print instructions:**
1. Open `patch_print_300dpi.png` in Preview (macOS)
2. Print at **Actual Size / 100%** — disable "Fit to Page"
3. Laminating improves color accuracy
4. Hold at 0.5–2 m from the camera, patch facing forward

Then run the live detection feed:

```bash
python experiments/live_demo.py \
  --patch outputs/yolov8n_patch_v2/patches/patch.png \
  --mode physical
```

Physical suppression will be lower than digital because printer color shift, lighting, and viewing angle perturb the patch. The patch was trained with Non-Printability Score (NPS) loss to partially compensate. Use `experiments/physical_benchmark.py` for a structured physical benchmark instead of quoting a fixed percentage from the deck.

### Demo options

| Flag | Default | Description |
|---|---|---|
| `--patch` | required | Path to `patch.png` |
| `--model` | `yolov8n` | YOLO model to run against |
| `--mode` | `digital` | `digital` or `physical` |
| `--conf` | `0.5` | Detection confidence threshold |
| `--camera` | `0` | Webcam index |
| `--patch-scale` | `4` | Digital overlay upscale factor (4 → 400×400px on screen) |
| `--export-print` | — | Generate print PNG at given DPI and exit |

---

## Training Pipeline

Training runs in Google Colab (GPU required). Open the notebook:

[experiments/colab_run.ipynb](experiments/colab_run.ipynb)

Or open directly in Colab:

```
https://colab.research.google.com/github/Cmaddock99/Patch_Yolo/blob/main/experiments/colab_run.ipynb
```

The notebook runs top to bottom. Edit the parameters cell (§2) to select model, run name, and epoch target before running §5.

The training script (`experiments/ultralytics_patch.py`) supports:
- **Source-only training**: single model gradient descent on the patch
- **Warm-start**: initialize patch from an existing PNG (`--load-patch`)
- **Joint training**: optimize one patch against two models simultaneously (`--co-model`)
- **Placement regimes**: torso-centered or deterministic off-object placement (`--placement-regime`)
- **Robustness augmentations**: DePatch block erasing, T-SEA cutout, ShakeDrop-style self-ensemble, rigid rotation EoT, TPS-style cloth EoT, NPS loss, TV loss
- **Artifact contracts**: writes `patch.png`, `patch_artifact.json`, and `results.json` for downstream imported-patch evaluation
- **Drive checkpointing**: saves to Google Drive every 100 epochs for safe Colab reconnect

For the planned queued runs, use the dedicated Colab bundle path instead of hand-editing notebook parameters:

```bash
./scripts/start_colab_runs.sh
```

That emits a Colab-ready tarball, job specs, queue wrappers, and a quickstart under `outputs/colab_runs/`.

Runbook:

[docs/operations/colab_runs.md](docs/operations/colab_runs.md)

The run outputs in this repo are kept as reproducibility artifacts for the
reported experiments. New runs should continue to follow the same output
contract (`patch.png`, `patch_artifact.json`, `results.json`).

---

## Key Technical Findings

**Why YOLO26n is hard:** YOLO26n uses end-to-end Hungarian matching (`head_end2end: true`). During training, gradients flow through the `one2many` auxiliary head. During inference, detections come from the `one2one` head. These heads are architecturally separate — minimizing `one2many` scores does not suppress `one2one` detections. This explains why `final_det_loss` converges lower than v8n/v11n yet suppression is far weaker.

**Transfer asymmetry:** v11n → v8n transfers better (55%) than v8n → v11n (33.3%), suggesting v11n's adversarial features are a superset. v26n patches transfer well to v8n/v11n despite low self-suppression.

**Joint patches:** Joint training with equal gradient weight produces patches that generalize better, at a modest cost to per-model peak suppression.

---

## Project Structure

```
configs/
  colab_runs.json        # queued Colab experiment definitions
  nuc_handoff.json       # local + Colab handoff orchestration config

data/
  manifests/             # image manifest files used by training/eval
  custom_images/         # 48 captured source images used in the experiments

docs/
  operations/            # patch pipeline runbooks
  notes/                 # paper-by-paper literature notes
  research/              # curated syntheses, evidence tables, roadmap, and the pre-registered study rules
  papers/                # local PDF corpus for literature review

experiments/
  ultralytics_patch.py   # Core training script (capstone; kept as is so results reproduce)
  colab_run.ipynb        # Colab notebook (capstone training)
  live_demo.py           # Webcam demo (digital + physical modes)
  universal_patch.py     # Current trainer: one universal patch for YOLO26n (Nov-Dec 2026)
  make_*_notebook.py     # Generators for the study notebooks (*_colab.ipynb)
  defense_in_loop.py     # Defense-in-the-loop helpers for adaptive attacks

outputs/
  yolov8n_patch_v2/      # 90% suppression patch + results
  yolo11n_patch_v2/      # 72.7% suppression patch + results
  yolo26n_patch_v2/      # 16.3% suppression patch + results
  yolov8n+yolo11n_joint_patch_v2/
  yolov8n+yolo26n_joint_patch_v2/
  yolo26n_patch_v2_warmstart/

research/
  scripts/               # ingest, citation expansion, and draft-note tooling
  config/                # source query and seed-paper configuration

scripts/
  bootstrap.sh           # shared environment setup
  verify_setup.py        # shared dependency/path verification
  run_nuc_handoff.py     # patch pipeline orchestration

tests/
  patch_tests/           # adversarial patch pipeline coverage
  research_tests/        # research loop coverage
```

---

## Evaluation Utilities

```bash
python experiments/failure_grid.py \
  --patch outputs/yolov8n_patch_v2/patches/patch.png \
  --model yolov8n

python experiments/physical_benchmark.py \
  --patch outputs/yolov8n_patch_v2/patches/patch.png \
  --artifact-name yolov8n_patch_v2 \
  --model yolov8n
```

`experiments/defense_eval.py` is kept as the legacy preprocessing baseline. New defense development should land in `YOLO-Bad-Triangle`.

## NUC Handoff

Use the NUC launcher when you want the two-repo cycle staged from one command:

```bash
./scripts/start_nuc_handoff.sh
```

That command bootstraps both repos, generates a timestamped handoff bundle under `outputs/nuc_handoff/`, packages a Colab-ready bundle from the exact local repo state, and runs any local-ready failure-grid / imported-patch evaluation steps for artifacts already present.

The generated handoff bundle now includes `handoff/run_<job>.sh` Colab wrappers, `sequential_status.json`, and a spec sheet that reports:

- the next recommended Colab job
- Gate A / B / C status
- which artifacts are digitally complete
- which artifacts, if any, are ready for physical benchmarking

The intended loop is one job at a time: run the recommended Colab wrapper, copy the returned run directory plus `outputs/colab_job_summaries/<job>.json` back into this repo, then rerun `./scripts/start_nuc_handoff.sh`.

The permanent runbook is here:

[docs/operations/nuc_handoff.md](docs/operations/nuc_handoff.md)

---

## Setup

```bash
./scripts/bootstrap.sh       # creates .venv, installs requirements.txt
source .venv/bin/activate
python scripts/verify_setup.py
```

Python 3.12. Dependencies: `ultralytics`, `torch`, `torchvision`, `opencv-python`, `pillow`, `numpy`, `tqdm`.

## Tests

Use the repo venv explicitly so the research dependencies are available:

```bash
./.venv/bin/pytest -q tests
```

Or run one track at a time:

```bash
./.venv/bin/pytest -q tests/patch_tests
./.venv/bin/pytest -q tests/research_tests
```

## License

[AGPL-3.0](LICENSE), the same license as [YOLO-Bad-Triangle](https://github.com/Cmaddock99/YOLO-Bad-Triangle) and the Ultralytics library both are built on. It covers the code, the notebooks, the notes and the patches trained here. You may use, change and share them, for commercial work too. If you pass them on, changed or not, or let people use a changed version over a network, you have to offer them the source under the same license.

It does not cover:

- Papers by other people: [`docs/papers/`](docs/papers/) lists them with links (the PDFs were taken out on 2026-12-26). They belong to their authors and publishers, and so does everything quoted from them in the notes.
- The photos in [`data/custom_images/`](data/custom_images/) and their copies in `outputs/`, with or without a patch on them. They show a person and are here only so that the results can be checked. No license is given for them.
- `third_party/NaturalisticAdversarialPatches`: a link to someone else's repository. Nothing from it is copied here.

One part has its own terms: the YOLOv5 wrapper class in [`create_adv_patch.py`](create_adv_patch.py) is adapted from an example of the Adversarial Robustness Toolbox, under the MIT License. The notice is in the file.

Photos, models and other packages that the scripts download keep their own licenses.

Copyright © 2026 Cmaddock99.

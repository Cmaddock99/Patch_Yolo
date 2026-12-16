# Adversarial Patch Experiments

Everything in this directory is part of the patch pipeline.

- `ultralytics_patch.py` is the capstone training and evaluation runner (kept unchanged so the
  capstone results reproduce).
- `universal_patch.py` is the current trainer (Nov-Dec 2026): one universal patch for YOLO26n, with
  optional defense-in-the-loop attacks (`defense_in_loop.py`), a gradient-free random-search optimizer,
  and per-study Colab notebooks (`*_colab.ipynb`, built by the `make_*_notebook.py` generators).
- `colab_run.ipynb` is the GPU/Colab execution path.
- `live_demo.py`, `failure_grid.py`, `physical_benchmark.py`, and
  `defense_eval.py` are patch-focused evaluation and demo utilities.

Research-loop automation does not belong here. Literature tooling lives under
`research/scripts/`.

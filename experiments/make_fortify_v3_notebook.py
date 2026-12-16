"""Write the fortify_v3 Colab notebook (hardening, third try: a much smaller learning rate + background patches on every photo).

    python experiments/make_fortify_v3_notebook.py [OUT.ipynb]

Default output: experiments/fortify_v3_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/fortify_v3_rule_2026-12-10.md; tests/patch_tests/test_fortify_v3_notebook.py pins it). Cells are
kept separate (GPU check, paths, helpers, setup, settings, runs, summary) so a pre-flight on the lab box can run the
real cells against a simulated /content. Same layout and inputs as the fortify_v2 notebook; what changed is the
settings cell (four runs; the learning rate moves into each run), the names, and the output helper, which now shows
at most one progress-bar line every 30 s on screen (console.log still gets every line): v2's ~0.5 MB of progress
lines froze the Colab page.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Hardening YOLO26n, third try (`fortify_v3`)

The second try (`fortify_v2`, Dec 9) kept the protection and cut the fake people a lot, but it still cost 3.3 points of
accuracy on ordinary COCO photos (the limit is 1), and a patch with nobody under it still counted as a person on 4.6%
of empty photos (the limit is 2%). Even the same fine-tune without patches cost 1.3 points. This notebook runs four
short fine-tunes of YOLO26n with a much smaller learning rate, under a rule fixed before it started
(AP `docs/research/fortify_v3_rule_2026-12-10.md`). Everything else is as in v2: no warm-up, the loss weighting
YOLO26's own training ends with, and the same pool of 64 patches.

- **Run "lo" (the candidate):** learning rate 0.0003 (v2: 0.002), close to where YOLO26n's own training ended, and
  background patches on every photo (v2: half of them).
- **Run "ctl" (control):** the same fine-tune without patches.
- **Run "mid":** the candidate with a middle learning rate (0.0008), to show how the results move with it.
- **Run "half":** the candidate with background patches on half the photos, as in v2, to show what the extra ones change.

The patches the runs are judged on (r3_20k, TC-EGA, v2_A_orth, v3_R_orth_s12000 and fa1_r3_s4000) are never used
here; the lab box scores all four runs afterwards.

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and approve Google
Drive. About 3.5 hours; keep the tab open. If the page freezes, reload it: the runs keep going on Colab's machine. If
Colab disconnects, open it again and Run all: finished runs are skipped and the unfinished one resumes where it stopped.
"""

GPU = """
# the rule fixes the GPU (a T4) so every run uses the same math (A100/L4 default to TF32 convolutions)
import subprocess
try:
    GPU_NAME = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                              capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    GPU_NAME = ''
print('GPU:', GPU_NAME or 'none')
if 'T4' not in GPU_NAME:
    raise RuntimeError('This study runs on a T4: Runtime > Change runtime type > T4 GPU > Save, then Run all')
"""

PATHS = """
from google.colab import drive
drive.mount('/content/drive')
C = '/content'
BASE = '/content/drive/MyDrive/Adversarial Patch Research/colab'
IN = f'{BASE}/fortify_v3'
RUNS = f'{BASE}/runs'
"""

HELPERS = """
import json, os, shlex, subprocess, time
q = shlex.quote
BAR_EVERY = 30  # seconds between progress-bar lines shown here; console.log gets every line


def is_bar(line):
    # ultralytics' progress bars ('━'/'─' blocks): each update arrives as its own line
    return '━' in line or '─' in line


def run(cmd, log=None):
    \"\"\"Run a shell command, stream its output here (libpng warnings dropped, progress bars thinned out) and
    into log (every line); stop the notebook on failure.\"\"\"
    print('$', cmd, flush=True)
    handle = open(log, 'a') if log else None
    proc = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    shown = -BAR_EVERY
    for line in proc.stdout:
        if 'libpng warning' in line:
            continue
        if handle:
            handle.write(line)
            handle.flush()
        if is_bar(line) and '100%' not in line:
            if time.time() - shown < BAR_EVERY:
                continue
            shown = time.time()
        print(line, end='', flush=True)
    proc.wait()
    if handle:
        handle.close()
    if proc.returncode != 0:
        raise RuntimeError(f'exit code {proc.returncode}: {cmd}')
"""

SETUP = """
# the lab scores with ultralytics 8.4.23, so the runs train with it too (checkpoints load the same way)
run('pip install -q ultralytics==8.4.23')
import torch, ultralytics
print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)
if ultralytics.__version__ != '8.4.23':
    raise RuntimeError(f'ultralytics {ultralytics.__version__} imported; Runtime > Restart session, then Run all')
# inputs: training and practice photos (patchsets_v2.tar), code + weights + patch pool + labels
# (fortify_v3_inputs.tar); the dataset's photo folders are rebuilt from the photo sets
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + \"/patchsets_v2.tar\")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + \"/fortify_v3_inputs.tar\")} -C {C}')
run(f'python {C}/ybt/scripts/training/build_fortify_data.py assemble --dataset {C}/fortify_data --sets {C}/sets')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'train_fortify.py': f'{C}/ybt/scripts/training/train_fortify.py',
    'build_fortify_data.py': f'{C}/ybt/scripts/training/build_fortify_data.py',
    'lab/__init__.py': f'{C}/ybt/src/lab/__init__.py',
    'lab/fortify/__init__.py': f'{C}/ybt/src/lab/fortify/__init__.py',
    'lab/fortify/adversary.py': f'{C}/ybt/src/lab/fortify/adversary.py',
    'lab/fortify/head_logits.py': f'{C}/ybt/src/lab/fortify/head_logits.py',
    'lab/fortify/patches.py': f'{C}/ybt/src/lab/fortify/patches.py',
    'lab/fortify/trainer.py': f'{C}/ybt/src/lab/fortify/trainer.py',
    'yolo26n.pt': f'{C}/weights/yolo26n.pt',
    'patch_pool_v1': f'{C}/patch_pool_v1',
    'data.yaml': f'{C}/fortify_data/data.yaml',
    'sources.json': f'{C}/fortify_data/sources.json',
    'build_info.json': f'{C}/fortify_data/build_info.json',
    'images_train': f'{C}/fortify_data/images/train',
    'labels_train': f'{C}/fortify_data/labels/train',
    'images_val': f'{C}/fortify_data/images/val',
    'labels_val': f'{C}/fortify_data/labels/val',
}
run(f'python {C}/colab_manifest.py verify {C}/MANIFEST.json '
    + ' '.join(f'--path {q(name + \"=\" + path)}' for name, path in WHERE.items()))
"""

SETTINGS = """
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
print(TRAINER, COMMON, ARMS, sep='\\n')
"""

ARMS_CELL = """
# the four fine-tunes, in this order (each resumes from its last.pt and adversary state if Colab stopped)
import torch


def finished(last):
    # ultralytics marks a finished run's last.pt with epoch -1 (its optimizer is stripped)
    return torch.load(last, map_location='cpu', weights_only=False).get('epoch') == -1


for name, extra in ARMS.items():
    out = f'{RUNS}/{name}'
    if os.path.isfile(f'{out}/done.txt'):
        print(name, 'finished already')
        continue
    os.makedirs(out, exist_ok=True)
    last = f'{out}/weights/last.pt'
    if os.path.isfile(last) and finished(last):
        print(name, 'finished already (training ended before done.txt)')
    else:
        run(f'cp {C}/MANIFEST.json {q(out)}/MANIFEST.json')
        resume = ' --resume' if os.path.isfile(last) else ''
        run(f'cd {C} && {TRAINER} {COMMON} {extra} --name {name}{resume}', log=f'{out}/console.log')
    open(f'{out}/done.txt', 'w').write('finished\\n')
"""

SUMMARY = """
import csv


def last_row(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    return {k.strip(): v.strip() for k, v in rows[-1].items()} if rows else {}


summary = {}
for name in ARMS:
    out = f'{RUNS}/{name}'
    log = [json.loads(line) for line in open(f'{out}/fortify_log.jsonl')] if os.path.isfile(
        f'{out}/fortify_log.jsonl') else []
    steps = [r for r in log if 'step' in r]
    record = json.load(open(f'{out}/fortify_args.json'))
    summary[name] = {
        'final_epoch': last_row(f'{out}/results.csv'),
        'loss_schedule': [r for r in log if 'one2many_weight' in r],
        'adversary_first': steps[0] if steps else None,
        'adversary_last': steps[-1] if steps else None,
        'versions': record['versions'],
        'cuda': record['cuda'],
    }
    print(name, json.dumps(summary[name], indent=1))
json.dump(summary, open(f'{RUNS}/fortify_v3_summary.json', 'w'), indent=1)
open(f'{RUNS}/fortify_v3_done.txt', 'w').write('finished\\n')
print('ALL DONE. The lab box scores the four runs next (rule: AP docs/research/fortify_v3_rule_2026-12-10.md); '
      'nothing else to do here.')
"""

# cell order matters: the lab-box pre-flight runs the code cells after the GPU check and Drive mount
CELLS = [
    ("markdown", INTRO),
    ("code", GPU),
    ("code", PATHS),
    ("code", HELPERS),
    ("code", SETUP),
    ("code", SETTINGS),
    ("code", ARMS_CELL),
    ("code", SUMMARY),
]


def cell(kind: str, text: str) -> dict:
    source = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def notebook() -> dict:
    return {
        "cells": [cell(kind, text) for kind, text in CELLS],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "fortify_v3_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

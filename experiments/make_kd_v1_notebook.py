"""Write the kd_v1 Colab notebook (hardening with clean-teacher distillation: fortify_v3_lo's recipe + a feature loss).

    python experiments/make_kd_v1_notebook.py [OUT.ipynb]

Default output: experiments/kd_v1_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/kd_v1_rule_2026-12-16.md; tests/patch_tests/test_kd_v1_notebook.py pins it). Copied from
make_fortify_v3_notebook.py: same cells, helpers and inputs layout. Changed: the settings cell (two runs, each
fortify_v3_lo's settings plus YBT's --distill-* options; PYTHONHASHSEED=0 for the trainer), the names, the inputs
(YBT's lab/fortify/distill.py added) and the summary (the distillation log lines).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Hardening YOLO26n with a "keep it normal" teacher (`kd_v1`)

The Dec 10 hardened model (`fortify_v3_lo`) blocks most of the patch's damage but costs about 4 points of accuracy
on ordinary COCO photos. Mixing it 40/60 with stock YOLO26n (`b40`) removed the cost but kept only part of the
protection. This notebook trains the same hardened model again with one addition: a frozen copy of stock YOLO26n
looks at every training photo without patches, and the model in training is pulled back toward what that copy sees
(the UDFA/KDAT idea). The rule was fixed before it started (AP `docs/research/kd_v1_rule_2026-12-16.md`).

- **Run `kd_v1_w10`:** `fortify_v3_lo`'s settings exactly, plus the pull at weight 10.
- **Run `kd_v1_w30`:** the same at weight 30.

No patch the runs are judged on is used here; the lab box scores both runs, and their blends with YOLO26n, afterwards.

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and approve Google
Drive. Several hours; keep the tab open. If the page freezes, reload it: the runs keep going on Colab's machine. If
Colab disconnects, open it again and Run all: a finished run is skipped and the unfinished one resumes where it stopped.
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
IN = f'{BASE}/kd_v1'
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
# (kd_v1_inputs.tar); the dataset's photo folders are rebuilt from the photo sets
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + \"/patchsets_v2.tar\")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + \"/kd_v1_inputs.tar\")} -C {C}')
run(f'python {C}/ybt/scripts/training/build_fortify_data.py assemble --dataset {C}/fortify_data --sets {C}/sets')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'train_fortify.py': f'{C}/ybt/scripts/training/train_fortify.py',
    'build_fortify_data.py': f'{C}/ybt/scripts/training/build_fortify_data.py',
    'lab/__init__.py': f'{C}/ybt/src/lab/__init__.py',
    'lab/fortify/__init__.py': f'{C}/ybt/src/lab/fortify/__init__.py',
    'lab/fortify/adversary.py': f'{C}/ybt/src/lab/fortify/adversary.py',
    'lab/fortify/distill.py': f'{C}/ybt/src/lab/fortify/distill.py',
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
# ---- fixed by the rule (AP docs/research/kd_v1_rule_2026-12-16.md): do not edit ------------------
TRAINER = (f'PYTHONPATH={C}/ybt/src PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 '
           f'python {C}/ybt/scripts/training/train_fortify.py')
COMMON = (f'--data {C}/fortify_data/data.yaml --model {C}/weights/yolo26n.pt --out {q(RUNS)} '
          '--epochs 15 --batch 16 --nbs 64 --imgsz 640 --optimizer SGD --lrf 0.1 '
          '--warmup-epochs 0 --loss-schedule final --close-mosaic 3 --seed 0 --workers 2 --amp 1 --log-every 20')
POOL = (f'--adversary patch_pool --pool-dir {C}/patch_pool_v1 --pool-noise 7 --pool-grey 7 '
        '--patch-frac 0.5 --inner-steps 5 --step-min 0.004 --step-max 0.016 --beta 0.25 '
        '--person-scale 0.25 --min-patch-px 16 --margin -1.5 --patch-size 300')
BG = '--bg-count 2 --bg-min-px 16 --bg-max-frac 0.25'
LO = f'--lr0 0.0003 {POOL} --bg-frac 1.0 {BG}'  # fortify_v3_lo's run, unchanged
KD = f'--distill-teacher {C}/weights/yolo26n.pt --distill-bn batch --distill-logit 0'
ARMS = {
    'kd_v1_w10': f'{LO} {KD} --distill-feat 10',
    'kd_v1_w30': f'{LO} {KD} --distill-feat 30',
}
print(TRAINER, COMMON, ARMS, sep='\\n')
"""

ARMS_CELL = """
# the two fine-tunes, in this order (each resumes from its last.pt and adversary state if Colab stopped)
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
        'distill': [r['distill'] for r in log if 'distill' in r],
        'kd_first': next((r for r in log if 'kd_step' in r), None),
        'kd_last': next((r for r in reversed(log) if 'kd_step' in r), None),
        'versions': record['versions'],
        'cuda': record['cuda'],
    }
    print(name, json.dumps(summary[name], indent=1))
json.dump(summary, open(f'{RUNS}/kd_v1_summary.json', 'w'), indent=1)
open(f'{RUNS}/kd_v1_done.txt', 'w').write('finished\\n')
print('ALL DONE. The lab box scores the two runs next (rule: AP docs/research/kd_v1_rule_2026-12-16.md); '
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
    out = (
        Path(args[0]) if args else Path(__file__).resolve().parent / "kd_v1_colab.ipynb"
    )
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

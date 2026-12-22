"""Write the b40_final_v1 Colab notebook (YOLO26n's final model b40: a transfer attack from its hardened ingredient,
plus two seed repeats of the ingredient's training).

    python experiments/make_b40_final_v1_notebook.py [OUT.ipynb]

Default output: experiments/b40_final_v1_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/b40_final_v1_rule_2026-12-19.md; tests/patch_tests/test_b40_final_v1_notebook.py pins it). Cells are
kept separate (GPU check, Drive mount + paths, helpers, setup, settings, attack runs, hardening runs, summary) so a
pre-flight on the lab box can run the real cells against a simulated /content.

Part A copies kd_attack_v1's attack recipe (make_kd_attack_v1_notebook.py) with the attacked weights changed to
fortify_v3_lo (b40's hardened ingredient) and only the two gradient warm starts; its inputs unpack under /content/atk.
Part B copies fortify_v3's lo run (make_fortify_v3_notebook.py) with only the seed and the run name changed, from
fortify_v3's own inputs tar on Drive, unpacked at /content exactly as fortify_v3 did. Both trainers run with
PYTHONHASHSEED=0. The Drive mount and the run cells use colab_guards (a failed mount stops the notebook).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_guards import DRIVE_CHECK, DRIVE_MOUNT  # noqa: E402

INTRO = """
# YOLO26n's final model: last checks (`b40_final_v1`)

`b40` (a 60/40 weight blend of YOLO26n and the hardened model `fortify_v3_lo`) is the lab's hardened YOLO26n. It
held a fresh patch trained against it (Dec 15-16). This notebook does the last two Colab jobs before its final exam,
under a rule fixed before any of it started (AP `docs/research/b40_final_v1_rule_2026-12-19.md`).

**Part A (decides): an attacker who knows the recipe but not the blend.** A 2025 study of merged models ("Merge Now,
Regret Later") found that attacks made on one ingredient of a merged model transfer to the merged model very well.
So these two runs train fresh patches against `fortify_v3_lo` alone; the lab box then scores them on `b40`.

- **bf1_r3:** starts from r3_20k, our strongest patch against the original model.
- **bf1_tcega:** starts from TC-EGA (a published patch; r3_20k's own starting point).

Every 500 steps the patch is scored exactly the way the lab scores it (person AP50 on the practice photos, here on
`fortify_v3_lo`). Runs stop once more steps stop helping (at most 20,000 steps).

**Part B (report): is `b40`'s recipe luck?** `fortify_v3_lo`'s fine-tune is run again with two other random seeds
(`fortify_v3_lo_s1`, `fortify_v3_lo_s2`). The lab box blends each with YOLO26n the way `b40` was made and checks
that the blends pass the same bars.

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and approve Google
Drive. Probably 5 to 6 hours in all; keep the tab open. If the page freezes, reload it: the runs keep going on Colab's
machine. If Colab disconnects, open it again and Run all: every run resumes where it stopped, and finished runs are
skipped. If the Drive cell stops with an error, use Runtime → Disconnect and delete runtime, then Run all again.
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

PATHS = (
    DRIVE_MOUNT
    + """
C = '/content'
CA = '/content/atk'  # Part A's inputs (the attack trainer, the attacked weights, the starts, the placements)
BASE = '/content/drive/MyDrive/Adversarial Patch Research/colab'
IN = f'{BASE}/b40_final_v1'
F3IN = f'{BASE}/fortify_v3'  # Part B reuses fortify_v3's inputs tar unchanged
RUNS = f'{BASE}/runs'
"""
)

HELPERS = """
import json, os, shlex, subprocess, time
q = shlex.quote
SHOW_EVERY = 60  # seconds between progress lines shown here (trainer step lines, progress bars); console.log gets all


def is_step_line(line):
    # the attack trainer's every-10-steps line ('step 120/20000 det ...'); checks, plateau and resume lines have no '/'
    parts = line.split(' ', 2)
    return len(parts) > 1 and parts[0] == 'step' and '/' in parts[1]


def is_bar(line):
    # ultralytics' progress bars ('━'/'─' blocks): each update arrives as its own line; a bar's 100% line is kept
    return ('━' in line or '─' in line) and '100%' not in line


def run(cmd, log=None):
    \"\"\"Run a shell command, stream its output here (libpng warnings dropped, progress lines thinned out) and
    into log (every line); stop the notebook on failure.\"\"\"
    print('$', cmd, flush=True)
    handle = open(log, 'a') if log else None
    proc = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    shown = {'step': -SHOW_EVERY, 'bar': -SHOW_EVERY}
    for line in proc.stdout:
        if 'libpng warning' in line:
            continue
        if handle:
            handle.write(line)
            handle.flush()
        kind = 'step' if is_step_line(line) else 'bar' if is_bar(line) else None
        if kind:
            if time.time() - shown[kind] < SHOW_EVERY:
                continue
            shown[kind] = time.time()
        print(line, end='', flush=True)
    proc.wait()
    if handle:
        handle.close()
    if proc.returncode != 0:
        raise RuntimeError(f'exit code {proc.returncode}: {cmd}')
"""

SETUP = """
# the lab scores with ultralytics 8.4.23, so both parts run with it (the attack's checks are then the lab's own AP50,
# and the fine-tunes' checkpoints load the same way)
run('pip install -q ultralytics==8.4.23')
import torch, ultralytics
print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)
if ultralytics.__version__ != '8.4.23':
    raise RuntimeError(f'ultralytics {ultralytics.__version__} imported; Runtime > Restart session, then Run all')
# inputs: training and practice photos (patchsets_v2.tar); Part A's code + fortify_v3_lo + starts + placements
# (b40_final_v1_inputs.tar, under /content/atk); Part B's code + YOLO26n + patch pool + labels (fortify_v3's
# fortify_v3_inputs.tar, at /content as in fortify_v3), whose photo folders are rebuilt from the photo sets
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{CA}/MANIFEST.json'):
    os.makedirs(CA, exist_ok=True)
    run(f'tar -xf {q(IN + "/b40_final_v1_inputs.tar")} -C {CA}')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(F3IN + "/fortify_v3_inputs.tar")} -C {C}')
run(f'python {C}/ybt/scripts/training/build_fortify_data.py assemble --dataset {C}/fortify_data --sets {C}/sets')
# every input must match the lab box's copy (each tar's MANIFEST.json, built on the NUC) before any GPU time
WHERE_A = {
    'universal_patch.py': f'{CA}/universal_patch.py',
    'val_pipeline.py': f'{CA}/val_pipeline.py',
    'fortify_v3_lo.pt': f'{CA}/weights/fortify_v3_lo.pt',
    'val_pipeline_practice.json': f'{CA}/val_pipeline_practice.json',
    'r3_20k.png': f'{CA}/inits/r3_20k.png',
    'tcega_yolov5.png': f'{CA}/inits/tcega_yolov5.png',
    'inria_train514_images': f'{C}/sets/inria/train514/images',
    'inria_train514_labels': f'{C}/sets/inria/train514/labels',
    'coco_person_train_images': f'{C}/sets/coco/person_train/images',
    'coco_person_train_labels': f'{C}/sets/coco/person_train/labels',
    'inria_val100_images': f'{C}/sets/inria/val100/images',
    'inria_val100_labels': f'{C}/sets/inria/val100/labels',
    'coco_person_val150_images': f'{C}/sets/coco/person_val150/images',
    'coco_person_val150_labels': f'{C}/sets/coco/person_val150/labels',
}
WHERE_B = {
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
for manifest, where in ((f'{CA}/MANIFEST.json', WHERE_A), (f'{C}/MANIFEST.json', WHERE_B)):
    run(f'python {C}/colab_manifest.py verify {manifest} '
        + ' '.join(f'--path {q(name + "=" + path)}' for name, path in where.items()))
"""

SETTINGS = """
# ---- fixed by the rule (AP docs/research/b40_final_v1_rule_2026-12-19.md): do not edit -----------
# Part A: fresh patches trained against b40's hardened ingredient fortify_v3_lo alone (scored on b40 by the lab box)
ATTACKER = f'cd {CA} && PYTHONHASHSEED=0 python {CA}/universal_patch.py'
ATTACK = (f'--weights {CA}/weights/fortify_v3_lo.pt --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 20000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 3 --lr-decay-factor 0.5 '
          '--min-steps 6000 --save-val-patches '
          f'--val-metric ap50 --val-pipeline {CA}/val_pipeline_practice.json --val-root {C}/sets '
          f'--val-workdir {C}/valtmp')
ATTACK_RUNS = {  # run in this order; a later flag overrides ATTACK's (argparse keeps the last value)
    'bf1_r3': f'--init {CA}/inits/r3_20k.png',
    'bf1_tcega': f'--init {CA}/inits/tcega_yolov5.png',
}
# Part B: fortify_v3_lo's fine-tune again, only the seed changed (b40 = 0.6 x YOLO26n + 0.4 x the seed-0 run)
HARDENER = (f'PYTHONHASHSEED=0 PYTHONPATH={C}/ybt/src PYTHONDONTWRITEBYTECODE=1 '
            f'python {C}/ybt/scripts/training/train_fortify.py')
HARDEN = (f'--data {C}/fortify_data/data.yaml --model {C}/weights/yolo26n.pt --out {q(RUNS)} '
          '--epochs 15 --batch 16 --nbs 64 --imgsz 640 --optimizer SGD --lrf 0.1 '
          '--warmup-epochs 0 --loss-schedule final --close-mosaic 3 --workers 2 --amp 1 --log-every 20 '
          '--lr0 0.0003 '
          f'--adversary patch_pool --pool-dir {C}/patch_pool_v1 --pool-noise 7 --pool-grey 7 '
          '--patch-frac 0.5 --inner-steps 5 --step-min 0.004 --step-max 0.016 --beta 0.25 '
          '--person-scale 0.25 --min-patch-px 16 --margin -1.5 --patch-size 300 '
          '--bg-frac 1.0 --bg-count 2 --bg-min-px 16 --bg-max-frac 0.25')
HARDEN_RUNS = {
    'fortify_v3_lo_s1': '--seed 1',
    'fortify_v3_lo_s2': '--seed 2',
}
print(ATTACKER, ATTACK, ATTACK_RUNS, HARDENER, HARDEN, HARDEN_RUNS, sep='\\n')
"""

ATTACK_CELL = (
    DRIVE_CHECK
    + """
# Part A, the two attack runs (each resumes from its checkpoint.pt if Colab stopped; finished runs are skipped)
for name, extra in ATTACK_RUNS.items():
    out = f'{RUNS}/{name}'
    if os.path.isfile(f'{out}/summary.json'):
        s = json.load(open(f'{out}/summary.json'))
        print(name, 'finished already: best step', s['best']['step'], 'AP50 damage', s['best'].get('damage_mean'),
              'schedule', s.get('schedule'))
        continue
    os.makedirs(out, exist_ok=True)
    run(f'cp {CA}/MANIFEST.json {q(out)}/MANIFEST.json')
    run(f'{ATTACKER} {ATTACK} {extra} --output-dir {q(RUNS)} --run-name {name}', log=f'{out}/console.log')
"""
)

HARDEN_CELL = (
    DRIVE_CHECK
    + """
# Part B, the two seed repeats, in this order (each resumes from its last.pt and adversary state if Colab stopped)
import torch


def finished(last):
    # ultralytics marks a finished run's last.pt with epoch -1 (its optimizer is stripped)
    return torch.load(last, map_location='cpu', weights_only=False).get('epoch') == -1


for name, extra in HARDEN_RUNS.items():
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
        run(f'cd {C} && {HARDENER} {HARDEN} {extra} --name {name}{resume}', log=f'{out}/console.log')
    open(f'{out}/done.txt', 'w').write('finished\\n')
"""
)

SUMMARY = """
import csv


def last_row(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    return {k.strip(): v.strip() for k, v in rows[-1].items()} if rows else {}


summary = {}
for name in ATTACK_RUNS:
    s = json.load(open(f'{RUNS}/{name}/summary.json'))
    best = s['best']
    summary[name] = {'best_step': best['step'], 'ap50': best.get('ap50'), 'damage_mean': best.get('damage_mean'),
                     'gain_over_grey': best.get('gain_over_grey'), 'schedule': s.get('schedule'),
                     'minutes': s.get('minutes')}
    print(name, summary[name])
for name in HARDEN_RUNS:
    out = f'{RUNS}/{name}'
    record = json.load(open(f'{out}/fortify_args.json'))
    summary[name] = {'final_epoch': last_row(f'{out}/results.csv'), 'seed': record['settings']['seed'],
                     'versions': record['versions'], 'cuda': record['cuda']}
    print(name, json.dumps(summary[name], indent=1))
json.dump(summary, open(f'{RUNS}/b40_final_v1_colab_summary.json', 'w'), indent=1)
open(f'{RUNS}/b40_final_v1_colab_done.txt', 'w').write('finished\\n')
print('ALL DONE. Scoring happens on the lab box (rule: AP docs/research/b40_final_v1_rule_2026-12-19.md); '
      'nothing else to do here.')
"""

# cell order matters: the lab-box pre-flight runs the code cells after the GPU check and the Drive mount
CELLS = [
    ("markdown", INTRO),
    ("code", GPU),
    ("code", PATHS),
    ("code", HELPERS),
    ("code", SETUP),
    ("code", SETTINGS),
    ("code", ATTACK_CELL),
    ("code", HARDEN_CELL),
    ("code", SUMMARY),
]


def cell(kind: str, text: str) -> dict:
    source = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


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
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "b40_final_v1_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write the kd_attack_v1 Colab notebook (fresh patches trained against kd_v1's pick, the weight blend w30_b80).

    python experiments/make_kd_attack_v1_notebook.py [OUT.ipynb]

Default output: experiments/kd_attack_v1_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/kd_attack_v1_rule_2026-12-17.md). Cells are kept separate (GPU check, paths, helpers,
setup, settings, runs, summary) so a pre-flight on the lab box can run the real cells against a
simulated /content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Attacking the distilled blend (`kd_attack_v1`)

On Dec 16 the distillation study's pick, `w30_b80` (a 20/80 weight blend of YOLO26n and a hardened model
fine-tuned with a clean teacher), passed every hardening bar on the practice photos: clean accuracy within
a point of YOLO26n's, and r3_20k's damage cut from 47 to -2 points (INRIA) and from 23 to 8 (COCO). But
r3_20k was made against the *original* YOLO26n. This notebook trains fresh patches against `w30_b80`
itself, exactly as the Dec 15 re-attack did against `b40`, under a rule fixed before any of it started
(AP `docs/research/kd_attack_v1_rule_2026-12-17.md`).

- **ka1_r3:** starts from r3_20k, our strongest patch against the original model.
- **ka1_tcega:** starts from TC-EGA (a published patch; r3_20k's own starting point).
- **ka1_rs:** starts from r3_20k too, but uses no gradients at all (random search). If it beats the
  gradient runs, the gradients were misleading the attack.
- **ka1_rand:** starts from random noise.

Every 500 steps the patch is scored exactly the way the lab scores it (person AP50 on the practice
photos). Runs stop once more steps stop helping (at most 20,000 steps).

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and
approve Google Drive. Probably 4 to 7 hours in all. If Colab disconnects, open it again and Run all:
every run resumes where it stopped, and finished runs are skipped.
"""

GPU = """
# the rule fixes the GPU (a T4), as in every earlier attack round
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
IN = f'{BASE}/kd_attack_v1'
RUNS = f'{BASE}/runs'
"""

HELPERS = """
import json, os, shlex, subprocess, time
q = shlex.quote
STEP_EVERY = 60  # seconds between the trainer's step lines shown here; console.log gets every line


def is_step_line(line):
    # the trainer's every-10-steps line ('step 120/20000 det ...'); checks, plateau and resume lines have no '/'
    parts = line.split(' ', 2)
    return len(parts) > 1 and parts[0] == 'step' and '/' in parts[1]


def run(cmd, log=None):
    \"\"\"Run a shell command, stream its output here (libpng warnings dropped, step lines thinned out) and
    into log (every line); stop the notebook on failure.\"\"\"
    print('$', cmd, flush=True)
    handle = open(log, 'a') if log else None
    proc = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    shown = -STEP_EVERY
    for line in proc.stdout:
        if 'libpng warning' in line:
            continue
        if handle:
            handle.write(line)
            handle.flush()
        if is_step_line(line):
            if time.time() - shown < STEP_EVERY:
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
# inputs: training and practice photos (patchsets_v2.tar), code + the blended weights + starting points + the
# lab's patch placements (kd_attack_v1_inputs.tar), and ultralytics 8.4.23: the version the lab scores with,
# so every check below is the lab's own AP50 (8.4.41 differs by up to 0.006 on COCO)
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + "/kd_attack_v1_inputs.tar")} -C {C}')
try:
    import ultralytics
    have = ultralytics.__version__
except ImportError:
    have = None
if have != '8.4.23':
    run('pip install -q ultralytics==8.4.23')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'universal_patch.py': f'{C}/universal_patch.py',
    'val_pipeline.py': f'{C}/val_pipeline.py',
    'w30_b80.pt': f'{C}/weights/w30_b80.pt',
    'val_pipeline_practice.json': f'{C}/val_pipeline_practice.json',
    'r3_20k.png': f'{C}/inits/r3_20k.png',
    'tcega_yolov5.png': f'{C}/inits/tcega_yolov5.png',
    'inria_train514_images': f'{C}/sets/inria/train514/images',
    'inria_train514_labels': f'{C}/sets/inria/train514/labels',
    'coco_person_train_images': f'{C}/sets/coco/person_train/images',
    'coco_person_train_labels': f'{C}/sets/coco/person_train/labels',
    'inria_val100_images': f'{C}/sets/inria/val100/images',
    'inria_val100_labels': f'{C}/sets/inria/val100/labels',
    'coco_person_val150_images': f'{C}/sets/coco/person_val150/images',
    'coco_person_val150_labels': f'{C}/sets/coco/person_val150/labels',
}
run(f'python {C}/colab_manifest.py verify {C}/MANIFEST.json '
    + ' '.join(f'--path {q(name + "=" + path)}' for name, path in WHERE.items()))
"""

SETTINGS = """
# ---- fixed by the rule (AP docs/research/kd_attack_v1_rule_2026-12-17.md): do not edit -----------
TRAINER = f'cd {C} && PYTHONHASHSEED=0 python {C}/universal_patch.py'
COMMON = (f'--weights {C}/weights/w30_b80.pt --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 20000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 3 --lr-decay-factor 0.5 '
          '--min-steps 6000 --save-val-patches '
          f'--val-metric ap50 --val-pipeline {C}/val_pipeline_practice.json --val-root {C}/sets '
          f'--val-workdir {C}/valtmp')
ARMS = {  # run in this order; a later flag overrides COMMON's (argparse keeps the last value)
    'ka1_r3': f'--init {C}/inits/r3_20k.png',
    'ka1_tcega': f'--init {C}/inits/tcega_yolov5.png',
    'ka1_rs': (f'--init {C}/inits/r3_20k.png --optimizer rs --rs-alpha-init 0.3 --rs-batch 30 '
               '--rs-resample 2000 --lr-decays 0'),
    'ka1_rand': '--init random',
}
print(TRAINER, COMMON, ARMS, sep='\\n')
"""

ARMS_CELL = """
# the four runs (each resumes from its checkpoint.pt if Colab stopped; finished runs are skipped)
for name, extra in ARMS.items():
    out = f'{RUNS}/{name}'
    if os.path.isfile(f'{out}/summary.json'):
        s = json.load(open(f'{out}/summary.json'))
        print(name, 'finished already: best step', s['best']['step'], 'AP50 damage', s['best'].get('damage_mean'),
              'schedule', s.get('schedule'))
        continue
    os.makedirs(out, exist_ok=True)
    run(f'cp {C}/MANIFEST.json {q(out)}/MANIFEST.json')
    run(f'{TRAINER} {COMMON} {extra} --output-dir {q(RUNS)} --run-name {name}', log=f'{out}/console.log')
"""

SUMMARY = """
summary = {}
for name in ARMS:
    s = json.load(open(f'{RUNS}/{name}/summary.json'))
    best = s['best']
    summary[name] = {'best_step': best['step'], 'ap50': best.get('ap50'), 'damage_mean': best.get('damage_mean'),
                     'gain_over_grey': best.get('gain_over_grey'), 'schedule': s.get('schedule'),
                     'minutes': s.get('minutes')}
    print(name, summary[name])
json.dump(summary, open(f'{RUNS}/kd_attack_v1_colab_summary.json', 'w'), indent=1)
open(f'{RUNS}/kd_attack_v1_colab_done.txt', 'w').write('finished\\n')
print('ALL DONE. Scoring happens on the lab box (rule: AP docs/research/kd_attack_v1_rule_2026-12-17.md); '
      'nothing else to do here.')
"""

# cell order matters: the lab-box pre-flight runs cells 3-8 by index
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
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "kd_attack_v1_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write the fortify_v1_attack Colab notebook (fresh patches trained against the hardened pilot fortify_v1_mat).

    python experiments/make_fortify_v1_attack_notebook.py [OUT.ipynb]

Default output: experiments/fortify_v1_attack_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/fortify_v1_attack_rule_2026-12-08.md). Cells are kept separate (GPU check, paths, helpers,
setup, settings, runs, summary) so a pre-flight on the lab box can run the real cells against a
simulated /content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Attacking the hardened detector (`fortify_v1_attack`)

On Dec 4 we fine-tuned YOLO26n while a pool of patches kept attacking it (`fortify_v1_mat`). Against our
best patch (r3_20k) it worked: the patch's damage fell from 47 to 9 points (INRIA) and from 23 to 3
(COCO). But every patch in that test was made against the *original* YOLO26n. This notebook trains
fresh patches against the hardened model itself, under a rule fixed before any of it started
(AP `docs/research/fortify_v1_attack_rule_2026-12-08.md`).

- **Run fa1_r3:** starts from r3_20k, our strongest patch against the original model.
- **Run fa1_tcega:** starts from TC-EGA (a published patch; r3_20k's own starting point), the full
  recipe that made r3_20k, aimed at the hardened model this time.

Every 500 steps the patch is scored exactly the way the lab scores it (person AP50 on the practice
photos). After three checks in a row with no progress the step size is halved (up to three times);
after the last halving, three more checks with no progress stop the run (at most 20,000 steps).

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and
approve Google Drive. Probably 2 to 4 hours in all. If Colab disconnects, open it again and Run all:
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
IN = f'{BASE}/fortify_v1_attack'
RUNS = f'{BASE}/runs'
"""

HELPERS = """
import json, os, shlex, shutil, subprocess
q = shlex.quote


def run(cmd, log=None):
    \"\"\"Run a shell command, stream its output here (libpng warnings dropped) and into log;
    stop the notebook on failure.\"\"\"
    print('$', cmd, flush=True)
    handle = open(log, 'a') if log else None
    proc = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        if 'libpng warning' in line:
            continue
        print(line, end='', flush=True)
        if handle:
            handle.write(line)
            handle.flush()
    proc.wait()
    if handle:
        handle.close()
    if proc.returncode != 0:
        raise RuntimeError(f'exit code {proc.returncode}: {cmd}')
"""

SETUP = """
# inputs: training and practice photos (patchsets_v2.tar), code + the hardened weights + starting
# points + the lab's patch placements (fortify_v1_attack_inputs.tar), and ultralytics 8.4.23: the version
# the lab scores with, so every check below is the lab's own AP50 (8.4.41 differs by up to 0.006 on COCO)
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + "/fortify_v1_attack_inputs.tar")} -C {C}')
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
    'fortify_v1_mat_last.pt': f'{C}/weights/fortify_v1_mat_last.pt',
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
# ---- fixed by the rule (AP docs/research/fortify_v1_attack_rule_2026-12-08.md): do not edit ---------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = (f'--weights {C}/weights/fortify_v1_mat_last.pt --device cuda --seed 0 --resume '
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
ARMS = {  # run in this order
    'fa1_r3': f'--init {C}/inits/r3_20k.png',
    'fa1_tcega': f'--init {C}/inits/tcega_yolov5.png',
}
print(TRAINER, COMMON, ARMS, sep='\\n')
"""

ARMS_CELL = """
# the two runs (each resumes from its checkpoint.pt if Colab stopped; finished runs are skipped)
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
json.dump(summary, open(f'{RUNS}/fortify_v1_attack_colab_summary.json', 'w'), indent=1)
open(f'{RUNS}/fortify_v1_attack_colab_done.txt', 'w').write('finished\\n')
print('ALL DONE. Scoring happens on the lab box (rule: AP docs/research/fortify_v1_attack_rule_2026-12-08.md); '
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
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "fortify_v1_attack_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

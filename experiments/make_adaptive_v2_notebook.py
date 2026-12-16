"""Write the adaptive_v2 Colab notebook (a universal patch trained through ``selfat_v2_n0``).

    python experiments/make_adaptive_v2_notebook.py [OUT.ipynb]

Default output: experiments/adaptive_v2_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/adaptive_v2_rule_2026-11-28.md). Cells are kept separate (paths, helpers, setup,
settings, runs, summary) so a pre-flight on the lab box can run the real cells against a simulated
/content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Adaptive attack, round 2 (`adaptive_v2`)

On Nov 26 a patch trained *through* the old patch finder broke that defense. Yesterday a finder
retrained against attacks (`selfat_v2`) won its test. Now it gets the same treatment: fresh patches
trained through the whole new defense (finder + cover-up + YOLO26n), under a rule fixed before any
of them started (AP `docs/research/adaptive_v2_rule_2026-11-28.md`).

- **Run v2_A_sum:** starts from the patch that broke the old finder; the Nov 26 recipe.
- **Run v2_G_sum:** starts from a natural-looking published patch (GNAP), the finder's blind spot.
- **Run v2_A_orth:** like the first, but each step drops the part that would undo the other goal
  (Bryniarski et al. 2022's "orthogonal" step).

Every run trains until it stops improving: when progress stalls, the step size is halved once, and
the run stops when it stalls again (at most 6,000 steps).

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and
approve Google Drive. About 7-9 hours in total, so probably two sessions. If Colab disconnects or
runs out of GPU time, open it again later and Run all: every run resumes where it stopped, and
finished runs are skipped.
"""

GPU = "!nvidia-smi -L || echo 'NO GPU: Runtime > Change runtime type > T4 GPU'"

PATHS = """
from google.colab import drive
drive.mount('/content/drive')
C = '/content'
BASE = '/content/drive/MyDrive/Adversarial Patch Research/colab'
IN = f'{BASE}/adaptive_v2'
RUNS = f'{BASE}/runs'
"""

HELPERS = """
import json, os, shlex, subprocess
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
# inputs: training and practice photos (patchsets_v2.tar), code + weights + starting patches
# (adaptive_v2_inputs.tar), SAC's U-Net code at the commit the lab uses, ultralytics as on the lab box
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + "/adaptive_v2_inputs.tar")} -C {C}')
if not os.path.isdir(f'{C}/SegmentAndComplete'):
    run(f'git clone -q https://github.com/joellliu/SegmentAndComplete {C}/SegmentAndComplete')
run(f'git -C {C}/SegmentAndComplete checkout -q e00084d && '
    f'git -C {C}/SegmentAndComplete rev-parse --short HEAD')
try:
    import ultralytics
    have = ultralytics.__version__
except ImportError:
    have = None
if have != '8.4.41':
    run('pip install -q ultralytics==8.4.41')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'universal_patch.py': f'{C}/universal_patch.py',
    'defense_in_loop.py': f'{C}/defense_in_loop.py',
    'patch_finder.py': f'{C}/patch_finder.py',
    'yolo26n.pt': f'{C}/yolo26n.pt',
    'selfat_v2_hide_best.pth': f'{C}/weights/selfat_v2_hide_best.pth',
    'adaptive_A.png': f'{C}/inits/adaptive_A.png',
    'GNAP_ssd.png': f'{C}/inits/GNAP_ssd.png',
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
# ---- fixed by the rule (AP docs/research/adaptive_v2_rule_2026-11-28.md): do not edit ------------
TRAINER = f'cd {C} && python {C}/universal_patch.py'
COMMON = ('--model yolo26n --device cuda --seed 0 --resume '
          f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
          f'--val-set {C}/sets/inria/val100 --val-set {C}/sets/coco/person_val150 '
          '--loss boxmax --hinge-margin -1.5 --tv-weight 0.02 --patch-px 300 --patch-scale 0.25 '
          '--targets gt+det --target-conf 0.4 --min-person-px 40 --scale-jitter 0.15 --pos-jitter 0.05 '
          '--rot-max 10 --bright 0.08 --contrast 0.15 --noise 0.03 '
          '--steps 6000 --batch-size 16 --lr 0.002 --val-every 500 --checkpoint-every 100 '
          '--plateau-patience 3 --plateau-min-delta 0.005 --lr-decays 1 --lr-decay-factor 0.5 '
          '--min-steps 2500 '
          f'--defense finder --finder-module {C}/patch_finder.py --sac-root {C}/SegmentAndComplete '
          f'--finder-ckpt {C}/weights/selfat_v2_hide_best.pth --finder-threshold 0.7 '
          '--finder-complete none --finder-dilate 0 --finder-min-area 16 --finder-max-area-frac 0.25 '
          '--finder-close 2 --inpaint-radius 7 --evade-weight 1 --evade-margin 1')
ARMS = {  # run in this order
    'v2_A_sum': f'--init {C}/inits/adaptive_A.png --combine sum',
    'v2_G_sum': f'--init {C}/inits/GNAP_ssd.png --combine sum',
    'v2_A_orth': f'--init {C}/inits/adaptive_A.png --combine orthogonal',
}
print(TRAINER, COMMON, ARMS, sep='\\n')
"""

ARMS_CELL = """
# the three runs (each resumes from its checkpoint.pt if Colab stopped; finished runs are skipped)
for name, extra in ARMS.items():
    out = f'{RUNS}/{name}'
    if os.path.isfile(f'{out}/summary.json'):
        best = json.load(open(f'{out}/summary.json'))['best']
        print(name, 'finished already: best step', best['step'], 'gain under the defense',
              best['gain_over_grey'])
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
    summary[name] = {'best_step': best['step'], 'gain_over_grey': best['gain_over_grey'],
                     'gain_over_grey_plain': best.get('gain_over_grey_plain'),
                     'finder_found': best.get('finder_found'), 'schedule': s.get('schedule'),
                     'minutes': s.get('minutes')}
    print(name, summary[name])
json.dump(summary, open(f'{RUNS}/adaptive_v2_colab_summary.json', 'w'), indent=1)
open(f'{RUNS}/adaptive_v2_colab_done.txt', 'w').write('finished\\n')
print('ALL DONE. Scoring happens on the lab box (rule: AP docs/research/adaptive_v2_rule_2026-11-28.md); '
      'nothing else to do here.')
"""

# cell order matters: the lab-box pre-flight runs cells 3-7 by index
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
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "adaptive_v2_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

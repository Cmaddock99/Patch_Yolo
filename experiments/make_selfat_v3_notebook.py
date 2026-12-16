"""Write the selfat_v3 Colab notebook (a finder round against universal patches: a MAT meta-patch pool).

    python experiments/make_selfat_v3_notebook.py [OUT.ipynb]

Default output: experiments/selfat_v3_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/selfat_v3_rule_2026-12-01.md). Cells are kept separate (GPU check, paths, helpers,
setup, settings, runs, final check, summary) so a pre-flight on the lab box can run the real cells
against a simulated /content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Finder round v3 (`selfat_v3`): training the patch finder against universal patches

The patch finder spots adversarial patches so the defense can paint them out. On Nov 29 an attacker made four
universal patches that slip past today's finder (`selfat_v2`). This notebook retrains it two ways, under a rule
fixed before it started (AP `docs/research/selfat_v3_rule_2026-12-01.md`):

- **Run "ctl" (control):** today's training recipe for 3,000 more steps, starting from today's finder.
- **Run "uni" (pool):** the same, plus 16 universal attack patches that keep training against the finder
  alongside it (Meta Adversarial Training, Metzen et al. 2021).
- **Final check:** today's finder and both new picks, attacked per photo on practice photos that picking never
  used, with the stronger of two attacks.

The Nov 29 patches are never used here; the lab box scores the new finders against them afterwards.

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and approve
Google Drive. About 4 hours. If Colab disconnects, open it again later and Run all: every stage resumes where
it stopped.
"""

GPU = """
# the rule fixes the GPU (a T4) so both runs use the same math (A100/L4 default to TF32 convolutions)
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
IN = f'{BASE}/selfat_v3'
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
# inputs: training photos (patchsets_v2.tar), code + weights + patch pool (selfat_v3_inputs.tar),
# practice pack (selfat_v2's practice_pack_v1.tar), SAC's U-Net code at the commit the lab uses
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + "/selfat_v3_inputs.tar")} -C {C}')
if not os.path.isdir(f'{C}/practice_pack_v1'):
    run(f'tar -xf {q(BASE + "/selfat_v2/practice_pack_v1.tar")} -C {C}')
if not os.path.isdir(f'{C}/SegmentAndComplete'):
    run(f'git clone -q https://github.com/joellliu/SegmentAndComplete {C}/SegmentAndComplete')
run(f'git -C {C}/SegmentAndComplete checkout -q e00084d && '
    f'git -C {C}/SegmentAndComplete rev-parse --short HEAD')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'train_patch_finder.py': f'{C}/ybt/scripts/training/train_patch_finder.py',
    'patch_finder.py': f'{C}/ybt/scripts/training/patch_finder.py',
    'selfat_v2_hide_best.pth': f'{C}/weights/selfat_v2_hide_best.pth',
    'patch_pool_v1': f'{C}/patch_pool_v1',
    'practice_pack_v1': f'{C}/practice_pack_v1',
    'inria_train514_images': f'{C}/sets/inria/train514/images',
    'inria_train514_labels': f'{C}/sets/inria/train514/labels',
    'coco_person_train_images': f'{C}/sets/coco/person_train/images',
    'coco_person_train_labels': f'{C}/sets/coco/person_train/labels',
}
run(f'python {C}/colab_manifest.py verify {C}/MANIFEST.json '
    + ' '.join(f'--path {q(name + "=" + path)}' for name, path in WHERE.items()))
"""

SETTINGS = """
# ---- fixed by the rule (AP docs/research/selfat_v3_rule_2026-12-01.md): do not edit -------------
TRAINER = f'python {C}/ybt/scripts/training/train_patch_finder.py'
DATA = (f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
        f'--patches {C}/patch_pool_v1 --practice-pack {C}/practice_pack_v1 '
        f'--sac-root {C}/SegmentAndComplete --complete none --thresholds 0.3 0.5 0.7 0.9 '
        '--eval-variants clean r3_20k advcloak_v2_unseen grey')
TRAIN = (f'--init {C}/weights/selfat_v2_hide_best.pth --steps 3000 --batch 8 --crop 320 --seed 0 '
         '--eval-every 1000 --save-every 250 '
         '--adv-steps 50 --adv-step-size 0.01 --adv-frac 0.7 --adv-objective hide --adv-margin 1 '
         '--adv-eval-steps 50 --adv-eval-step-size 0.01 --adv-eval-variants r3_20k '
         '--adv-eval-per-set 50 --adv-eval-objectives hide --rank-patches r3_20k+pgd50_hide')
ARMS = {
    'selfat_v3_ctl': '',
    'selfat_v3_uni': ('--uni-pool 16 --uni-frac 0.5 --uni-steps 5 --uni-step-min 0.001 '
                      '--uni-step-max 0.005 --uni-beta 0.25 --uni-data-frac 1.0 --uni-size 300 '
                      '--uni-objective hide'),
}
FINAL = ('--eval-only --no-amp --adv-eval-steps 200 --adv-eval-step-size 0.01 '
         '--adv-eval-variants r3_20k --adv-eval-skip 50 --adv-eval-per-set 0 '
         '--adv-eval-objectives hide bce --adv-margin 1 --rank-patches r3_20k+pgd200_hide_bce')
FINAL_VARIANT = 'r3_20k+pgd200_hide_bce'
V2_THRESHOLD = 0.7  # selfat_v2_hide's pick: step 3000 at threshold 0.7
print(TRAINER, DATA, TRAIN, ARMS, FINAL, sep='\\n')
"""

ARMS_CELL = """
# the two training runs (each resumes from its last.pt, pool included, if Colab stopped)
for name, extra in ARMS.items():
    out = f'{RUNS}/{name}'
    if os.path.isfile(f'{out}/selection.json'):
        print(name, 'finished already: pick step',
              json.load(open(f'{out}/selection.json'))['best']['step'])
        continue
    os.makedirs(out, exist_ok=True)
    run(f'cp {C}/MANIFEST.json {q(out)}/MANIFEST.json')
    run(f'{TRAINER} {DATA} {TRAIN} {extra} --out {q(out)}', log=f'{out}/console.log')
"""

FINAL_CELL = """
# final check: today's finder and both new picks, attacked per photo on practice photos picking never
# used (after the first 50 per set), the stronger of the hide and bce attacks, 200 steps, full precision
FINAL_DIR = f'{RUNS}/selfat_v3_final'
CANDIDATES = {'selfat_v2_pick': f'{C}/weights/selfat_v2_hide_best.pth'}
CANDIDATES.update({f'{name}_pick': f'{RUNS}/{name}/best.pth' for name in ARMS})
for name, ckpt in CANDIDATES.items():
    out = f'{FINAL_DIR}/{name}'
    if os.path.isfile(f'{out}/selection.json'):
        print(name, 'checked already')
        continue
    os.makedirs(out, exist_ok=True)
    run(f'cp {C}/MANIFEST.json {q(out)}/MANIFEST.json')
    run(f'{TRAINER} {DATA} {FINAL} --init {q(ckpt)} --out {q(out)}', log=f'{out}/console.log')
"""

SUMMARY = """
def found_at(out, threshold, variant):
    record = [json.loads(line) for line in open(f'{out}/eval_log.jsonl') if line.strip()][-1]
    return {r['set']: r['found'] for r in record['results']['patched']
            if r['threshold'] == threshold and r['patch'] == variant}


summary = {}
for name in CANDIDATES:
    if name == 'selfat_v2_pick':
        threshold = V2_THRESHOLD
    else:
        threshold = json.load(open(f'{RUNS}/{name[:-5]}/selection.json'))['best']['threshold']
    summary[name] = {'threshold': threshold,
                     'final_check_found': found_at(f'{FINAL_DIR}/{name}', threshold, FINAL_VARIANT)}
    print(name, summary[name])
json.dump(summary, open(f'{FINAL_DIR}/summary.json', 'w'), indent=1)
open(f'{FINAL_DIR}/done.txt', 'w').write('finished\\n')
print('ALL DONE. The lab box scores the new finders next (rule: AP docs/research/'
      'selfat_v3_rule_2026-12-01.md); nothing else to do here.')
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
    ("code", FINAL_CELL),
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
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "selfat_v3_colab.ipynb"
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write the selfat_v2 Colab notebook (stronger self-adversarial training of the patch finder).

    python experiments/make_selfat_v2_notebook.py [OUT.ipynb]

Default output: experiments/selfat_v2_colab.ipynb next to this script; a copy goes to Drive
``Adversarial Patch Research/colab/``. The settings cell is fixed by the study's rule
(docs/research/selfat_v2_rule_2026-11-27.md). Cells are kept separate (paths, helpers, setup,
settings, runs, final check, summary) so a pre-flight on the lab box can run the real cells
against a simulated /content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

INTRO = """
# Self-adversarial finder training, round 2 (`selfat_v2`)

The patch finder spots adversarial patches so the defense can paint them out. On Nov 26 an attacker
learned to hide from it. Last night's CPU test (`selfat_v1`) showed that attacking the finder during
its own training makes it much harder to fool, but that test's training attack stopped working
after about 300 steps.

This notebook runs a stronger version on a T4 GPU, under a rule fixed before it started
(AP `docs/research/selfat_v2_rule_2026-11-27.md`):

- **Run "hide":** before each training step, the patches in the training crops get 50 attack steps
  that try to hide them from the finder (the evasion goal of the real attacker), then the finder
  learns from those crops. 30% of patched crops stay unattacked.
- **Run "bce":** the same, with SAC's original attack loss.
- **Final check:** last night's finder and the two new picks are attacked again per photo, on
  practice photos that picking never used, with the stronger of both attacks.

**How to run:** Runtime → Change runtime type → **T4 GPU** → Save, then Runtime → **Run all**, and
approve Google Drive. About 3–4 hours. If Colab disconnects or runs out of GPU time, open it again
later and Run all: every stage resumes where it stopped.
"""

GPU = "!nvidia-smi -L || echo 'NO GPU: Runtime > Change runtime type > T4 GPU'"

PATHS = """
from google.colab import drive
drive.mount('/content/drive')
C = '/content'
BASE = '/content/drive/MyDrive/Adversarial Patch Research/colab'
IN = f'{BASE}/selfat_v2'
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
# inputs: training photos (patchsets_v2.tar), code + weights + patch pool (selfat_v2_inputs.tar),
# practice pack (practice_pack_v1.tar), SAC's U-Net code at the commit the lab uses
if not os.path.isdir(f'{C}/sets/coco/person_val150'):
    os.makedirs(f'{C}/sets', exist_ok=True)
    run(f'tar -xf {q(BASE + "/patchsets_v2.tar")} -C {C}/sets')
if not os.path.isfile(f'{C}/MANIFEST.json'):
    run(f'tar -xf {q(IN + "/selfat_v2_inputs.tar")} -C {C}')
if not os.path.isdir(f'{C}/practice_pack_v1'):
    run(f'tar -xf {q(IN + "/practice_pack_v1.tar")} -C {C}')
if not os.path.isdir(f'{C}/SegmentAndComplete'):
    run(f'git clone -q https://github.com/joellliu/SegmentAndComplete {C}/SegmentAndComplete')
run(f'git -C {C}/SegmentAndComplete checkout -q e00084d && '
    f'git -C {C}/SegmentAndComplete rev-parse --short HEAD')
# every input must match the lab box's copy (MANIFEST.json, built on the NUC) before any GPU time
WHERE = {
    'train_patch_finder.py': f'{C}/ybt/scripts/training/train_patch_finder.py',
    'patch_finder.py': f'{C}/ybt/scripts/training/patch_finder.py',
    'sac_ft_v1_best.pth': f'{C}/weights/sac_ft_v1_best.pth',
    'selfat_v1_best.pth': f'{C}/weights/selfat_v1_best.pth',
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
# ---- fixed by the rule (AP docs/research/selfat_v2_rule_2026-11-27.md): do not edit -------------
TRAINER = f'python {C}/ybt/scripts/training/train_patch_finder.py'
DATA = (f'--train-set {C}/sets/inria/train514 --train-set {C}/sets/coco/person_train '
        f'--patches {C}/patch_pool_v1 --practice-pack {C}/practice_pack_v1 '
        f'--sac-root {C}/SegmentAndComplete --complete none --thresholds 0.3 0.5 0.7 0.9 '
        '--eval-variants clean r3_20k advcloak_v2_unseen grey')
TRAIN = (f'--init {C}/weights/sac_ft_v1_best.pth --steps 3000 --batch 8 --crop 320 --seed 0 '
         '--eval-every 1000 --save-every 250 '
         '--adv-steps 50 --adv-step-size 0.01 --adv-frac 0.7 --adv-margin 1 '
         '--adv-eval-steps 50 --adv-eval-step-size 0.01 --adv-eval-variants r3_20k '
         '--adv-eval-per-set 50 --adv-eval-objectives hide --rank-patches r3_20k+pgd50_hide')
ARMS = {'selfat_v2_hide': '--adv-objective hide', 'selfat_v2_bce': '--adv-objective bce'}
FINAL = ('--eval-only --no-amp --adv-eval-steps 100 --adv-eval-step-size 0.01 '
         '--adv-eval-variants r3_20k --adv-eval-skip 50 --adv-eval-per-set 0 '
         '--adv-eval-objectives hide bce --adv-margin 1 --rank-patches r3_20k+pgd100_hide_bce')
FINAL_VARIANT = 'r3_20k+pgd100_hide_bce'
V1_THRESHOLD = 0.5  # selfat_v1's pick: step 1500 at threshold 0.5
print(TRAINER, DATA, TRAIN, ARMS, FINAL, sep='\\n')
"""

ARMS_CELL = """
# the two training runs (each resumes from its last.pt if Colab stopped)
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
# final check: v1's pick and both new picks, attacked per photo on practice photos picking never
# used (after the first 50 per set), the stronger of the hide and bce attacks, full precision
FINAL_DIR = f'{RUNS}/selfat_v2_final'
CANDIDATES = {'selfat_v1_pick': f'{C}/weights/selfat_v1_best.pth'}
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
    if name == 'selfat_v1_pick':
        threshold = V1_THRESHOLD
    else:
        threshold = json.load(open(f'{RUNS}/{name[:-5]}/selection.json'))['best']['threshold']
    summary[name] = {'threshold': threshold,
                     'final_check_found': found_at(f'{FINAL_DIR}/{name}', threshold, FINAL_VARIANT)}
    print(name, summary[name])
json.dump(summary, open(f'{FINAL_DIR}/summary.json', 'w'), indent=1)
open(f'{FINAL_DIR}/done.txt', 'w').write('finished\\n')
print('ALL DONE. The verdict is computed on the lab box (rule: AP docs/research/'
      'selfat_v2_rule_2026-11-27.md); nothing else to do here.')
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
    out = (
        Path(args[0])
        if args
        else Path(__file__).resolve().parent / "selfat_v2_colab.ipynb"
    )
    out.write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

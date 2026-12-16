"""Tests for experiments/make_selfat_v3_notebook.py (the selfat_v3 Colab notebook)."""

from __future__ import annotations

import importlib.util
import os
import shlex
import sys
from pathlib import Path

import pytest

from experiments import make_selfat_v3_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "selfat_v3_rule_2026-12-01.md"
TRAINER = Path(
    os.environ.get(
        "YBT_TRAINER", Path.home() / "YOLO-Bad-Triangle" / "scripts" / "training" / "train_patch_finder.py"
    )
)


def settings() -> dict:
    ns: dict = {"C": "/content"}
    exec(mk.SETTINGS, ns)  # noqa: S102 (our own settings cell)
    return ns


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        compile(source, "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_arms_differ_only_by_the_meta_patch_pool() -> None:
    ns = settings()
    assert ns["ARMS"]["selfat_v3_ctl"] == ""
    flags = [w for w in shlex.split(ns["ARMS"]["selfat_v3_uni"]) if w.startswith("--")]
    assert flags and all(f.startswith("--uni-") for f in flags)
    assert "--uni" not in ns["TRAIN"] + ns["DATA"] + ns["FINAL"]


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    gpu = next(text for kind, text in mk.CELLS if kind == "code" and "nvidia-smi" in text)
    assert "T4" in gpu and "raise" in gpu


@pytest.mark.skipif(not TRAINER.is_file(), reason="YBT trainer not found (set YBT_TRAINER)")
def test_the_trainer_accepts_both_arms_and_the_final_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # Colab has no YBT package: the trainer falls back to a patch_finder.py on sys.path, as there
    monkeypatch.syspath_prepend(str(TRAINER.parents[2] / "src" / "lab" / "defenses"))
    spec = importlib.util.spec_from_file_location("train_patch_finder_v3", TRAINER)
    tpf = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "train_patch_finder_v3", tpf)  # dataclasses look the module up
    spec.loader.exec_module(tpf)
    ns = settings()
    for extra in ns["ARMS"].values():
        args = tpf.parse_args(shlex.split(f"{ns['DATA']} {ns['TRAIN']} {extra} --out o"))
        assert (args.steps, args.adv_steps, args.adv_objective, args.complete) == (3000, 50, "hide", "none")
    uni = tpf.parse_args(shlex.split(f"{ns['DATA']} {ns['TRAIN']} {ns['ARMS']['selfat_v3_uni']} --out o"))
    assert (uni.uni_pool, uni.uni_steps, uni.uni_frac, uni.uni_beta, uni.uni_size) == (16, 5, 0.5, 0.25, 300)
    assert (uni.uni_step_min, uni.uni_step_max, uni.uni_data_frac, uni.uni_pool_frac) == (0.001, 0.005, 1.0, 0.0)
    final = tpf.parse_args(shlex.split(f"{ns['DATA']} {ns['FINAL']} --init w.pth --out o"))
    assert final.eval_only and final.no_amp and final.adv_eval_steps == 200 and final.uni_pool == 0
    assert ns["FINAL_VARIANT"] == "r3_20k+pgd200_hide_bce" == final.rank_patches[0]

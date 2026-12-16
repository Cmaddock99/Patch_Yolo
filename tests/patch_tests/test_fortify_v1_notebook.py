"""Tests for experiments/make_fortify_v1_notebook.py (the fortify_v1 pilot Colab notebook)."""

from __future__ import annotations

import importlib.util
import os
import shlex
import sys
import types
from pathlib import Path

import pytest

from experiments import make_fortify_v1_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "fortify_v1_rule_2026-12-04.md"
YBT = Path(os.environ.get("YBT_ROOT", ROOT.parent / "YOLO-Bad-Triangle"))
TRAIN = YBT / "scripts" / "training" / "train_fortify.py"
COMMON = {"epochs": 15, "batch": 16, "nbs": 64, "imgsz": 640, "optimizer": "SGD", "lr0": 0.002, "lrf": 0.1,
          "warmup_epochs": 1.0, "close_mosaic": 3, "seed": 0, "workers": 2, "amp": 1, "log_every": 20}
POOL = {"pool_noise": 7, "pool_grey": 7, "patch_frac": 0.5, "inner_steps": 5, "step_min": 0.004, "step_max": 0.016,
        "beta": 0.25, "person_scale": 0.25, "min_patch_px": 16, "margin": -1.5, "patch_size": 300}


def cell_env(c: str = "/content", runs: str = "/content/drive/MyDrive/x/runs") -> dict:
    env: dict = {"C": c, "RUNS": runs, "BASE": "/content/drive/MyDrive/x", "IN": "/content/drive/MyDrive/x/fortify_v1"}
    exec(mk.HELPERS, env)  # noqa: S102 - our own cells, as the notebook runs them
    exec(mk.SETTINGS, env)  # noqa: S102
    return env


def parse_args():
    if not TRAIN.is_file():
        pytest.skip(f"YBT's train_fortify.py not found at {TRAIN} (set YBT_ROOT)")
    sys.path.insert(0, str(YBT / "src"))
    try:
        spec = importlib.util.spec_from_file_location("train_fortify", TRAIN)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(YBT / "src"))
    return module.parse_args


def args_of(env: dict, name: str) -> dict:
    return vars(parse_args()(shlex.split(f"{env['COMMON']} {env['ARMS'][name]} --name {name}")))


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_two_runs_are_the_rules_settings_and_differ_only_in_the_adversary() -> None:
    env = cell_env()
    assert list(env["ARMS"]) == ["fortify_v1_mat", "fortify_v1_ctl"]  # the patch-pool run goes first
    mat, ctl = args_of(env, "fortify_v1_mat"), args_of(env, "fortify_v1_ctl")
    assert {k for k in mat if mat[k] != ctl[k]} == {"adversary", "name", "pool_dir"}
    assert (mat["adversary"], ctl["adversary"]) == ("patch_pool", "none")
    assert {k: mat[k] for k in COMMON} == COMMON and {k: mat[k] for k in POOL} == POOL
    assert str(mat["pool_dir"]) == "/content/patch_pool_v1" and str(mat["data"]) == "/content/fortify_data/data.yaml"
    assert mat["model"] == "/content/weights/yolo26n.pt" and str(mat["out"]) == "/content/drive/MyDrive/x/runs"
    assert mat["device"] == "" and not mat["resume"]


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    assert "'T4' not in GPU_NAME" in mk.GPU and "raise" in mk.GPU


def test_the_runs_cell_trains_in_order_resumes_and_skips_finished_runs(tmp_path: Path) -> None:
    import torch

    env = cell_env(str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert [c.rsplit("--name ", 1)[1] for c in trains] == ["fortify_v1_mat", "fortify_v1_ctl"]
    assert all(f"cd {tmp_path} && {env['TRAINER']} {env['COMMON']} " in c for c in trains)
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips both
    assert calls == []
    mat = tmp_path / "runs" / "fortify_v1_mat"
    (mat / "done.txt").unlink()
    (mat / "weights").mkdir(parents=True)
    torch.save({"epoch": 4}, mat / "weights" / "last.pt")  # cut off after epoch 5
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert len(trains) == 1 and trains[0].endswith("--name fortify_v1_mat --resume")
    calls.clear()
    (mat / "done.txt").unlink()
    torch.save({"epoch": -1}, mat / "weights" / "last.pt")  # training ended before done.txt was written
    exec(mk.ARMS_CELL, env)  # noqa: S102
    assert not [c for c in calls if "train_fortify.py" in c] and (mat / "done.txt").is_file()


def test_the_input_check_pins_everything_the_runs_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.23"))
    env = cell_env(str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    where = env["WHERE"]
    mat = args_of(env, "fortify_v1_mat")
    read = {str(mat["data"]), str(mat["pool_dir"]), mat["model"], env["TRAINER"].split()[-1]}
    assert read <= set(where.values())
    for folder in ("images_train", "labels_train", "images_val", "labels_val"):
        assert where[folder].startswith(f"{tmp_path}/fortify_data/")
    assert {name for name in where if name.startswith("lab/")} == {
        "lab/__init__.py", "lab/fortify/__init__.py", "lab/fortify/adversary.py", "lab/fortify/head_logits.py",
        "lab/fortify/patches.py", "lab/fortify/trainer.py"}
    verify = next(c for c in calls if "colab_manifest.py verify" in c)
    assert all(shlex.quote(f"{name}={path}") in verify for name, path in where.items())
    assert calls.index(verify) > next(i for i, c in enumerate(calls) if "assemble" in c)  # check the rebuilt photos

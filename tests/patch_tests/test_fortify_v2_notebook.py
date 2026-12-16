"""Tests for experiments/make_fortify_v2_notebook.py (the fortify_v2 hardening-retry Colab notebook)."""

from __future__ import annotations

import importlib.util
import os
import shlex
import sys
import types
from pathlib import Path

import pytest

from experiments import make_fortify_v1_notebook as mk1
from experiments import make_fortify_v2_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "fortify_v2_rule_2026-12-09.md"
YBT = Path(os.environ.get("YBT_ROOT", ROOT.parent / "YOLO-Bad-Triangle"))
TRAIN = YBT / "scripts" / "training" / "train_fortify.py"
ORDER = ["fortify_v2_mat", "fortify_v2_on", "fortify_v2_ctl"]
COMMON = {"epochs": 15, "batch": 16, "nbs": 64, "imgsz": 640, "optimizer": "SGD", "lr0": 0.002, "lrf": 0.1,
          "warmup_epochs": 0.0, "loss_schedule": "final", "close_mosaic": 3, "seed": 0, "workers": 2, "amp": 1,
          "log_every": 20}
POOL = {"pool_noise": 7, "pool_grey": 7, "patch_frac": 0.5, "inner_steps": 5, "step_min": 0.004, "step_max": 0.016,
        "beta": 0.25, "person_scale": 0.25, "min_patch_px": 16, "margin": -1.5, "patch_size": 300}
BACKGROUND = {"bg_frac": 0.5, "bg_count": 2, "bg_min_px": 16, "bg_max_frac": 0.25}


def cell_env(module=mk, c: str = "/content", runs: str = "/content/drive/MyDrive/x/runs") -> dict:
    env: dict = {"C": c, "RUNS": runs, "BASE": "/content/drive/MyDrive/x", "IN": "/content/drive/MyDrive/x/fortify_v2"}
    exec(module.HELPERS, env)  # noqa: S102 - our own cells, as the notebook runs them
    exec(module.SETTINGS, env)  # noqa: S102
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


def differ(a: dict, b: dict) -> set:
    return {k for k in a if a[k] != b[k]}


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_three_runs_are_the_rules_settings_and_differ_only_where_planned() -> None:
    env = cell_env()
    assert list(env["ARMS"]) == ORDER  # the candidate first, the control last
    mat, on, ctl = (args_of(env, name) for name in ORDER)
    assert differ(mat, on) == {"bg_frac", "name"}  # background patches are the only difference
    assert differ(on, ctl) == {"adversary", "name", "pool_dir"}  # patches are the only difference
    assert (mat["adversary"], on["adversary"], ctl["adversary"]) == ("patch_pool", "patch_pool", "none")
    assert {k: mat[k] for k in BACKGROUND} == BACKGROUND and on["bg_frac"] == 0.0
    for run in (mat, on, ctl):
        assert {k: run[k] for k in COMMON} == COMMON
    assert {k: mat[k] for k in POOL} == POOL
    assert str(mat["pool_dir"]) == "/content/patch_pool_v1" and str(mat["data"]) == "/content/fortify_data/data.yaml"
    assert mat["model"] == "/content/weights/yolo26n.pt" and str(mat["out"]) == "/content/drive/MyDrive/x/runs"
    assert mat["device"] == "" and not mat["resume"]


def test_the_only_changes_from_the_pilot_are_the_planned_ones() -> None:
    """fix 1 (no warm-up, held loss) in every run; fix 2 (background patches) in the candidate only."""
    v1, v2 = cell_env(mk1), cell_env()
    pilot, pilot_ctl = args_of(v1, "fortify_v1_mat"), args_of(v1, "fortify_v1_ctl")
    mat, on, ctl = (args_of(v2, name) for name in ORDER)
    fix1 = {"warmup_epochs", "loss_schedule", "name"}
    assert (pilot["warmup_epochs"], pilot["loss_schedule"]) == (1.0, "default")
    assert differ(pilot, on) == fix1 and differ(pilot_ctl, ctl) == fix1
    assert differ(pilot, mat) == fix1 | {"bg_frac"}


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    assert "'T4' not in GPU_NAME" in mk.GPU and "raise" in mk.GPU


def test_the_runs_cell_trains_in_order_resumes_and_skips_finished_runs(tmp_path: Path) -> None:
    import torch

    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert [c.rsplit("--name ", 1)[1] for c in trains] == ORDER
    assert all(f"cd {tmp_path} && {env['TRAINER']} {env['COMMON']} " in c for c in trains)
    copies = [c for c in calls if c.startswith("cp ") and "MANIFEST.json" in c]
    assert len(copies) == 3 and all(calls.index(cp) + 1 == calls.index(t) for cp, t in zip(copies, trains))
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips all three
    assert calls == []
    on = tmp_path / "runs" / "fortify_v2_on"
    (on / "done.txt").unlink()
    (on / "weights").mkdir(parents=True)
    torch.save({"epoch": 4}, on / "weights" / "last.pt")  # cut off after epoch 5
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert len(trains) == 1 and trains[0].endswith("--name fortify_v2_on --resume")
    calls.clear()
    (on / "done.txt").unlink()
    torch.save({"epoch": -1}, on / "weights" / "last.pt")  # training ended before done.txt was written
    exec(mk.ARMS_CELL, env)  # noqa: S102
    assert not [c for c in calls if "train_fortify.py" in c] and (on / "done.txt").is_file()


def test_the_input_check_pins_everything_the_runs_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.23"))
    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    assert calls[0] == "pip install -q ultralytics==8.4.23"  # the version the lab scores with
    where = env["WHERE"]
    mat = args_of(env, "fortify_v2_mat")
    read = {str(mat["data"]), str(mat["pool_dir"]), mat["model"], env["TRAINER"].split()[-1]}
    assert read <= set(where.values())
    for folder in ("images_train", "labels_train", "images_val", "labels_val"):
        assert where[folder].startswith(f"{tmp_path}/fortify_data/")
    assert {name for name in where if name.startswith("lab/")} == {
        "lab/__init__.py", "lab/fortify/__init__.py", "lab/fortify/adversary.py", "lab/fortify/head_logits.py",
        "lab/fortify/patches.py", "lab/fortify/trainer.py"}
    assert any("fortify_v2_inputs.tar" in c for c in calls) and not any("fortify_v1" in c for c in calls)
    verify = next(c for c in calls if "colab_manifest.py verify" in c)
    assert all(shlex.quote(f"{name}={path}") in verify for name, path in where.items())
    assert calls.index(verify) > next(i for i, c in enumerate(calls) if "assemble" in c)  # check the rebuilt photos


def test_the_setup_cell_refuses_another_ultralytics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.41"))
    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    env["run"] = lambda cmd, log=None: None
    with pytest.raises(RuntimeError, match="8.4.41"):
        exec(mk.SETUP, env)  # noqa: S102


def test_the_summary_cell_names_this_study(tmp_path: Path) -> None:
    assert "fortify_v2_summary.json" in mk.SUMMARY and "fortify_v2_done.txt" in mk.SUMMARY
    assert "fortify_v1" not in mk.SUMMARY and "fortify_v1" not in mk.ARMS_CELL
    assert mk.PATHS.strip().endswith("RUNS = f'{BASE}/runs'") and "IN = f'{BASE}/fortify_v2'" in mk.PATHS

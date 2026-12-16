"""Tests for experiments/make_fortify_v3_notebook.py (the fortify_v3 hardening Colab notebook)."""

from __future__ import annotations

import importlib.util
import itertools
import os
import shlex
import sys
import types
from pathlib import Path

import pytest

from experiments import make_fortify_v2_notebook as mk2
from experiments import make_fortify_v3_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "fortify_v3_rule_2026-12-10.md"
YBT = Path(os.environ.get("YBT_ROOT", ROOT.parent / "YOLO-Bad-Triangle"))
TRAIN = YBT / "scripts" / "training" / "train_fortify.py"
ORDER = ["fortify_v3_lo", "fortify_v3_ctl", "fortify_v3_mid", "fortify_v3_half"]
COMMON = {"epochs": 15, "batch": 16, "nbs": 64, "imgsz": 640, "optimizer": "SGD", "lrf": 0.1,
          "warmup_epochs": 0.0, "loss_schedule": "final", "close_mosaic": 3, "seed": 0, "workers": 2, "amp": 1,
          "log_every": 20}
POOL = {"pool_noise": 7, "pool_grey": 7, "patch_frac": 0.5, "inner_steps": 5, "step_min": 0.004, "step_max": 0.016,
        "beta": 0.25, "person_scale": 0.25, "min_patch_px": 16, "margin": -1.5, "patch_size": 300}
BACKGROUND = {"bg_count": 2, "bg_min_px": 16, "bg_max_frac": 0.25}
LR0 = {"fortify_v3_lo": 0.0003, "fortify_v3_ctl": 0.0003, "fortify_v3_mid": 0.0008, "fortify_v3_half": 0.0003}
BG_FRAC = {"fortify_v3_lo": 1.0, "fortify_v3_ctl": 0.0, "fortify_v3_mid": 1.0, "fortify_v3_half": 0.5}


def cell_env(module=mk, c: str = "/content", runs: str = "/content/drive/MyDrive/x/runs") -> dict:
    env: dict = {"C": c, "RUNS": runs, "BASE": "/content/drive/MyDrive/x", "IN": "/content/drive/MyDrive/x/fortify_v3"}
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


def test_the_four_runs_are_the_rules_settings_and_differ_only_where_planned() -> None:
    env = cell_env()
    assert list(env["ARMS"]) == ORDER  # the candidate first, then its control, then the two report-only runs
    lo, ctl, mid, half = (args_of(env, name) for name in ORDER)
    assert differ(lo, mid) == {"lr0", "name"}  # the learning rate is the only difference
    assert differ(lo, half) == {"bg_frac", "name"}  # the share of photos with background patches is
    assert differ(lo, ctl) == {"adversary", "bg_frac", "name", "pool_dir"}  # patches are
    for name, run in zip(ORDER, (lo, ctl, mid, half)):
        assert run["lr0"] == LR0[name] and run["bg_frac"] == BG_FRAC[name]
        assert {k: run[k] for k in COMMON} == COMMON
        assert run["adversary"] == ("none" if name == "fortify_v3_ctl" else "patch_pool")
    for run in (lo, mid, half):
        assert {k: run[k] for k in BACKGROUND} == BACKGROUND and {k: run[k] for k in POOL} == POOL
    assert str(lo["pool_dir"]) == "/content/patch_pool_v1" and str(lo["data"]) == "/content/fortify_data/data.yaml"
    assert lo["model"] == "/content/weights/yolo26n.pt" and str(lo["out"]) == "/content/drive/MyDrive/x/runs"
    assert lo["device"] == "" and not lo["resume"]


def test_the_only_changes_from_v2_are_the_planned_ones() -> None:
    """A smaller learning rate in every run; background patches on every photo in lo and mid; nothing else."""
    v2, v3 = cell_env(mk2), cell_env()
    v2mat, v2ctl = args_of(v2, "fortify_v2_mat"), args_of(v2, "fortify_v2_ctl")
    lo, ctl, mid, half = (args_of(v3, name) for name in ORDER)
    assert (v2mat["lr0"], v2mat["bg_frac"], v2ctl["lr0"]) == (0.002, 0.5, 0.002)
    assert differ(v2mat, half) == {"lr0", "name"} and differ(v2ctl, ctl) == {"lr0", "name"}
    assert differ(v2mat, lo) == {"lr0", "bg_frac", "name"} and differ(v2mat, mid) == {"lr0", "bg_frac", "name"}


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
    assert len(copies) == 4 and all(calls.index(cp) + 1 == calls.index(t) for cp, t in zip(copies, trains))
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips all four
    assert calls == []
    mid = tmp_path / "runs" / "fortify_v3_mid"
    (mid / "done.txt").unlink()
    (mid / "weights").mkdir(parents=True)
    torch.save({"epoch": 4}, mid / "weights" / "last.pt")  # cut off after epoch 5
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert len(trains) == 1 and trains[0].endswith("--name fortify_v3_mid --resume")
    calls.clear()
    (mid / "done.txt").unlink()
    torch.save({"epoch": -1}, mid / "weights" / "last.pt")  # training ended before done.txt was written
    exec(mk.ARMS_CELL, env)  # noqa: S102
    assert not [c for c in calls if "train_fortify.py" in c] and (mid / "done.txt").is_file()


def test_the_output_helper_thins_progress_bars_on_screen_but_logs_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    bars = [f"  1/15  4.8G  1.6  2.0  {i}%  ━━━──── {i}/162\n" for i in range(1, 100)]
    lines = ["Epoch GPU_mem box_loss\n", *bars, "  1/15  4.8G  1.6  2.0  100%  ━━━━━━━ 162/162\n",
             "libpng warning: iCCP: known incorrect sRGB profile\n", "epoch 1 done\n"]

    class FakeProc:
        def __init__(self, *args, **kwargs) -> None:
            self.stdout = iter(lines)
            self.returncode = 0

        def wait(self) -> None:
            pass

    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    clock = itertools.count()  # one second per call
    env["subprocess"] = types.SimpleNamespace(Popen=FakeProc, PIPE=-1, STDOUT=-2)
    env["time"] = types.SimpleNamespace(time=lambda: float(next(clock)))
    log = tmp_path / "console.log"
    env["run"]("train", log=str(log))
    shown = capsys.readouterr().out.splitlines()
    assert log.read_text(encoding="utf-8").splitlines() == [line.rstrip("\n") for line in lines if "libpng" not in line]
    shown_bars = [line for line in shown if "━" in line and "100%" not in line]
    assert 1 <= len(shown_bars) <= 5 and shown_bars[0] == bars[0].rstrip("\n")  # the first one, then ~1 per 30 s
    assert any("100%" in line for line in shown) and "epoch 1 done" in shown and "Epoch GPU_mem box_loss" in shown
    assert not any("libpng" in line for line in shown)


def test_the_input_check_pins_everything_the_runs_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.23"))
    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    assert calls[0] == "pip install -q ultralytics==8.4.23"  # the version the lab scores with
    where = env["WHERE"]
    lo = args_of(env, "fortify_v3_lo")
    read = {str(lo["data"]), str(lo["pool_dir"]), lo["model"], env["TRAINER"].split()[-1]}
    assert read <= set(where.values())
    for folder in ("images_train", "labels_train", "images_val", "labels_val"):
        assert where[folder].startswith(f"{tmp_path}/fortify_data/")
    assert {name for name in where if name.startswith("lab/")} == {
        "lab/__init__.py", "lab/fortify/__init__.py", "lab/fortify/adversary.py", "lab/fortify/head_logits.py",
        "lab/fortify/patches.py", "lab/fortify/trainer.py"}
    assert any("fortify_v3_inputs.tar" in c for c in calls) and not any("fortify_v2" in c for c in calls)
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
    assert "fortify_v3_summary.json" in mk.SUMMARY and "fortify_v3_done.txt" in mk.SUMMARY
    assert "fortify_v2" not in mk.SUMMARY and "fortify_v2" not in mk.ARMS_CELL
    assert mk.PATHS.strip().endswith("RUNS = f'{BASE}/runs'") and "IN = f'{BASE}/fortify_v3'" in mk.PATHS

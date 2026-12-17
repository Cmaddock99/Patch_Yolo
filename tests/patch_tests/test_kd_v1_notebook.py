"""Tests for experiments/make_kd_v1_notebook.py (the kd_v1 distillation-hardening Colab notebook)."""

from __future__ import annotations

import importlib.util
import itertools
import os
import shlex
import sys
import types
from pathlib import Path

import pytest

from experiments import make_fortify_v3_notebook as mk3
from experiments import make_kd_v1_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "kd_v1_rule_2026-12-16.md"
YBT = Path(os.environ.get("YBT_ROOT", ROOT.parent / "YOLO-Bad-Triangle"))
TRAIN = YBT / "scripts" / "training" / "train_fortify.py"
ORDER = ["kd_v1_w10", "kd_v1_w30"]
FEAT = {"kd_v1_w10": 10.0, "kd_v1_w30": 30.0}
KD_KEYS = {"distill_feat", "distill_logit", "distill_teacher", "distill_bn"}


def cell_env(
    module=mk, c: str = "/content", runs: str = "/content/drive/MyDrive/x/runs"
) -> dict:
    env: dict = {
        "C": c,
        "RUNS": runs,
        "BASE": "/content/drive/MyDrive/x",
        "IN": "/content/drive/MyDrive/x/kd_v1",
    }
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
    if not hasattr(module, "NEWER_SETTINGS"):
        pytest.skip(f"{TRAIN} has no distillation options (YBT older than fortify-kd)")
    return module.parse_args


def args_of(env: dict, name: str) -> dict:
    return vars(
        parse_args()(shlex.split(f"{env['COMMON']} {env['ARMS'][name]} --name {name}"))
    )


def differ(a: dict, b: dict) -> set:
    return {k for k in a if a[k] != b[k]}


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    if not RULE.is_file():
        pytest.skip("the rule isn't committed yet")
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_two_runs_are_fortify_v3_lo_plus_the_distillation_and_nothing_else() -> (
    None
):
    env, v3 = cell_env(), cell_env(mk3)
    assert list(env["ARMS"]) == ORDER
    lo = args_of(v3, "fortify_v3_lo")
    w10, w30 = (args_of(env, name) for name in ORDER)
    assert differ(w10, w30) == {"distill_feat", "name"}
    for name, run in zip(ORDER, (w10, w30)):
        # --distill-logit 0 and --distill-bn batch are written out but equal the defaults
        assert differ(lo, run) == {"distill_feat", "distill_teacher", "name"}, differ(
            lo, run
        )
        assert KD_KEYS <= set(run)
        assert run["distill_feat"] == FEAT[name] and run["distill_logit"] == 0.0
        assert (
            run["distill_bn"] == "batch"
            and run["distill_teacher"] == "/content/weights/yolo26n.pt"
        )
        assert (
            run["distill_teacher"] == run["model"]
        )  # the teacher is the starting model
    assert env["COMMON"] == v3["COMMON"]


def test_the_trainer_runs_with_a_fixed_hash_seed_and_is_otherwise_v3s() -> None:
    env, v3 = cell_env(), cell_env(mk3)
    assert "PYTHONHASHSEED=0 " in env["TRAINER"]
    assert env["TRAINER"].replace("PYTHONHASHSEED=0 ", "") == v3["TRAINER"]


def test_only_the_planned_cells_differ_from_fortify_v3() -> None:
    same = ("GPU", "HELPERS")
    for name in same:
        assert getattr(mk, name) == getattr(mk3, name), name
    assert mk.PATHS == mk3.PATHS.replace("{BASE}/fortify_v3", "{BASE}/kd_v1")
    assert mk.ARMS_CELL == mk3.ARMS_CELL.replace(
        "the four fine-tunes", "the two fine-tunes"
    )
    setup = mk3.SETUP.replace("fortify_v3_inputs.tar", "kd_v1_inputs.tar").replace(
        "    'lab/fortify/adversary.py': f'{C}/ybt/src/lab/fortify/adversary.py',\n",
        "    'lab/fortify/adversary.py': f'{C}/ybt/src/lab/fortify/adversary.py',\n"
        "    'lab/fortify/distill.py': f'{C}/ybt/src/lab/fortify/distill.py',\n",
    )
    assert mk.SETUP == setup
    assert [kind for kind, _ in mk.CELLS] == [kind for kind, _ in mk3.CELLS]


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    assert "'T4' not in GPU_NAME" in mk.GPU and "raise" in mk.GPU


def test_the_runs_cell_trains_in_order_resumes_and_skips_finished_runs(
    tmp_path: Path,
) -> None:
    import torch

    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert [c.rsplit("--name ", 1)[1] for c in trains] == ORDER
    assert all(
        f"cd {tmp_path} && {env['TRAINER']} {env['COMMON']} " in c for c in trains
    )
    copies = [c for c in calls if c.startswith("cp ") and "MANIFEST.json" in c]
    assert len(copies) == 2 and all(
        calls.index(cp) + 1 == calls.index(t) for cp, t in zip(copies, trains)
    )
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips both
    assert calls == []
    w30 = tmp_path / "runs" / "kd_v1_w30"
    (w30 / "done.txt").unlink()
    (w30 / "weights").mkdir(parents=True)
    torch.save({"epoch": 4}, w30 / "weights" / "last.pt")
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert len(trains) == 1 and trains[0].endswith("--name kd_v1_w30 --resume")


def test_the_output_helper_thins_progress_bars_on_screen_but_logs_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    bars = [f"  1/15  4.8G  1.6  2.0  {i}%  ━━━──── {i}/162\n" for i in range(1, 100)]
    lines = [
        "Epoch GPU_mem box_loss\n",
        *bars,
        "  1/15  4.8G  1.6  2.0  100%  ━━━━━━━ 162/162\n",
        "epoch 1 done\n",
    ]

    class FakeProc:
        def __init__(self, *args, **kwargs) -> None:
            self.stdout = iter(lines)
            self.returncode = 0

        def wait(self) -> None:
            pass

    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    clock = itertools.count()
    env["subprocess"] = types.SimpleNamespace(Popen=FakeProc, PIPE=-1, STDOUT=-2)
    env["time"] = types.SimpleNamespace(time=lambda: float(next(clock)))
    log = tmp_path / "console.log"
    env["run"]("train", log=str(log))
    shown = capsys.readouterr().out.splitlines()
    assert log.read_text(encoding="utf-8").splitlines() == [
        line.rstrip("\n") for line in lines
    ]
    assert 1 <= len([s for s in shown if "━" in s and "100%" not in s]) <= 5


def test_the_input_check_pins_everything_the_runs_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.4.23")
    )
    env = cell_env(mk, str(tmp_path), str(tmp_path / "runs"))
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.SETUP, env)  # noqa: S102
    assert calls[0] == "pip install -q ultralytics==8.4.23"
    where = env["WHERE"]
    w10 = args_of(env, "kd_v1_w10")
    read = {
        str(w10["data"]),
        str(w10["pool_dir"]),
        w10["model"],
        w10["distill_teacher"],
        env["TRAINER"].split()[-1],
    }
    assert read <= set(where.values())
    assert {name for name in where if name.startswith("lab/")} == {
        "lab/__init__.py", "lab/fortify/__init__.py", "lab/fortify/adversary.py", "lab/fortify/distill.py",
        "lab/fortify/head_logits.py", "lab/fortify/patches.py", "lab/fortify/trainer.py"}  # fmt: skip
    assert any("kd_v1_inputs.tar" in c for c in calls) and not any(
        "fortify_v3" in c for c in calls
    )
    verify = next(c for c in calls if "colab_manifest.py verify" in c)
    assert all(shlex.quote(f"{name}={path}") in verify for name, path in where.items())


def test_the_summary_cell_names_this_study_and_keeps_the_distillation_lines() -> None:
    assert "kd_v1_summary.json" in mk.SUMMARY and "kd_v1_done.txt" in mk.SUMMARY
    assert "fortify_v3" not in mk.SUMMARY and "fortify_v3" not in mk.ARMS_CELL
    assert (
        "'kd_first'" in mk.SUMMARY
        and "'kd_last'" in mk.SUMMARY
        and "'distill'" in mk.SUMMARY
    )
    assert (
        mk.PATHS.strip().endswith("RUNS = f'{BASE}/runs'")
        and "IN = f'{BASE}/kd_v1'" in mk.PATHS
    )

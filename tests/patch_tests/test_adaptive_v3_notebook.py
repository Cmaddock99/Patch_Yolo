"""Tests for experiments/make_adaptive_v3_notebook.py (the adaptive_v3 Colab notebook)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from experiments import make_adaptive_v2_notebook as v2
from experiments import make_adaptive_v3_notebook as mk
from experiments.universal_patch import parse_args

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "adaptive_v3_rule_2026-12-03.md"
CHANGED = {"steps": 16000, "lr_decays": 3, "min_steps": 6000, "save_val_patches": True}  # the rule's only changes


def cell_env(module, c: str = "/content") -> dict:
    env: dict = {"C": c}
    exec(module.SETTINGS, env)  # noqa: S102 - our own settings cell, as the notebook runs it
    return env


def args_of(env: dict, name: str) -> dict:
    return vars(parse_args(shlex.split(f"{env['COMMON']} {env['ARMS'][name]} --output-dir x --run-name {name}")))


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        compile(source, "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_continued_runs_are_adaptive_v2s_commands_with_only_the_rules_changes() -> None:
    old, new = cell_env(v2), cell_env(mk)
    assert list(new["ARMS"]) == ["v3_A_orth", "v3_R_orth"]
    assert new["CONTINUES"] == {"v3_A_orth": "v2_A_orth"}
    for name, source in new["CONTINUES"].items():
        a, b = args_of(old, source), args_of(new, name)
        assert {k for k in a if a[k] != b[k]} == set(CHANGED) | {"run_name"}
        assert {k: b[k] for k in CHANGED} == CHANGED
        assert (b["defense"], b["finder_threshold"], b["finder_complete"], b["defend_workers"]) == ("finder", 0.7,
                                                                                                    "none", 0)


def test_the_fresh_run_is_the_orthogonal_recipe_from_r3_20k() -> None:
    env = cell_env(mk)
    a, b = args_of(env, "v3_A_orth"), args_of(env, "v3_R_orth")
    assert {k for k in a if a[k] != b[k]} == {"init", "run_name"}
    assert b["init"].endswith("/inits/r3_20k.png") and b["combine"] == "orthogonal"


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    gpu = next(text for kind, text in mk.CELLS if kind == "code" and "nvidia-smi" in text)
    assert "'T4' not in GPU_NAME" in gpu and "raise" in gpu


def helpers(tmp_path: Path) -> dict:
    env: dict = {"C": str(tmp_path)}
    exec(mk.HELPERS, env)  # noqa: S102
    (tmp_path / "inits").mkdir(exist_ok=True)
    for source in ("v2_A_orth",):
        (tmp_path / "inits" / f"{source}_checkpoint.pt").write_bytes(f"{source} state".encode())
        (tmp_path / "inits" / f"{source}_patch_best.png").write_bytes(f"{source} best".encode())
    return env


def test_start_state_copies_v2s_state_once_and_never_over_a_runs_own_checkpoint(tmp_path: Path) -> None:
    env = helpers(tmp_path)
    out = tmp_path / "runs" / "v3_A_orth"
    assert env["start_state"](str(out), "v2_A_orth") is True
    assert (out / "checkpoint.pt").read_bytes() == b"v2_A_orth state"
    assert (out / "patch_best.png").read_bytes() == b"v2_A_orth best"
    (out / "checkpoint.pt").write_bytes(b"own progress")  # the run trained on: a later Run all resumes it
    assert env["start_state"](str(out), "v2_A_orth") is False
    assert (out / "checkpoint.pt").read_bytes() == b"own progress"


def test_the_runs_cell_runs_each_unfinished_arm_in_order_with_the_defense_workers(tmp_path: Path) -> None:
    env = helpers(tmp_path)
    env.update(cell_env(mk, str(tmp_path)))
    runs = tmp_path / "runs"
    calls: list[str] = []
    env.update(RUNS=str(runs), run=lambda cmd, log=None: calls.append(cmd))
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "universal_patch.py" in c]
    assert [c.rsplit("--run-name ", 1)[1] for c in trains] == ["v3_A_orth", "v3_R_orth"]
    for c in trains:
        assert f"--defend-workers {env['WORKERS']} --output-dir {runs}" in c
    assert (runs / "v3_A_orth" / "checkpoint.pt").read_bytes() == b"v2_A_orth state"  # continued from v2
    assert not (runs / "v3_R_orth" / "checkpoint.pt").exists()  # fresh
    (runs / "v3_A_orth" / "summary.json").write_text(json.dumps({"best": {"step": 7000, "gain_over_grey": 0.3}}))
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips the finished run
    assert [c.rsplit("--run-name ", 1)[1] for c in calls if "universal_patch.py" in c] == ["v3_R_orth"]


def test_the_input_check_pins_exactly_the_starting_points_the_runs_use(tmp_path: Path) -> None:
    env = helpers(tmp_path)
    env.update(cell_env(mk, str(tmp_path)))
    env.update(BASE=str(tmp_path / "drive"), IN=str(tmp_path / "drive" / "adaptive_v3"), run=lambda cmd, log=None: None)
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    pinned = {path for path in env["WHERE"].values() if "/inits/" in path}
    used = {args_of(env, name)["init"] for name in env["ARMS"]}
    used |= {f"{tmp_path}/inits/{s}_{f}" for s in env["CONTINUES"].values() for f in ("checkpoint.pt", "patch_best.png")}
    assert pinned == used

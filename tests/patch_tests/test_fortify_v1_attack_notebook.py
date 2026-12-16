"""Tests for experiments/make_fortify_v1_attack_notebook.py (the fortify_v1_attack Colab notebook)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from experiments import make_adaptive_v3_notebook as v3
from experiments import make_fortify_v1_attack_notebook as mk
from experiments.universal_patch import parse_args

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "fortify_v1_attack_rule_2026-12-08.md"
# what this study changes from adaptive_v3's recipe (besides dropping the finder): the target weights, the
# metric the checks score, keep and stop on, the step cap; --resume and the starts are per-arm/as before
CHANGED = {"weights", "val_metric", "val_pipeline", "val_root", "val_workdir", "steps", "init", "run_name"}
DEFENSE = {"defense", "finder_module", "sac_root", "finder_ckpt", "finder_threshold", "finder_complete", "finder_dilate",
           "finder_min_area", "finder_max_area_frac", "finder_close", "inpaint_radius", "evade_weight", "evade_margin",
           "combine", "defend_workers"}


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
        compile("".join(cell["source"]), "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_both_runs_attack_the_hardened_weights_scored_by_the_labs_ap50() -> None:
    env = cell_env(mk)
    assert list(env["ARMS"]) == ["fa1_r3", "fa1_tcega"]
    for name in env["ARMS"]:
        a = args_of(env, name)
        assert str(a["weights"]).endswith("/weights/fortify_v1_mat_last.pt")
        assert (a["val_metric"], a["defense"], a["steps"], a["resume"]) == ("ap50", "none", 20000, True)
        assert str(a["val_pipeline"]).endswith("/val_pipeline_practice.json") and str(a["val_root"]) == "/content/sets"
        assert str(a["val_workdir"]) == "/content/valtmp"
        assert (a["plateau_patience"], a["plateau_min_delta"], a["lr_decays"], a["min_steps"]) == (3, 0.005, 3, 6000)


def test_the_recipe_is_adaptive_v3s_without_the_finder() -> None:
    old, new = cell_env(v3), cell_env(mk)
    a, b = args_of(old, "v3_R_orth"), args_of(new, "fa1_r3")
    differ = {k for k in a if a[k] != b[k]}
    assert differ <= CHANGED | DEFENSE, differ - CHANGED - DEFENSE
    assert {k for k in differ if k in CHANGED} == {"weights", "val_metric", "val_pipeline", "val_root", "val_workdir",
                                                    "steps", "run_name"}
    assert a["init"] == b["init"]  # fa1_r3 starts where v3_R_orth started: r3_20k


def test_the_runs_differ_only_in_their_start() -> None:
    env = cell_env(mk)
    a, b = args_of(env, "fa1_r3"), args_of(env, "fa1_tcega")
    assert {k for k in a if a[k] != b[k]} == {"init", "run_name"}
    assert a["init"].endswith("/inits/r3_20k.png") and b["init"].endswith("/inits/tcega_yolov5.png")


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    gpu = next(text for kind, text in mk.CELLS if kind == "code" and "nvidia-smi" in text)
    assert "'T4' not in GPU_NAME" in gpu and "raise" in gpu


def test_setup_pins_the_ultralytics_version_the_lab_scores_with() -> None:
    assert "if have != '8.4.23':" in mk.SETUP and "pip install -q ultralytics==8.4.23" in mk.SETUP


def setup_env(tmp_path: Path) -> dict:
    env: dict = {"C": str(tmp_path)}
    exec(mk.HELPERS, env)  # noqa: S102
    env.update(cell_env(mk, str(tmp_path)))
    env.update(BASE=str(tmp_path / "drive"), IN=str(tmp_path / "drive" / "fortify_v1_attack"), RUNS=str(tmp_path / "runs"))
    return env


def test_the_runs_cell_runs_each_unfinished_arm_in_order_and_skips_a_finished_one(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "universal_patch.py" in c]
    assert [c.rsplit("--run-name ", 1)[1] for c in trains] == ["fa1_r3", "fa1_tcega"]
    assert all(f"--output-dir {tmp_path / 'runs'}" in c for c in trains)
    assert [c for c in calls if c.startswith("cp ")] == [f"cp {tmp_path}/MANIFEST.json {tmp_path / 'runs' / n}/MANIFEST.json"
                                                         for n in ("fa1_r3", "fa1_tcega")]
    (tmp_path / "runs" / "fa1_r3" / "summary.json").write_text(json.dumps({"best": {"step": 7000, "damage_mean": 0.2}}))
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips the finished run
    assert [c.rsplit("--run-name ", 1)[1] for c in calls if "universal_patch.py" in c] == ["fa1_tcega"]


def test_the_input_check_pins_every_file_the_runs_read(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    env["run"] = lambda cmd, log=None: None
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    pinned = set(env["WHERE"].values())
    used = set()
    for name in env["ARMS"]:
        a = args_of(env, name)
        used |= {str(a["weights"]), a["init"], str(a["val_pipeline"])}
        used |= {f"{folder}/{part}" for folder in map(str, a["train_set"] + a["val_set"]) for part in ("images", "labels")}
    used |= {f"{tmp_path}/universal_patch.py", f"{tmp_path}/val_pipeline.py"}
    assert pinned == used, (pinned ^ used)

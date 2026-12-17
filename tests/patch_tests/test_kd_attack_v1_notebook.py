"""Tests for experiments/make_kd_attack_v1_notebook.py (the kd_attack_v1 Colab notebook)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest

from experiments import make_blend_attack_v1_notebook as ba1
from experiments import make_fortify_v1_attack_notebook as fa1
from experiments import make_kd_attack_v1_notebook as mk
from experiments.universal_patch import parse_args

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "kd_attack_v1_rule_2026-12-17.md"
GRADIENT = ("ka1_r3", "ka1_tcega", "ka1_rand")
RS = {"optimizer": "rs", "rs_alpha_init": 0.3, "rs_batch": 30, "rs_resample": 2000, "lr_decays": 0}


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


def test_every_run_attacks_w30_b80_scored_by_the_labs_ap50() -> None:
    env = cell_env(mk)
    assert list(env["ARMS"]) == ["ka1_r3", "ka1_tcega", "ka1_rs", "ka1_rand"]
    for name in env["ARMS"]:
        a = args_of(env, name)
        assert str(a["weights"]).endswith("/weights/w30_b80.pt")
        assert (a["val_metric"], a["defense"], a["steps"], a["resume"], a["seed"]) == ("ap50", "none", 20000, True, 0)
        assert str(a["val_pipeline"]).endswith("/val_pipeline_practice.json") and str(a["val_root"]) == "/content/sets"
        assert str(a["val_workdir"]) == "/content/valtmp" and a["save_val_patches"]
        assert (a["plateau_patience"], a["plateau_min_delta"], a["min_steps"], a["val_every"]) == (3, 0.005, 6000, 500)
        assert a["lr_decays"] == (0 if name == "ka1_rs" else 3)


def test_the_recipe_is_fortify_v1_attacks_aimed_at_w30_b80() -> None:
    old, new = cell_env(fa1), cell_env(mk)
    a, b = args_of(old, "fa1_r3"), args_of(new, "ka1_r3")
    assert {k for k in a if a[k] != b[k]} == {"weights", "run_name"}  # blend_attack_v1's probe P1 kept -1.5
    assert a["init"] == b["init"] and b["hinge_margin"] == -1.5  # ka1_r3 starts where fa1_r3 did: r3_20k


def test_every_run_is_blend_attack_v1s_with_only_the_weights_changed() -> None:
    old, new = cell_env(ba1), cell_env(mk)
    assert [n.replace("ba1_", "ka1_") for n in old["ARMS"]] == list(new["ARMS"])
    for name in old["ARMS"]:
        a, b = args_of(old, name), args_of(new, name.replace("ba1_", "ka1_"))
        assert {k for k in a if a[k] != b[k]} == {"weights", "run_name"}, name
        assert str(a["weights"]).endswith("/weights/b40.pt") and str(b["weights"]).endswith("/weights/w30_b80.pt")


def test_the_trainer_runs_with_a_fixed_hash_seed() -> None:
    # kd_v1 found patch-pool fortify runs repeat only with PYTHONHASHSEED fixed; set it here too (costs nothing)
    env = cell_env(mk)
    assert env["TRAINER"] == "cd /content && PYTHONHASHSEED=0 python /content/universal_patch.py"
    assert env["TRAINER"].replace("PYTHONHASHSEED=0 ", "") == cell_env(ba1)["TRAINER"]


def test_the_gradient_runs_differ_only_in_their_start() -> None:
    env = cell_env(mk)
    a = args_of(env, "ka1_r3")
    for name in ("ka1_tcega", "ka1_rand"):
        b = args_of(env, name)
        assert {k for k in a if a[k] != b[k]} == {"init", "run_name"}, name
    assert a["optimizer"] == "adam" and a["init"].endswith("/inits/r3_20k.png")
    assert args_of(env, "ka1_tcega")["init"].endswith("/inits/tcega_yolov5.png")
    assert args_of(env, "ka1_rand")["init"] == "random"


def test_the_random_search_run_starts_where_ka1_r3_does_and_follows_sparse_rs() -> None:
    env = cell_env(mk)
    a, b = args_of(env, "ka1_r3"), args_of(env, "ka1_rs")
    assert {k for k in a if a[k] != b[k]} == {"optimizer", "lr_decays", "run_name"}
    assert {k: b[k] for k in RS} == RS and b["init"] == a["init"]
    # passed explicitly, so a change of the trainer's defaults can't change this run
    for flag in ("--optimizer rs ", "--rs-alpha-init 0.3 ", "--rs-batch 30 ", "--rs-resample 2000 ", "--lr-decays 0"):
        assert flag in env["ARMS"]["ka1_rs"], flag
    assert b["rs_resample"] * 10 == b["steps"]  # Sparse-RS resamples its training batch every tenth of the budget


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    gpu = next(text for kind, text in mk.CELLS if kind == "code" and "nvidia-smi" in text)
    assert "'T4' not in GPU_NAME" in gpu and "raise" in gpu


def test_setup_pins_the_ultralytics_version_the_lab_scores_with() -> None:
    assert "if have != '8.4.23':" in mk.SETUP and "pip install -q ultralytics==8.4.23" in mk.SETUP


def setup_env(tmp_path: Path) -> dict:
    env: dict = {"C": str(tmp_path)}
    exec(mk.HELPERS, env)  # noqa: S102
    env.update(cell_env(mk, str(tmp_path)))
    env.update(BASE=str(tmp_path / "drive"), IN=str(tmp_path / "drive" / "kd_attack_v1"), RUNS=str(tmp_path / "runs"))
    return env


def test_the_runs_cell_runs_each_unfinished_arm_in_order_and_skips_a_finished_one(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.ARMS_CELL, env)  # noqa: S102
    trains = [c for c in calls if "universal_patch.py" in c]
    assert [c.rsplit("--run-name ", 1)[1] for c in trains] == ["ka1_r3", "ka1_tcega", "ka1_rs", "ka1_rand"]
    assert all(f"--output-dir {tmp_path / 'runs'}" in c for c in trains)
    assert [c for c in calls if c.startswith("cp ")] == [f"cp {tmp_path}/MANIFEST.json {tmp_path / 'runs' / n}/MANIFEST.json"
                                                         for n in ("ka1_r3", "ka1_tcega", "ka1_rs", "ka1_rand")]
    (tmp_path / "runs" / "ka1_r3" / "summary.json").write_text(json.dumps({"best": {"step": 7000, "damage_mean": 0.2}}))
    calls.clear()
    exec(mk.ARMS_CELL, env)  # noqa: S102 - a later Run all skips the finished run
    assert [c.rsplit("--run-name ", 1)[1] for c in calls if "universal_patch.py" in c] == ["ka1_tcega", "ka1_rs", "ka1_rand"]


def test_the_output_helper_thins_step_lines_on_screen_but_logs_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env: dict = {}
    exec(mk.HELPERS, env)  # noqa: S102
    lines = [f"step {k}/20000 det 2.5 tv 0.1 0.34s/step" for k in range(10, 400, 10)]
    lines += ["step 500 val {'ap50': 1}", "step 500 plateau: learning rate cut to 0.001", "resumed at step 100",
              "libpng warning: iCCP: known incorrect sRGB profile", "DONE best {}"]
    script = tmp_path / "emit.py"
    script.write_text("import sys\nfor line in sys.stdin.read().splitlines():\n    print(line)\n")
    data = tmp_path / "lines.txt"
    data.write_text("\n".join(lines) + "\n")
    log = tmp_path / "console.log"
    env["run"](f"{sys.executable} {script} < {data}", log=str(log))
    shown = capsys.readouterr().out
    assert shown.count("/20000 det") == 1  # the first step line; the rest come within the minute
    for keep in ("step 500 val", "plateau: learning rate cut", "resumed at step 100", "DONE best"):
        assert keep in shown
    assert "libpng" not in shown
    logged = log.read_text().splitlines()
    assert logged == [ln for ln in lines if "libpng" not in ln]  # every other line, in order
    assert env["is_step_line"]("step 120/20000 det 2.5") and not env["is_step_line"]("step 500 val {}")


def test_a_failed_command_stops_the_notebook(tmp_path: Path) -> None:
    env: dict = {}
    exec(mk.HELPERS, env)  # noqa: S102
    with pytest.raises(RuntimeError, match="exit code 3"):
        env["run"]("exit 3", log=str(tmp_path / "x.log"))


def test_the_input_check_pins_every_file_the_runs_read(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    env["run"] = lambda cmd, log=None: None
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE, the paths the manifest check verifies
    pinned = set(env["WHERE"].values())
    used = set()
    for name in env["ARMS"]:
        a = args_of(env, name)
        used |= {str(a["weights"]), str(a["val_pipeline"])}
        if a["init"] != "random":
            used.add(a["init"])
        used |= {f"{folder}/{part}" for folder in map(str, a["train_set"] + a["val_set"]) for part in ("images", "labels")}
    used |= {f"{tmp_path}/universal_patch.py", f"{tmp_path}/val_pipeline.py"}
    assert pinned == used, (pinned ^ used)

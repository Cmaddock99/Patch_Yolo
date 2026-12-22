"""Tests for experiments/make_b40_final_v1_notebook.py (the b40_final_v1 Colab notebook)."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import sys
from pathlib import Path

import pytest

from experiments import colab_guards as guards
from experiments import make_b40_final_v1_notebook as mk
from experiments import make_fortify_v3_notebook as f3
from experiments import make_kd_attack_v1_notebook as ka1
from experiments.universal_patch import parse_args as attack_parse_args

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "b40_final_v1_rule_2026-12-19.md"
YBT = Path(os.environ.get("YBT_ROOT", ROOT.parent / "YOLO-Bad-Triangle"))
TRAIN = YBT / "scripts" / "training" / "train_fortify.py"
ATTACKS = ["bf1_r3", "bf1_tcega"]
HARDENS = ["fortify_v3_lo_s1", "fortify_v3_lo_s2"]


def cell_env(module=mk, c: str = "/content", runs: str = "/content/drive/MyDrive/x/runs") -> dict:
    env: dict = {"C": c, "CA": f"{c}/atk", "RUNS": runs, "BASE": "/content/drive/MyDrive/x",
                 "IN": "/content/drive/MyDrive/x/b40_final_v1", "F3IN": "/content/drive/MyDrive/x/fortify_v3"}
    exec(module.HELPERS, env)  # noqa: S102 - our own cells, as the notebook runs them
    exec(module.SETTINGS, env)  # noqa: S102
    return env


def attack_args(env: dict, name: str, common: str = "ATTACK", arms: str = "ATTACK_RUNS") -> dict:
    return vars(attack_parse_args(shlex.split(f"{env[common]} {env[arms][name]} --output-dir x --run-name {name}")))


def fortify_parse_args():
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


def harden_args(env: dict, name: str) -> dict:
    return vars(fortify_parse_args()(shlex.split(f"{env['HARDEN']} {env['HARDEN_RUNS'][name]} --name {name}")))


def differ(a: dict, b: dict) -> set:
    return {k for k in a if a[k] != b[k]}


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_drive_mount_and_every_run_cell_use_the_shared_guards() -> None:
    # kd_attack_v1's second session trained onto the VM disk after a failed mount; these cells must refuse that
    assert mk.PATHS.startswith(guards.DRIVE_MOUNT) and "drive.mount" not in mk.PATHS.replace(guards.DRIVE_MOUNT, "")
    for cell in (mk.ATTACK_CELL, mk.HARDEN_CELL):
        assert cell.startswith(guards.DRIVE_CHECK)
    code = [text for kind, text in mk.CELLS if kind == "code"]
    assert sum(guards.DRIVE_MOUNT in text for text in code) == 1
    assert [text for text in code if "RUNS}/" in text and "run(" in text and guards.DRIVE_CHECK not in text] == []


def test_the_attack_runs_are_kd_attack_v1s_aimed_at_fortify_v3_lo() -> None:
    old, new = cell_env(ka1), cell_env()
    assert list(new["ATTACK_RUNS"]) == ATTACKS
    for name, before in (("bf1_r3", "ka1_r3"), ("bf1_tcega", "ka1_tcega")):
        a = attack_args(old, before, "COMMON", "ARMS")
        b = attack_args(new, name)
        assert differ(a, b) == {"weights", "run_name", "init", "val_pipeline"}, (name, differ(a, b))
        # the inputs moved under /content/atk; the files are the same starts and placements
        assert b["init"] == a["init"].replace("/content/", "/content/atk/")
        assert str(b["val_pipeline"]) == str(a["val_pipeline"]).replace("/content/", "/content/atk/")
        assert str(a["weights"]).endswith("/weights/w30_b80.pt")
        assert str(b["weights"]) == "/content/atk/weights/fortify_v3_lo.pt"
        assert (b["val_metric"], b["defense"], b["steps"], b["resume"], b["seed"]) == ("ap50", "none", 20000, True, 0)
        assert (b["plateau_patience"], b["plateau_min_delta"], b["min_steps"], b["lr_decays"]) == (3, 0.005, 6000, 3)
        assert b["optimizer"] == "adam" and b["hinge_margin"] == -1.5 and b["save_val_patches"]
        assert [str(p) for p in b["val_set"]] == ["/content/sets/inria/val100", "/content/sets/coco/person_val150"]
        assert str(b["val_root"]) == "/content/sets" and str(b["val_workdir"]) == "/content/valtmp"
    assert new["ATTACKER"] == "cd /content/atk && PYTHONHASHSEED=0 python /content/atk/universal_patch.py"
    assert new["ATTACKER"].replace("/content/atk", "/content") == old["TRAINER"]


def test_the_two_attack_runs_differ_only_in_their_start() -> None:
    env = cell_env()
    a, b = attack_args(env, "bf1_r3"), attack_args(env, "bf1_tcega")
    assert differ(a, b) == {"init", "run_name"}
    assert a["init"].endswith("/atk/inits/r3_20k.png") and b["init"].endswith("/atk/inits/tcega_yolov5.png")


def test_the_seed_repeats_are_fortify_v3_lo_with_only_the_seed_changed() -> None:
    old, new = cell_env(f3), cell_env()
    assert list(new["HARDEN_RUNS"]) == HARDENS
    lo = vars(fortify_parse_args()(shlex.split(f"{old['COMMON']} {old['ARMS']['fortify_v3_lo']} --name fortify_v3_lo")))
    assert lo["seed"] == 0
    for seed, name in enumerate(HARDENS, start=1):
        run = harden_args(new, name)
        assert differ(lo, run) == {"seed", "name"}, (name, differ(lo, run))
        assert run["seed"] == seed and run["name"] == name and not run["resume"]
    assert new["HARDENER"] == "PYTHONHASHSEED=0 " + old["TRAINER"]


def test_the_trainers_run_with_a_fixed_hash_seed() -> None:
    env = cell_env()
    assert env["ATTACKER"].count("PYTHONHASHSEED=0 ") == 1 and env["HARDENER"].startswith("PYTHONHASHSEED=0 ")


def test_the_gpu_cell_refuses_anything_but_a_t4() -> None:
    assert "'T4' not in GPU_NAME" in mk.GPU and "raise" in mk.GPU


def test_setup_pins_and_checks_the_ultralytics_version_the_lab_scores_with() -> None:
    assert "run('pip install -q ultralytics==8.4.23')" in mk.SETUP
    assert "if ultralytics.__version__ != '8.4.23':" in mk.SETUP and "Restart session" in mk.SETUP


def test_setup_refuses_another_ultralytics_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = type(sys)("ultralytics")
    fake.__version__ = "8.4.41"
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    env = cell_env(c=str(tmp_path))
    env["run"] = lambda cmd, log=None: None
    with pytest.raises(RuntimeError, match="8.4.41 imported"):
        exec(mk.SETUP, env)  # noqa: S102


def setup_env(tmp_path: Path) -> dict:
    env = cell_env(c=str(tmp_path), runs=str(tmp_path / "runs"))
    env.update(BASE=str(tmp_path / "drive"), IN=str(tmp_path / "drive" / "b40_final_v1"),
               F3IN=str(tmp_path / "drive" / "fortify_v3"))
    return env


def test_the_attack_cell_runs_each_unfinished_run_in_order_and_skips_a_finished_one(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    body = mk.ATTACK_CELL.replace(guards.DRIVE_CHECK, "")
    exec(body, env)  # noqa: S102
    trains = [c for c in calls if "universal_patch.py" in c]
    assert [c.rsplit("--run-name ", 1)[1] for c in trains] == ATTACKS
    assert all(f"--output-dir {tmp_path / 'runs'}" in c for c in trains)
    assert [c for c in calls if c.startswith("cp ")] == [
        f"cp {tmp_path}/atk/MANIFEST.json {tmp_path / 'runs' / n}/MANIFEST.json" for n in ATTACKS]
    (tmp_path / "runs" / "bf1_r3" / "summary.json").write_text(json.dumps({"best": {"step": 7000, "damage_mean": 0.2}}))
    calls.clear()
    exec(body, env)  # noqa: S102 - a later Run all skips the finished run
    assert [c.rsplit("--run-name ", 1)[1] for c in calls if "universal_patch.py" in c] == ["bf1_tcega"]


def test_the_harden_cell_runs_resumes_and_skips(tmp_path: Path) -> None:
    env = setup_env(tmp_path)
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    body = mk.HARDEN_CELL.replace(guards.DRIVE_CHECK, "")
    exec(body, env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert [c.rsplit("--name ", 1)[1] for c in trains] == HARDENS
    assert [c for c in calls if c.startswith("cp ")] == [
        f"cp {tmp_path}/MANIFEST.json {tmp_path / 'runs' / n}/MANIFEST.json" for n in HARDENS]
    assert all((tmp_path / "runs" / n / "done.txt").is_file() for n in HARDENS)
    # a stopped run (last.pt there, not finished) resumes; a done one is skipped
    (tmp_path / "runs" / HARDENS[1] / "done.txt").unlink()
    (tmp_path / "runs" / HARDENS[1] / "weights").mkdir(parents=True)
    (tmp_path / "runs" / HARDENS[1] / "weights" / "last.pt").write_bytes(b"x")
    calls.clear()
    exec(body.replace("return torch.load(last, map_location='cpu', weights_only=False).get('epoch') == -1",
                      "return False"), env)  # noqa: S102
    trains = [c for c in calls if "train_fortify.py" in c]
    assert len(trains) == 1 and trains[0].endswith(f"--name {HARDENS[1]} --resume"), trains


def test_the_output_helper_thins_progress_lines_on_screen_but_logs_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env: dict = {}
    exec(mk.HELPERS, env)  # noqa: S102
    lines = [f"step {k}/20000 det 2.5 tv 0.1 0.34s/step" for k in range(10, 400, 10)]
    lines += [f"  1/15  2.1G  1.5  {k}% ━━━━━─── 10/162" for k in range(1, 100, 7)] + ["  1/15 100% ━━━━━━━━ 162/162"]
    lines += ["step 500 val {'ap50': 1}", "step 500 plateau: learning rate cut to 0.001", "resumed at step 100",
              "libpng warning: iCCP: known incorrect sRGB profile", "DONE best {}"]
    script = tmp_path / "emit.py"
    script.write_text("import sys\nfor line in sys.stdin.read().splitlines():\n    print(line)\n")
    data = tmp_path / "lines.txt"
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = tmp_path / "console.log"
    env["run"](f"{sys.executable} {script} < {data}", log=str(log))
    shown = capsys.readouterr().out
    assert shown.count("/20000 det") == 1 and shown.count("% ━━━━━───") == 1  # one of each kind per minute
    for keep in ("step 500 val", "plateau: learning rate cut", "resumed at step 100", "DONE best", "100% ━━━━━━━━"):
        assert keep in shown
    assert "libpng" not in shown
    assert log.read_text(encoding="utf-8").splitlines() == [ln for ln in lines if "libpng" not in ln]


def test_a_failed_command_stops_the_notebook(tmp_path: Path) -> None:
    env: dict = {}
    exec(mk.HELPERS, env)  # noqa: S102
    with pytest.raises(RuntimeError, match="exit code 3"):
        env["run"]("exit 3", log=str(tmp_path / "x.log"))


def test_the_input_check_pins_every_file_the_runs_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = type(sys)("ultralytics")
    fake.__version__ = "8.4.23"  # the version the setup cell insists on (AP's venv has 8.4.41)
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    env = setup_env(tmp_path)
    env["run"] = lambda cmd, log=None: None
    exec(mk.SETUP, env)  # noqa: S102 - builds WHERE_A and WHERE_B, the paths the manifest checks verify
    pinned = set(env["WHERE_A"].values())
    used = set()
    for name in env["ATTACK_RUNS"]:
        a = attack_args(env, name)
        used |= {str(a["weights"]), str(a["val_pipeline"]), a["init"]}
        used |= {f"{folder}/{part}" for folder in map(str, a["train_set"] + a["val_set"]) for part in ("images", "labels")}
    used |= {f"{tmp_path}/atk/universal_patch.py", f"{tmp_path}/atk/val_pipeline.py"}
    assert pinned == used, (pinned ^ used)
    # Part B checks exactly what fortify_v3's notebook checked, at the same places
    old = cell_env(f3, c=str(tmp_path), runs=str(tmp_path / "runs"))
    old.update(BASE=env["BASE"], IN=env["F3IN"])
    old["run"] = lambda cmd, log=None: None
    exec(f3.SETUP, old)  # noqa: S102
    assert env["WHERE_B"] == old["WHERE"]


def test_setup_unpacks_each_tar_where_its_manifest_expects_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Part A's inputs go under /content/atk; fortify_v3's tar goes to /content as fortify_v3's notebook unpacked it
    # (both hold a MANIFEST.json and a colab_manifest.py at their top, so one over the other would clash)
    fake = type(sys)("ultralytics")
    fake.__version__ = "8.4.23"
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    env = setup_env(tmp_path)
    calls: list[str] = []
    env["run"] = lambda cmd, log=None: calls.append(cmd)
    exec(mk.SETUP, env)  # noqa: S102
    tars = [c for c in calls if c.startswith("tar -xf")]
    assert tars == [
        f"tar -xf {tmp_path}/drive/patchsets_v2.tar -C {tmp_path}/sets",
        f"tar -xf {tmp_path}/drive/b40_final_v1/b40_final_v1_inputs.tar -C {tmp_path}/atk",
        f"tar -xf {tmp_path}/drive/fortify_v3/fortify_v3_inputs.tar -C {tmp_path}",
    ], tars
    verify = [c for c in calls if " verify " in c]
    assert [c.split(" verify ", 1)[1].split()[0] for c in verify] == [f"{tmp_path}/atk/MANIFEST.json",
                                                                      f"{tmp_path}/MANIFEST.json"]

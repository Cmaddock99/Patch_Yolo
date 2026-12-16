"""Tests for experiments/make_adaptive_v2_notebook.py (the adaptive_v2 Colab notebook)."""

from __future__ import annotations

import re
from pathlib import Path

from experiments import make_adaptive_v2_notebook as mk
from experiments.universal_patch import parse_args

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "adaptive_v2_rule_2026-11-28.md"


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
        compile(source, "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")


def test_the_arms_are_the_rules_three_colab_runs_in_order() -> None:
    env: dict = {"C": "/content"}
    exec(mk.SETTINGS, env)  # noqa: S102 - our own settings cell, as the notebook runs it
    assert list(env["ARMS"]) == ["v2_A_sum", "v2_G_sum", "v2_A_orth"]
    for name, extra in env["ARMS"].items():
        args = parse_args((env["COMMON"] + " " + extra + " --output-dir x --run-name " + name).split())
        assert (args.defense, args.finder_threshold, args.finder_complete) == ("finder", 0.7, "none")
        assert (args.steps, args.batch_size, args.lr, args.val_every) == (6000, 16, 0.002, 500)
        assert (args.plateau_patience, args.plateau_min_delta, args.lr_decays, args.min_steps) == (3, 0.005, 1, 2500)
        assert args.combine == ("orthogonal" if name == "v2_A_orth" else "sum")
        assert re.search(r"adaptive_A\.png$" if "_A_" in name else r"GNAP_ssd\.png$", args.init)

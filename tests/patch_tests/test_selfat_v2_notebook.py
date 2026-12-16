"""Tests for experiments/make_selfat_v2_notebook.py (the selfat_v2 Colab notebook)."""

from __future__ import annotations

from pathlib import Path

from experiments import make_selfat_v2_notebook as mk

ROOT = Path(__file__).resolve().parents[2]
RULE = ROOT / "docs" / "research" / "selfat_v2_rule_2026-11-27.md"


def test_every_code_cell_compiles() -> None:
    for cell in mk.notebook()["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(
            line for line in cell["source"] if not line.lstrip().startswith("!")
        )
        compile(source, "<cell>", "exec")


def test_the_rule_fixes_the_exact_settings_the_notebook_runs() -> None:
    assert mk.SETTINGS.strip() in RULE.read_text(encoding="utf-8")

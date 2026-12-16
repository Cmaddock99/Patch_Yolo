"""Tests for experiments/colab_manifest.py (pins the inputs of a Colab run)."""

from __future__ import annotations

import json
from pathlib import Path

from experiments import colab_manifest as cm


def make_inputs(root: Path) -> tuple[Path, Path]:
    weights = root / "w.pth"
    weights.write_bytes(b"weights v1")
    data = root / "set"
    (data / "images").mkdir(parents=True)
    (data / "images" / "a.png").write_bytes(b"png a")
    (data / "images" / "b.png").write_bytes(b"png b")
    (data / "labels.cache").write_bytes(b"written by ultralytics, not an input")
    return weights, data


def test_verify_passes_on_the_same_inputs(tmp_path: Path, capsys) -> None:
    weights, data = make_inputs(tmp_path)
    manifest = tmp_path / "m.json"
    built = cm.build(
        manifest, [("weights", str(weights))], [("set", str(data))], [("ybt", "abc123")]
    )
    assert built["entries"]["set"]["files"] == 2  # the .cache file is skipped
    assert json.loads(manifest.read_text())["notes"] == {"ybt": "abc123"}
    assert cm.verify(manifest, [("weights", str(weights)), ("set", str(data))])
    assert "ALL INPUTS MATCH" in capsys.readouterr().out


def test_verify_catches_a_changed_extra_or_missing_input(
    tmp_path: Path, capsys
) -> None:
    weights, data = make_inputs(tmp_path)
    manifest = tmp_path / "m.json"
    cm.build(manifest, [("weights", str(weights))], [("set", str(data))], [])
    paths = [("weights", str(weights)), ("set", str(data))]
    (data / "images" / "c.png").write_bytes(b"extra photo")
    assert not cm.verify(manifest, paths)
    (data / "images" / "c.png").unlink()
    assert cm.verify(manifest, paths)
    weights.write_bytes(b"weights v2")
    assert not cm.verify(manifest, paths)
    assert not cm.verify(manifest, [("set", str(data))])  # weights not given at all
    out = capsys.readouterr().out
    assert "MISMATCH weights" in out and "MISSING  weights" in out


def test_cli_exit_code_follows_the_check(tmp_path: Path) -> None:
    weights, data = make_inputs(tmp_path)
    manifest = tmp_path / "m.json"
    build = [
        "build",
        str(manifest),
        "--file",
        f"weights={weights}",
        "--dir",
        f"set={data}",
    ]
    assert cm.main(build) == 0
    good = [
        "verify",
        str(manifest),
        "--path",
        f"weights={weights}",
        "--path",
        f"set={data}",
    ]
    assert cm.main(good) == 0
    gone = tmp_path / "gone.pth"
    bad = [
        "verify",
        str(manifest),
        "--path",
        f"weights={gone}",
        "--path",
        f"set={data}",
    ]
    assert cm.main(bad) == 1

"""universal_patch.py --weights / --val-metric ap50 (added for fortify_v1_attack; off by default)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

import cv2
import numpy as np
import torch

import experiments.universal_patch as up
from experiments.universal_patch import parse_args


class FakeHandle:  # differentiable stand-in for the detector: person logit = mean pixel brightness
    end2end = False
    seen: ClassVar[list[str]] = []

    def __init__(self, weights: str, device: str) -> None:
        FakeHandle.seen.append(weights)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1, keepdim=True).flatten(2).expand(-1, 80, -1)


class FakeScorer:  # finds nobody
    seen: ClassVar[list[str]] = []

    def __init__(self, weights: str, device: str) -> None:
        FakeScorer.seen.append(weights)
        self.yolo = None

    def persons(self, rgb_uint8: np.ndarray) -> np.ndarray:
        return np.zeros((0, 4))


class FakePipeline:
    """Scripted AP50s: the first call is the clean photos, then one entry per validation check."""

    script: ClassVar[list[dict[str, float]]] = []
    made: ClassVar[list[tuple]] = []

    def __init__(self, spec: Path, root: Path, workdir: Path, weights: str, device: str) -> None:
        FakePipeline.made.append((spec, root, workdir, weights, device))
        self.spec_sha256, self.workdir, self.calls = "f" * 64, workdir, 0

    def ap50(self, patch: torch.Tensor | None) -> dict[str, float]:
        self.calls += 1
        if patch is None:
            return {"inria_val100": 0.8, "person_val150": 0.6}
        return FakePipeline.script.pop(0)


def tiny_sets(root: Path) -> list[str]:
    for name in ("train", "val"):
        (root / name / "images").mkdir(parents=True)
        (root / name / "labels").mkdir()
        for k in range(2):
            cv2.imwrite(str(root / name / "images" / f"{k}.png"), np.full((64, 48, 3), 90 + 40 * k, np.uint8))
            (root / name / "labels" / f"{k}.txt").write_text("0 0.5 0.5 0.5 0.8\n")
    return ["--train-set", str(root / "train"), "--val-set", str(root / "val"), "--targets", "gt", "--loss", "topk",
            "--patch-px", "8", "--val-every", "2", "--batch-size", "2", "--device", "cpu",
            "--output-dir", str(root / "runs")]


class FlagsTest(unittest.TestCase):
    def test_off_by_default(self) -> None:
        a = parse_args(["--images", "a", "--labels", "b"])
        self.assertEqual((a.weights, a.val_metric, a.val_pipeline, a.val_workdir), (None, "found", None, None))

    def test_ap50_needs_the_placements_file_and_no_defense(self) -> None:
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--images", "a", "--labels", "b", "--val-metric", "ap50"])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--images", "a", "--labels", "b", "--val-metric", "ap50", "--val-pipeline", "p.json",
                        "--defense", "finder", "--finder-module", "f", "--sac-root", "s", "--finder-ckpt", "c"])
        a = parse_args(["--images", "a", "--labels", "b", "--val-metric", "ap50", "--val-pipeline", "p.json"])
        self.assertEqual(a.val_pipeline, Path("p.json"))


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeHandle.seen, FakeScorer.seen, FakePipeline.made = [], [], []

    def run_main(self, argv: list[str]) -> None:
        with mock.patch.object(up, "Handle", FakeHandle), mock.patch.object(up, "Scorer", FakeScorer), \
                mock.patch("experiments.val_pipeline.PipelineVal", FakePipeline):
            up.main(argv)

    def test_weights_flag_is_the_file_attacked(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = tiny_sets(root)
            self.run_main([*base, "--steps", "2", "--run-name", "stock"])
            self.assertEqual((FakeHandle.seen, FakeScorer.seen), (["yolo26n.pt"], ["yolo26n.pt"]))
            hard = root / "hard.pt"
            hard.write_bytes(b"weights")
            self.run_main([*base, "--steps", "2", "--run-name", "hard", "--weights", str(hard)])
            self.assertEqual((FakeHandle.seen[-1], FakeScorer.seen[-1]), (str(hard), str(hard)))
            config = json.loads((root / "runs" / "hard" / "config.json").read_text())
            self.assertEqual(config["weights_sha256"], hashlib.sha256(b"weights").hexdigest())
            self.assertNotIn("weights_sha256", json.loads((root / "runs" / "stock" / "config.json").read_text()))

    def test_ap50_keeps_the_best_patch_and_runs_the_plateau_on_the_damage(self) -> None:
        # clean 0.8 / 0.6; checks at steps 0, 2, 4, 6 -> damage means 0.2, 0.3, 0.1 (no progress), 0.29 (no)
        FakePipeline.script = [
            {"inria_val100": 0.5, "person_val150": 0.5},
            {"inria_val100": 0.3, "person_val150": 0.5},
            {"inria_val100": 0.7, "person_val150": 0.5},
            {"inria_val100": 0.32, "person_val150": 0.5},
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = tiny_sets(root)
            self.run_main([*base, "--steps", "20", "--run-name", "ap", "--save-val-patches", "--val-metric", "ap50",
                           "--val-pipeline", str(root / "p.json"), "--val-root", str(root), "--val-workdir",
                           str(root / "work"), "--plateau-patience", "2", "--lr-decays", "0"])
            run = root / "runs" / "ap"
            self.assertEqual(FakePipeline.made[0][1:4], (root, root / "work", "yolo26n.pt"))
            hist = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
            checks = [h for h in hist if "val" in h]
            self.assertEqual([h["step"] for h in checks], [0, 2, 4, 6])
            self.assertEqual([h["val"]["damage_mean"] for h in checks], [0.2, 0.3, 0.1, 0.29])
            self.assertEqual(checks[1]["val"]["ap50"], {"inria_val100": 0.3, "person_val150": 0.5})
            self.assertAlmostEqual(checks[1]["val"]["damage"]["inria_val100"], 0.5)
            self.assertIn("gain_over_grey", checks[1]["val"])  # the old metric is still logged
            self.assertEqual([h for h in hist if h.get("event")], [{"step": 6, "event": "plateau_stop"}])
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual((summary["best"]["step"], summary["best"]["damage_mean"]), (2, 0.3))
            self.assertEqual((run / "patch_best.png").read_bytes(), (run / "patch_step000002.png").read_bytes())
            config = json.loads((run / "config.json").read_text())
            self.assertEqual(config["pipeline_val"]["clean_ap50"], {"inria_val100": 0.8, "person_val150": 0.6})

    def test_a_run_cannot_resume_under_another_metric(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = tiny_sets(root)
            self.run_main([*base, "--steps", "2", "--run-name", "r"])
            FakePipeline.script = [{"inria_val100": 0.5, "person_val150": 0.5}] * 3
            with self.assertRaises(SystemExit):
                self.run_main([*base, "--steps", "4", "--run-name", "r", "--resume", "--val-metric", "ap50",
                               "--val-pipeline", str(root / "p.json"), "--val-workdir", str(root / "work")])


if __name__ == "__main__":
    unittest.main()

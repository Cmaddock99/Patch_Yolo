from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

from experiments.val_pipeline import (
    FORMAT,
    PipelineVal,
    export,
    patch_to_bgr,
    spots_from_record,
    ybt_paste,
)


def ybt_src() -> Path | None:
    """YBT's src folder (env YBT_SRC, default: the sibling main copy), or None when it isn't there."""
    default = Path(__file__).resolve().parents[3] / "YOLO-Bad-Triangle" / "src"
    src = Path(os.environ.get("YBT_SRC", default))
    return src if (src / "lab" / "plugins" / "extra" / "attacks" / "pretrained_patch_adapter.py").is_file() else None


class _Boxes:
    def __init__(self, boxes: list[list[float]]) -> None:
        self.xyxy = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.cls = np.zeros(len(boxes), np.float32)


class _FakeYoloModel:  # what YBT's adapter calls: model._model.predict(...)[0].boxes
    def __init__(self, boxes: list[list[float]]) -> None:
        self._model = types.SimpleNamespace(predict=lambda **kw: [types.SimpleNamespace(boxes=_Boxes(boxes))])


@unittest.skipIf(ybt_src() is None, "YBT checkout not found (set YBT_SRC)")
class YbtParityTest(unittest.TestCase):
    """ybt_paste with the placements YBT records reproduces YBT's attacked photo bit for bit."""

    def adapter(self, patch_png: Path, scale: float):
        sys.path.insert(0, str(ybt_src()))
        try:
            from lab.plugins.extra.attacks.pretrained_patch_adapter import (
                PretrainedPatchAttackAdapter,
            )
        finally:
            sys.path.remove(str(ybt_src()))
        return PretrainedPatchAttackAdapter(artifact_path=str(patch_png), clean_detect_conf=0.25,
                                            placement_mode="all_persons_torso", person_scale=scale, min_patch_px=16)

    def test_paste_equals_pretrained_patch(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        layouts = {
            0.25: [[100, 40, 300, 470], [600, 10, 630, 40], [250, 200, 330, 330], [0, 0, 50, 61]],  # shrink, clamp to 16
            1.0: [[100, 40, 300, 440], [400, 300, 470, 420]],  # sides 400 and 120: enlarge (INTER_LINEAR) and shrink
        }
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "patch.png"
            cv2.imwrite(str(png), rng.integers(0, 256, (300, 300, 3), dtype=np.uint8))
            for scale, boxes in layouts.items():
                attacked, meta = self.adapter(png, scale).apply(image, model=_FakeYoloModel(boxes))
                spots = spots_from_record({"image_id": "x", "metadata": {"attack": meta["prediction_metadata"]}})
                self.assertEqual(len(spots), len(boxes))
                np.testing.assert_array_equal(ybt_paste(image, cv2.imread(str(png)), spots), attacked)
            self.assertTrue(any(s == 400 for _, _, s in spots))  # the enlarging case really ran
            # nobody found: YBT's centre fallback, on a photo bigger and on one smaller than the patch
            for shape in ((480, 640, 3), (200, 260, 3)):
                img = rng.integers(0, 256, shape, dtype=np.uint8)
                attacked, meta = self.adapter(png, 0.25).apply(img, model=_FakeYoloModel([]))
                self.assertTrue(meta["prediction_metadata"]["fallback_used"])
                spots = spots_from_record({"image_id": "x", "metadata": {"attack": meta["prediction_metadata"]}})
                np.testing.assert_array_equal(ybt_paste(img, cv2.imread(str(png)), spots), attacked)


def _fake_ybt(root: Path, fallback: bool = False) -> tuple[Path, list[np.ndarray]]:
    """A YBT root with one photo set and a finished run that patched it (a 30 px stored patch). With
    ``fallback``, YBT found nobody on photo b and pasted the stored patch at its centre."""
    src = root / "data" / "set1"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    run = root / "runs" / "patch__none"
    (run / "images").mkdir(parents=True)
    (run / "labels").mkdir()
    photos, records = [], []
    for k, name in enumerate(("a", "b")):
        img = np.full((60 + 10 * k, 80, 3), 40 * (k + 1), np.uint8)
        photos.append(img)
        cv2.imwrite(str(src / "images" / f"{name}.bmp"), img)
        for folder in (src / "labels", run / "labels"):
            (folder / f"{name}.txt").write_text("0 0.5 0.5 0.4 0.6\n")
        cv2.imwrite(str(run / "images" / f"{name}.png"), img)
        placements = [{"top": 5, "left": 6, "size": [16, 16]}, {"top": 20 + k, "left": 30, "size": [24, 24]}]
        centre = fallback and name == "b"
        if centre:
            placements = [{"top": 20, "left": 25, "size": [30, 30]}]
        records.append({"image_id": f"{name}.png", "metadata": {"attack": {
            "placement_mode": "all_persons_torso", "fallback_used": centre, "placements": placements}}})
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (run / "run_summary.json").write_text(json.dumps({"attack": {"metadata": {"applied_patch_size": [30, 30]}}}))
    (run / "resolved_config.yaml").write_text(
        "model:\n  name: yolo\n  params:\n    model: yolo26n.pt\ndata:\n  source_dir: data/set1/images\n"
        "attack:\n  name: pretrained_patch\n  params:\n    artifact_path: /x/patch.png\n    clean_detect_conf: 0.25\n"
        "    person_scale: 0.25\n    placement_mode: all_persons_torso\ndefense:\n  name: none\n  params: {}\n"
        "validation:\n  enabled: true\n  params:\n    classes:\n    - 0\n")
    (run / "val_attacked_dataset.yaml").write_text(f"names:\n  0: person\n  1: bicycle\npath: {run}\ntrain: images\n"
                                                   "val: images\n")
    return run, photos


class ExportTest(unittest.TestCase):
    def test_export_records_photos_and_placements(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, _ = _fake_ybt(root)
            spec = export(root, {"set1": run})
            self.assertEqual(spec["format"], FORMAT)
            self.assertEqual(spec["val_params"], {"classes": [0]})
            self.assertEqual(spec["names"], {0: "person", 1: "bicycle"})
            self.assertEqual(spec["placing_model"], "yolo26n.pt")
            s = spec["sets"]["set1"]
            self.assertEqual((s["source_dir"], s["labels_dir"]), ("data/set1/images", "data/set1/labels"))
            self.assertEqual([i["file"] for i in s["images"]], ["a.bmp", "b.bmp"])
            self.assertEqual([i["saved_as"] for i in s["images"]], ["a.png", "b.png"])
            self.assertEqual(s["images"][1]["spots"], [[5, 6, 16], [21, 30, 24]])
            self.assertEqual(len(s["images"][0]["sha256"]), 64)
            self.assertEqual((spec["patch_px"], [i["fallback"] for i in s["images"]]), ([30, 30], [False, False]))

    def test_a_centre_fallback_is_kept_and_marked(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, _ = _fake_ybt(root, fallback=True)
            s = export(root, {"set1": run})["sets"]["set1"]
            self.assertEqual([i["fallback"] for i in s["images"]], [False, True])
            self.assertEqual(s["images"][1]["spots"], [[20, 25, 30]])
        rec = {"image_id": "x", "metadata": {"attack": {"placement_mode": "all_persons_torso", "fallback_used": True,
                                                        "placements": [{"top": 0, "left": 0, "size": [16, 16]}] * 2}}}
        with self.assertRaises(SystemExit):
            spots_from_record(rec)

    def test_export_refuses_a_changed_label_and_a_missing_source(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, _ = _fake_ybt(root)
            (run / "labels" / "a.txt").write_text("0 0.5 0.5 0.4 0.7\n")
            with self.assertRaises(SystemExit):
                export(root, {"set1": run})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, _ = _fake_ybt(root)
            (root / "data" / "set1" / "images" / "b.bmp").unlink()
            with self.assertRaises(SystemExit):
                export(root, {"set1": run})

    def test_non_square_placement_is_refused(self) -> None:
        rec = {"image_id": "x", "metadata": {"attack": {"placement_mode": "all_persons_torso",
                                                        "placements": [{"top": 0, "left": 0, "size": [16, 17]}]}}}
        with self.assertRaises(SystemExit):
            spots_from_record(rec)


class PipelineValTest(unittest.TestCase):
    def test_writes_the_patched_photos_and_runs_ybts_validation_per_set(self) -> None:
        calls = []

        class FakeYOLO:  # map50 = mean brightness of the photos it was given
            def __init__(self, weights: str) -> None:
                self.weights = weights

            def val(self, data: str, **kw):
                text = Path(data).read_text()
                folder = Path(text.split("path: ", 1)[1].splitlines()[0]) / "images"
                imgs = [cv2.imread(str(p)) for p in sorted(folder.iterdir())]
                calls.append((self.weights, kw, text))
                return types.SimpleNamespace(box=types.SimpleNamespace(map50=float(np.mean([i.mean() for i in imgs]))))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, photos = _fake_ybt(root)
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(export(root, {"set1": run})))
            pv = PipelineVal(spec_path, root, root / "work", "hard.pt", "cpu")
            patch = torch.rand(3, 30, 30)
            with mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=FakeYOLO)}):
                clean = pv.ap50(None)
                written_clean = [cv2.imread(str(root / "work" / "set1" / "images" / n)) for n in ("a.png", "b.png")]
                patched = pv.ap50(patch)
                written = [cv2.imread(str(root / "work" / "set1" / "images" / n)) for n in ("a.png", "b.png")]
            for got, want in zip(written_clean, photos, strict=True):
                np.testing.assert_array_equal(got, want)
            spots = [[(5, 6, 16), (20, 30, 24)], [(5, 6, 16), (21, 30, 24)]]
            for got, img, sp in zip(written, photos, spots, strict=True):
                np.testing.assert_array_equal(got, ybt_paste(img, patch_to_bgr(patch), sp))
            self.assertNotEqual(clean["set1"], patched["set1"])
            weights, kw, text = calls[-1]
            self.assertEqual(weights, "hard.pt")
            self.assertEqual((kw["classes"], kw["device"], kw["plots"], kw["verbose"]), ([0], "cpu", False, False))
            self.assertIn('  0: "person"', text)
            self.assertEqual(sorted(p.name for p in (root / "work" / "set1" / "labels").iterdir()), ["a.txt", "b.txt"])

    def test_a_centre_fallback_needs_a_patch_of_the_stored_size(self) -> None:
        class FakeYOLO:
            def __init__(self, weights: str) -> None:
                pass

            def val(self, data: str, **kw):
                return types.SimpleNamespace(box=types.SimpleNamespace(map50=0.5))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, photos = _fake_ybt(root, fallback=True)
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(export(root, {"set1": run})))
            pv = PipelineVal(spec_path, root, root / "work", "w.pt", "cpu")
            with mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=FakeYOLO)}):
                patch = torch.rand(3, 30, 30)
                pv.ap50(patch)
                np.testing.assert_array_equal(cv2.imread(str(root / "work" / "set1" / "images" / "b.png")),
                                              ybt_paste(photos[1], patch_to_bgr(patch), [(20, 25, 30)]))
                with self.assertRaises(SystemExit):
                    pv.ap50(torch.rand(3, 20, 20))

    def test_refuses_a_photo_that_is_not_the_one_ybt_scored(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, _ = _fake_ybt(root)
            spec_path = root / "spec.json"
            spec_path.write_text(json.dumps(export(root, {"set1": run})))
            cv2.imwrite(str(root / "data" / "set1" / "images" / "a.bmp"), np.zeros((60, 80, 3), np.uint8))
            with self.assertRaises(SystemExit):
                PipelineVal(spec_path, root, root / "work", "w.pt", "cpu")

    def test_patch_to_bgr_matches_the_trainers_png(self) -> None:
        from experiments.universal_patch import save_png

        patch = torch.rand(3, 12, 12)
        with tempfile.TemporaryDirectory() as d:
            save_png(patch, Path(d) / "p.png")
            np.testing.assert_array_equal(patch_to_bgr(patch), cv2.imread(str(Path(d) / "p.png")))


if __name__ == "__main__":
    unittest.main()

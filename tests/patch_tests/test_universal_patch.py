from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.universal_patch import (
    PlateauSchedule,
    anchor_centers,
    backward_combined,
    boxmax_loss,
    combine_grads,
    defend_photos,
    det_loss,
    found,
    letterbox,
    letterbox_tensor,
    native_boxes,
    parse_args,
    paste,
    patched_boxes,
    person_logits,
    placements,
    validate,
    validate_defended,
    yolo_labels_to_xyxy,
)


class UniversalPatchHelpersTest(unittest.TestCase):
    def test_letterbox_maps_labels_into_padded_frame(self) -> None:
        img = np.zeros((320, 640, 3), np.uint8)  # wide image -> pad top/bottom by 160
        out, r, top, left = letterbox(img, 640)
        self.assertEqual((out.shape, r, top, left), ((640, 640, 3), 1.0, 160, 0))
        boxes = yolo_labels_to_xyxy(["0 0.5 0.5 0.25 0.5", "2 0.5 0.5 0.1 0.1"], 640, 320, r, top, left)
        np.testing.assert_allclose(boxes, [[240, 240, 400, 400]])  # non-person class dropped

    def test_placements_scale_with_person_height_and_skip_small_people(self) -> None:
        boxes = np.array([[100, 100, 200, 500], [0, 0, 10, 20]], np.float32)
        spots = placements(boxes, 0.25, min_person_px=40)
        self.assertEqual(spots, [(190, 100, 100)])  # side 0.25*400, centred on torso (y1+0.35h)

    def test_paste_puts_patch_at_spot_and_passes_gradient(self) -> None:
        img = torch.zeros(3, 64, 64)
        patch = torch.ones(3, 8, 8, requires_grad=True)
        out = paste(img, patch, [(10, 20, 16)])
        self.assertAlmostEqual(float(out[:, 10:26, 20:36].mean()), 1.0, places=5)
        self.assertEqual(float(out[:, :10].abs().sum()), 0.0)
        out.sum().backward()
        self.assertGreater(float(patch.grad.abs().sum()), 0.0)

    def test_paste_with_rotation_stays_inside_square(self) -> None:
        img = torch.zeros(3, 64, 64)
        out = paste(img, torch.ones(3, 8, 8), [(20, 20, 20)], rot_max=30.0, rng=np.random.default_rng(1))
        self.assertEqual(float(out[:, :20].abs().sum()) + float(out[:, 40:].abs().sum()), 0.0)

    def test_losses(self) -> None:
        logits = torch.tensor([[0.0, -100.0, -100.0], [0.0, 0.0, -100.0]])
        self.assertAlmostEqual(float(det_loss(logits, "max")), 0.5, places=5)
        self.assertAlmostEqual(float(det_loss(logits, "topk", topk=2)), (0.25 + 0.5) / 2, places=5)
        self.assertAlmostEqual(float(det_loss(logits, "hinge", margin=-1.0)), 1.5, places=5)
        legacy = torch.zeros(1, 84, 3)
        legacy[:, 4] = 0.5
        np.testing.assert_allclose(person_logits(legacy).numpy(), np.zeros((1, 3)), atol=1e-6)

    def test_found_is_one_to_one(self) -> None:
        gt = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
        self.assertEqual(found(gt, np.array([[0, 0, 10, 10]], float)), 1)
        self.assertEqual(found(gt, np.zeros((0, 4))), 0)

    def test_validate_reports_each_set_and_mean_gain(self) -> None:
        class FakeScorer:
            # finds the person unless the image centre is dark (patch) -> grey (0.447) keeps it found
            def persons(self, rgb):
                return np.array([[0, 0, 64, 64]], float) if rgb[32, 32].mean() > 100 else np.zeros((0, 4))

        box = np.array([[0, 0, 64, 64]], np.float32)
        img = np.full((64, 64, 3), 200, np.uint8)
        val = [{"set": "a", "img": img, "boxes": box, "targets": box},
               {"set": "b", "img": img, "boxes": box, "targets": box},
               {"set": "b", "img": img, "boxes": box, "targets": box}]
        args = parse_args(["--images", "a", "--labels", "b", "--min-person-px", "1", "--patch-scale", "0.5"])
        out = validate(FakeScorer(), val, torch.zeros(3, 4, 4), args, "cpu")
        self.assertEqual(out["a"]["gain"], 1.0)
        self.assertEqual(out["b"]["persons"], 2)
        self.assertEqual((out["gain_over_grey"], out["persons"]), (1.0, 3))

    def test_anchor_centers_follow_level_then_row_major_order(self) -> None:
        feats = [torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 1, 1)]
        c = anchor_centers(feats, img_size=64)
        expected = [[16, 16], [48, 16], [16, 48], [48, 48], [32, 32]]
        np.testing.assert_allclose(c.numpy(), expected)

    def test_boxmax_loss_uses_only_anchors_inside_patched_boxes(self) -> None:
        centers = torch.tensor([[5.0, 5.0], [50.0, 50.0], [90.0, 90.0]])
        logits = torch.tensor([[2.0, 0.5, 9.0]], requires_grad=True)  # anchor 2 is outside every box
        loss = boxmax_loss(logits, centers, [np.array([[0, 0, 60, 60]])], margin=-1.0)
        self.assertAlmostEqual(float(loss), 3.0)  # max(2.0, 0.5) - (-1)
        loss.backward()
        self.assertEqual(logits.grad.tolist(), [[1.0, 0.0, 0.0]])
        self.assertEqual(float(boxmax_loss(logits, centers, [np.zeros((0, 4))])), 0.0)

    def test_patched_boxes_drops_people_too_small_for_a_patch(self) -> None:
        b = np.array([[0, 0, 10, 100], [0, 0, 10, 20]], np.float32)
        np.testing.assert_allclose(patched_boxes(b, 40), [[0, 0, 10, 100]])

    def test_defaults_target_yolo26_quarter_height(self) -> None:
        args = parse_args(["--images", "a", "--labels", "b"])
        self.assertEqual((args.model, args.patch_scale, args.loss), ("yolo26n", 0.25, "boxmax"))
        self.assertEqual(args.defense, "none")  # the adaptive path is opt-in


class AdaptiveAttackerHelpersTest(unittest.TestCase):
    def test_placements_clip_to_a_non_square_native_image(self) -> None:
        boxes = np.array([[950, 100, 1000, 500]], np.float32)  # person at the right edge of a 1000-wide image
        self.assertEqual(placements(boxes, 0.25, size=(600, 1000), min_person_px=0), [(190, 900, 100)])
        self.assertEqual(placements(boxes, 0.25, min_person_px=0), [(190, 540, 100)])  # legacy 640 square

    def test_paste_can_return_where_the_patch_landed(self) -> None:
        img = torch.zeros(3, 30, 40)
        out, where = paste(img, torch.ones(3, 4, 4), [(5, 10, 8), (20, 30, 6)], return_mask=True)
        self.assertEqual(tuple(where.shape), (1, 30, 40))
        self.assertEqual(float(where.sum()), 64.0 + 36.0)
        self.assertEqual(float(where[0, 5:13, 10:18].min()), 1.0)
        torch.testing.assert_close(out, paste(img, torch.ones(3, 4, 4), [(5, 10, 8), (20, 30, 6)]))

    def test_letterbox_tensor_matches_letterbox_and_native_boxes_inverts_the_label_mapping(self) -> None:
        h, w = 90, 160
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.stack([xx * 255 / w, yy * 255 / h, np.full_like(xx, 77.0)], axis=2).astype(np.uint8)
        ref, r, top, left = letterbox(rgb, 64)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).requires_grad_(True)
        out = letterbox_tensor(x, r, top, left, size=64)
        got = (out.detach().permute(1, 2, 0).numpy() * 255).round()
        self.assertEqual(got.shape, ref.shape)
        self.assertLessEqual(float(np.abs(got - ref.astype(float)).max()), 2.0)
        self.assertEqual(float(got[0, 0, 2]), 114.0)  # grey padding row above the image
        out.sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0.0)
        lb = yolo_labels_to_xyxy(["0 0.5 0.5 0.25 0.5"], w, h, r, top, left)
        it = {"r": r, "top": top, "left": left}
        np.testing.assert_allclose(native_boxes(lb, it), [[60, 22.5, 100, 67.5]], atol=1e-4)

    def test_defend_workers_flag_defaults_to_photo_by_photo(self) -> None:
        self.assertEqual(parse_args(["--images", "a", "--labels", "b"]).defend_workers, 0)
        self.assertEqual(parse_args(["--images", "a", "--labels", "b", "--defend-workers", "4"]).defend_workers, 4)

    def test_defend_photos_uses_parallel_threads_only_when_asked(self) -> None:
        class FakeDefense:
            def __init__(self) -> None:
                self.calls: list[tuple[str, int | None]] = []

            def defend(self, x):
                self.calls.append(("defend", None))
                return x, x, x

            def defend_many(self, xs, workers=None):
                self.calls.append(("defend_many", workers))
                return [(x, x, x) for x in xs]

        photos = [torch.zeros(1, 3, 4, 4), torch.ones(1, 3, 6, 5)]
        for workers, calls in ((0, [("defend", None), ("defend", None)]), (3, [("defend_many", 3)])):
            d = FakeDefense()
            out = defend_photos(d, photos, workers)
            self.assertEqual(d.calls, calls)
            self.assertTrue(all(o[0] is p for o, p in zip(out, photos, strict=True)))

    def test_defense_flag_needs_the_finder_files(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--images", "a", "--labels", "b", "--defense", "finder"])
        args = parse_args(["--images", "a", "--labels", "b", "--defense", "finder", "--finder-module", "pf.py",
                           "--sac-root", "sac", "--finder-ckpt", "w.pth"])
        self.assertEqual((args.finder_threshold, args.finder_complete, args.finder_dilate, args.inpaint_radius),
                         (0.3, "none", 0, 7.0))  # = YBT row sac_ft_n0
        square = parse_args(["--images", "a", "--labels", "b", "--defense", "finder", "--finder-module", "pf.py",
                             "--sac-root", "sac", "--finder-ckpt", "w.pth", "--finder-complete", "square"])
        self.assertEqual(square.finder_complete, "square")  # YBT's SAC square completion

    def test_validate_defended_scores_under_the_defense_and_reports_finder_coverage(self) -> None:
        class FakeScorer:  # finds the person unless the centre is dark (the patch)
            def persons(self, rgb):
                return np.array([[0, 0, 64, 64]], float) if rgb[32, 32].mean() > 100 else np.zeros((0, 4))

        class FakeDefense:  # erases (paints white) the top half of each patch only
            def erase_numpy(self, rgb):
                mask = np.zeros(rgb.shape[:2], np.uint8)
                dark = rgb.mean(axis=2) < 100
                if dark.any():
                    ys, xs = np.nonzero(dark)
                    mid = (ys.min() + ys.max() + 1) // 2
                    mask[ys.min() : mid, xs.min() : xs.max() + 1] = 255
                out = rgb.copy()
                out[mask > 0] = 255
                return out, mask

        box = np.array([[0, 0, 64, 64]], np.float32)
        img = np.full((64, 64, 3), 200, np.uint8)
        item = {"set": "a", "img": img, "native": img, "r": 1.0, "top": 0, "left": 0, "boxes": box, "targets": box}
        args = parse_args(["--images", "a", "--labels", "b", "--min-person-px", "1", "--patch-scale", "0.5"])
        out = validate_defended(FakeScorer(), [item], torch.zeros(3, 4, 4), args, "cpu", FakeDefense())
        # patch spot rows 6..37: the defense whitens rows 6..21, the centre pixel (row 32) stays dark
        self.assertEqual((out["a"]["found_patch"], out["a"]["found_grey"], out["a"]["gain"]), (0.0, 1.0, 1.0))
        self.assertEqual(out["a"]["gain_plain"], 1.0)
        self.assertEqual((out["finder_found"], out["finder_coverage"]), (1.0, 0.5))
        self.assertTrue(out["defended"])


class LossCombinationTest(unittest.TestCase):
    """--combine: how the detection and finder-evasion gradients become one step (adaptive_v2)."""

    def test_sum_adds_the_two_gradients(self) -> None:
        g, _ = combine_grads(torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0]), "sum")
        torch.testing.assert_close(g, torch.tensor([0.0, 1.0]))

    def test_orthogonal_drops_the_parts_that_fight_each_other(self) -> None:
        g, cos = combine_grads(torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0]), "orthogonal")
        # detection part loses its share along the evasion gradient: [1, 0] + 0.5 * [-1, 1] = [0.5, 0.5]
        # evasion part loses its share along the detection gradient: [-1, 1] + [1, 0] = [0, 1]
        torch.testing.assert_close(g, torch.tensor([0.5, 1.5]))
        self.assertAlmostEqual(cos, -(2**-0.5), places=6)

    def test_orthogonal_keeps_gradients_that_agree(self) -> None:
        g, cos = combine_grads(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]), "orthogonal")
        torch.testing.assert_close(g, torch.tensor([2.0, 1.0]))
        self.assertGreater(cos, 0.0)

    def test_orthogonal_step_never_works_against_either_loss(self) -> None:
        gen = torch.Generator().manual_seed(0)
        g_det = torch.randn(3, 5, 5, generator=gen)
        g_ev = -3.0 * g_det + 0.1 * torch.randn(3, 5, 5, generator=gen)  # strongly opposed, larger
        plain, _ = combine_grads(g_det, g_ev, "sum")
        self.assertLess(float((plain * g_det).sum()), 0.0)  # the plain sum would undo detection progress
        g, _ = combine_grads(g_det, g_ev, "orthogonal")
        self.assertEqual(tuple(g.shape), (3, 5, 5))
        self.assertGreaterEqual(float((g * g_det).sum()), -1e-5)
        self.assertGreaterEqual(float((g * g_ev).sum()), -1e-5)

    def test_orthogonal_with_a_zero_gradient_is_the_plain_sum(self) -> None:
        g, cos = combine_grads(torch.zeros(3, 2, 2), torch.ones(3, 2, 2), "orthogonal")
        torch.testing.assert_close(g, torch.ones(3, 2, 2))
        self.assertEqual(cos, 0.0)

    def test_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            combine_grads(torch.ones(2), torch.ones(2), "selective")

    def test_backward_combined_fills_the_patch_gradient(self) -> None:
        a, b = torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 1.0]])
        for mode, want in (("sum", [[0.0, 1.0]]), ("orthogonal", [[0.5, 1.5]])):
            patch = torch.zeros(1, 2, requires_grad=True)
            patch.grad = torch.full((1, 2), 9.0)  # stale gradient from an earlier step must not leak in
            cos = backward_combined(patch, (patch * a).sum(), (patch * b).sum(), mode)
            torch.testing.assert_close(patch.grad, torch.tensor(want))
            if mode == "sum":
                self.assertIsNone(cos)  # the sum needs no separate gradients
            else:
                self.assertAlmostEqual(cos, -(2**-0.5), places=6)

    def test_backward_combined_without_an_evasion_loss_is_plain_backward(self) -> None:
        patch = torch.zeros(1, 2, requires_grad=True)
        self.assertIsNone(backward_combined(patch, (patch * torch.tensor([[2.0, 3.0]])).sum(), None, "orthogonal"))
        torch.testing.assert_close(patch.grad, torch.tensor([[2.0, 3.0]]))

    def test_orthogonal_needs_the_defense_in_the_loop(self) -> None:
        self.assertEqual(parse_args(["--images", "a", "--labels", "b"]).combine, "sum")  # default = v1 behaviour
        with self.assertRaises(SystemExit):
            parse_args(["--images", "a", "--labels", "b", "--combine", "orthogonal"])


class PlateauScheduleTest(unittest.TestCase):
    """--plateau-patience etc.: run until more steps stop helping, with one step-size cut (adaptive_v2)."""

    def test_off_by_default(self) -> None:
        args = parse_args(["--images", "a", "--labels", "b"])
        self.assertEqual((args.plateau_patience, args.plateau_min_delta, args.lr_decays, args.lr_decay_factor,
                          args.min_steps), (0, 0.005, 1, 0.5, 0))
        s = PlateauSchedule(0)
        s.start(0.1)
        self.assertEqual([s.update(k, 0.1) for k in range(1, 20)], ["continue"] * 19)

    def test_a_gain_of_at_least_min_delta_counts_as_progress(self) -> None:
        s = PlateauSchedule(1, min_delta=0.005, max_decays=0)
        s.start(0.2)
        self.assertEqual(s.update(1, 0.205), "continue")  # exactly min_delta better: progress
        self.assertEqual(s.update(2, 0.209), "stop")  # 0.004 better than the best is not progress

    def test_halves_once_then_stops(self) -> None:
        s = PlateauSchedule(2, max_decays=1)
        s.start(0.3)
        self.assertEqual([s.update(k, 0.3) for k in (500, 1000, 1500, 2000)], ["continue", "decay", "continue", "stop"])
        self.assertEqual(s.state_dict()["stopped"], 2000)

    def test_waits_for_min_step(self) -> None:
        s = PlateauSchedule(2, max_decays=1, min_step=2500)
        s.start(0.3)
        self.assertEqual([s.update(k, 0.3) for k in (500, 1000, 1500, 2000, 2500)],
                         ["continue", "continue", "continue", "continue", "decay"])

    def test_adaptive_v1_curve_halves_at_step_4000(self) -> None:
        # adaptive_A's real validation gains under sac_ft_n0 (Colab, 2026-11-26), steps 0-4000
        curve = [0.1951, 0.2287, 0.2605, 0.2526, 0.2676, 0.2694, 0.2649, 0.2667]
        s = PlateauSchedule(3, min_delta=0.005, max_decays=1, min_step=2500)
        s.start(-0.0443)
        actions = [s.update(500 * (k + 1), g) for k, g in enumerate(curve)]
        self.assertEqual(actions, ["continue"] * 7 + ["decay"])

    def test_state_survives_a_resume(self) -> None:
        s = PlateauSchedule(3, max_decays=1)
        s.start(0.1)
        s.update(500, 0.1)
        t = PlateauSchedule(3, max_decays=1)
        t.load_state_dict(s.state_dict())
        self.assertEqual(t.state_dict(), s.state_dict())
        self.assertEqual([t.update(k, 0.1) for k in (1000, 1500)], ["continue", "decay"])

    def test_a_resumed_run_with_more_cuts_allowed_keeps_cutting(self) -> None:
        # adaptive_v3 continues v2_A_orth (one cut used, best at its last check) with --lr-decays 3
        s = PlateauSchedule(3, min_delta=0.005, max_decays=3, min_step=6000)
        s.load_state_dict({"best": 0.1651, "bad": 0, "decays": 1, "stopped": None})
        actions = [s.update(6000 + 500 * k, 0.16) for k in range(1, 10)]
        self.assertEqual(actions, ["continue", "continue", "decay"] * 2 + ["continue", "continue", "stop"])
        self.assertEqual(s.state_dict(), {"best": 0.1651, "bad": 3, "decays": 3, "stopped": 10500})


class ValidationPatchesTest(unittest.TestCase):
    """--save-val-patches: keep the patch of every validation check (adaptive_v3 picks among them)."""

    def test_off_by_default(self) -> None:
        self.assertFalse(parse_args(["--images", "a", "--labels", "b"]).save_val_patches)
        self.assertTrue(parse_args(["--images", "a", "--labels", "b", "--save-val-patches"]).save_val_patches)

    def test_save_val_patch_names_the_file_after_its_step(self) -> None:
        import tempfile
        from pathlib import Path

        from experiments.universal_patch import save_png, save_val_patch

        patch = torch.rand(3, 8, 8)
        with tempfile.TemporaryDirectory() as d:
            path = save_val_patch(patch, Path(d), 1500)
            self.assertEqual(path, Path(d) / "patch_step001500.png")
            save_png(patch, Path(d) / "ref.png")
            self.assertEqual(path.read_bytes(), (Path(d) / "ref.png").read_bytes())

    def test_main_keeps_every_check_only_when_asked(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock

        import cv2

        import experiments.universal_patch as up

        class FakeHandle:  # differentiable stand-in for the detector: person logit = mean pixel brightness
            end2end = False

            def __init__(self, weights: str, device: str) -> None:
                pass

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                return x.mean(dim=1, keepdim=True).flatten(2).expand(-1, 80, -1)

        class FakeScorer:  # finds nobody
            def __init__(self, weights: str, device: str) -> None:
                self.yolo = None

            def persons(self, rgb_uint8: np.ndarray) -> np.ndarray:
                return np.zeros((0, 4))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("train", "val"):
                (root / name / "images").mkdir(parents=True)
                (root / name / "labels").mkdir()
                for k in range(2):
                    cv2.imwrite(str(root / name / "images" / f"{k}.png"), np.full((64, 48, 3), 90 + 40 * k, np.uint8))
                    (root / name / "labels" / f"{k}.txt").write_text("0 0.5 0.5 0.5 0.8\n")
            base = ["--train-set", str(root / "train"), "--val-set", str(root / "val"), "--targets", "gt",
                    "--loss", "topk", "--patch-px", "8", "--steps", "4", "--val-every", "2", "--batch-size", "2",
                    "--device", "cpu", "--output-dir", str(root / "runs")]
            with mock.patch.object(up, "Handle", FakeHandle), mock.patch.object(up, "Scorer", FakeScorer):
                up.main([*base, "--run-name", "plain"])
                up.main([*base, "--run-name", "kept", "--save-val-patches"])
            self.assertEqual(sorted(p.name for p in (root / "runs" / "plain").glob("patch_step*.png")), [])
            self.assertEqual(sorted(p.name for p in (root / "runs" / "kept").glob("patch_step*.png")),
                             ["patch_step000000.png", "patch_step000002.png", "patch_step000004.png"])
            # adaptive_v3 continues finished adaptive_v2 runs: same folder, --resume and a higher --steps
            with mock.patch.object(up, "Handle", FakeHandle), mock.patch.object(up, "Scorer", FakeScorer):
                up.main([*base, "--steps", "8", "--run-name", "kept", "--save-val-patches", "--resume"])
            run = root / "runs" / "kept"
            hist = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
            self.assertEqual([h["step"] for h in hist if "val" in h], [0, 2, 4, 6, 8])  # appended, not restarted
            self.assertEqual(sorted(p.name for p in run.glob("patch_step*.png"))[-2:],
                             ["patch_step000006.png", "patch_step000008.png"])
            self.assertEqual(json.loads((run / "config.json").read_text())["steps"], 8)


if __name__ == "__main__":
    unittest.main()

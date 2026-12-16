"""--optimizer rs: gradient-free random search on the universal patch (Sparse-RS / Square Attack)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import experiments.universal_patch as up
from experiments.universal_patch import (
    anchor_centers,
    boxmax_loss,
    parse_args,
    paste,
    person_logits,
    rs_alpha,
    rs_batch_loss,
    rs_build_batch,
    rs_period,
    rs_propose,
    rs_side,
    rs_try,
    total_variation,
)

BASE = ["--images", "a", "--labels", "b"]


def rs_args(*extra: str):
    return parse_args([*BASE, "--optimizer", "rs", "--lr-decays", "0", *extra])


class FakeHandle:
    """Stand-in detector: person logit of each 20 px cell = its mean pixel brightness."""

    end2end = False

    def __init__(self, weights: str = "", device: str = "cpu") -> None:
        pass

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        cells = F.avg_pool2d(x.mean(dim=1, keepdim=True), 20)  # (B,1,32,32)
        return cells.flatten(2).expand(-1, 80, -1)

    def centers(self) -> torch.Tensor:
        return anchor_centers([torch.zeros(1, 1, 32, 32)], 640)


class FakeScorer:  # finds nobody
    def __init__(self, weights: str = "", device: str = "cpu") -> None:
        self.yolo = None

    def persons(self, rgb_uint8: np.ndarray) -> np.ndarray:
        return np.zeros((0, 4))


def fake_train(n: int = 6) -> list[dict]:
    items = []
    for k in range(n):
        img = np.full((640, 640, 3), 60 + 20 * k, np.uint8)
        box = np.array([[100 + 10 * k, 80, 300 + 10 * k, 480], [400, 100 + 5 * k, 560, 500]], np.float32)
        items.append({"name": f"{k}.png", "img": img, "boxes": box, "targets": box})
    return items


def batch_args(*extra: str):
    return rs_args("--rs-batch", "3", "--noise", "0.2", "--rot-max", "15", "--bright", "0.1", "--contrast",
                   "0.2", "--patch-px", "16", *extra)


def same_batch(a: dict, b: dict) -> bool:
    return (a["spots"] == b["spots"] and a["pseeds"] == b["pseeds"]
            and all(np.array_equal(x, y) for x, y in zip(a["pboxes"], b["pboxes"], strict=True))
            and all(torch.equal(x, y) for x, y in zip(a["imgs"], b["imgs"], strict=True)))


class RsScheduleTest(unittest.TestCase):
    def test_square_attack_stages_at_every_boundary(self) -> None:
        # steps = 10000: step == i. alpha_init 0.512 -> exact powers of two
        want = {10: 1, 11: 2, 50: 2, 51: 4, 200: 4, 201: 8, 500: 8, 501: 16, 1000: 16, 1001: 32, 2000: 32,
                2001: 64, 4000: 64, 4001: 128, 6000: 128, 6001: 256, 8000: 256, 8001: 512, 10000: 512, 1: 1}
        for step, div in want.items():
            self.assertEqual(rs_alpha(step, 10000, 0.512), 0.512 / div, f"step {step}")

    def test_rescales_to_other_run_lengths(self) -> None:
        self.assertEqual(rs_alpha(1, 20000, 0.3), 0.3)  # i = 0
        self.assertEqual(rs_alpha(20, 20000, 0.3), 0.3)  # i = 10
        self.assertEqual(rs_alpha(22, 20000, 0.3), 0.15)  # i = 11
        self.assertEqual(rs_alpha(1, 100, 0.3), 0.3 / 4)  # i = 100
        self.assertEqual(rs_alpha(5, 100, 0.3), 0.3 / 8)  # i = 500
        self.assertEqual(rs_alpha(6, 100, 0.3), 0.3 / 16)  # i = 600
        self.assertEqual(rs_alpha(80, 100, 0.3), 0.3 / 256)  # i = 8000
        self.assertEqual(rs_alpha(81, 100, 0.3), 0.3 / 512)
        self.assertEqual(rs_alpha(100, 100, 0.3), 0.3 / 512)

    def test_alpha_only_ever_shrinks_and_follows_alpha_init(self) -> None:
        a = [rs_alpha(s, 500, 0.4) for s in range(1, 501)]
        self.assertTrue(all(x >= y for x, y in zip(a, a[1:], strict=False)))
        self.assertEqual((a[0], a[-1]), (0.4 / 2, 0.4 / 512))  # step 1 of 500 is i = 20
        self.assertEqual(rs_alpha(1, 10000, 0.1), 0.1)

    def test_side_is_sqrt_alpha_times_patch_with_clamps(self) -> None:
        self.assertEqual(rs_side(0.3, 300), 164)  # round(0.5477 * 300)
        self.assertEqual(rs_side(0.25, 100), 50)
        self.assertEqual(rs_side(0.3 / 512, 300), 7)  # round(0.0242 * 300 = 7.26)
        self.assertEqual(rs_side(1e-9, 300), 1)  # never below one pixel
        self.assertEqual(rs_side(1.0, 300), 300)
        self.assertEqual(rs_side(4.0, 300), 300)  # never above the patch
        self.assertEqual(rs_side(2.0, 7), 7)

    def test_period_is_one_based_step_over_resample(self) -> None:
        self.assertEqual([rs_period(s, 4) for s in range(1, 10)], [0, 0, 0, 0, 1, 1, 1, 1, 2])


class RsProposalTest(unittest.TestCase):
    def test_only_one_square_inside_the_patch_changes_to_a_cube_corner(self) -> None:
        patch = torch.rand(3, 20, 20)
        before = patch.clone()
        seen_tops, seen_lefts, colours = set(), set(), set()
        for seed in range(200):
            cand = rs_propose(patch, 6, np.random.default_rng(seed))
            self.assertTrue(torch.equal(patch, before))  # the input is not touched
            changed = (cand != patch).any(dim=0)
            ys, xs = torch.nonzero(changed, as_tuple=True)
            top, left = int(ys.min()), int(xs.min())
            self.assertLessEqual(int(ys.max()), 19)
            self.assertLessEqual(int(xs.max()), 19)
            sq = cand[:, top : top + 6, left : left + 6]
            self.assertEqual(tuple(sq.shape), (3, 6, 6))
            colour = sq[:, 0, 0]
            self.assertTrue(bool(((colour == 0) | (colour == 1)).all()))
            self.assertTrue(bool((sq == colour[:, None, None]).all()))  # the whole square, all 3 channels
            outside = torch.ones(20, 20, dtype=torch.bool)
            outside[top : top + 6, left : left + 6] = False
            self.assertTrue(torch.equal(cand[:, outside], patch[:, outside]))
            seen_tops.add(top)
            seen_lefts.add(left)
            colours.add(tuple(int(c) for c in colour))
        self.assertEqual((min(seen_tops), max(seen_tops), min(seen_lefts), max(seen_lefts)), (0, 14, 0, 14))
        self.assertEqual(len(colours), 8)  # every corner of the RGB cube shows up

    def test_full_size_square_covers_the_whole_patch_and_side_one_is_a_pixel(self) -> None:
        patch = torch.full((3, 5, 5), 0.5)
        whole = rs_propose(patch, 5, np.random.default_rng(0))
        self.assertEqual(len({tuple(whole[:, y, x].tolist()) for y in range(5) for x in range(5)}), 1)
        dot = rs_propose(patch, 1, np.random.default_rng(0))
        self.assertEqual(int((dot != 0.5).any(dim=0).sum()), 1)

    def test_uses_the_given_rng_in_a_fixed_order(self) -> None:
        patch = torch.zeros(3, 10, 10)
        a = rs_propose(patch, 4, np.random.default_rng(5))
        b = rs_propose(patch, 4, np.random.default_rng(5))
        self.assertTrue(torch.equal(a, b))
        g = np.random.default_rng(5)
        top, left = int(g.integers(0, 7)), int(g.integers(0, 7))
        colour = g.integers(0, 2, size=3)
        want = torch.zeros(3, 10, 10)
        want[:, top : top + 4, left : left + 4] = torch.as_tensor(colour, dtype=torch.float32)[:, None, None]
        self.assertTrue(torch.equal(a, want))


class RsAcceptRuleTest(unittest.TestCase):
    def run_try(self, cand_total: float, cur_total: float = 1.0):
        patch = torch.full((3, 8, 8), 0.5)
        got, loss, ok = rs_try(patch, (cur_total, 0.5, 0.1), 3, np.random.default_rng(0),
                               lambda c: (cand_total, 0.25, 0.2))
        return patch, got, loss, ok

    def test_strictly_lower_is_accepted(self) -> None:
        patch, got, loss, ok = self.run_try(0.9)
        self.assertTrue(ok)
        self.assertFalse(torch.equal(got, patch))
        self.assertEqual(loss, (0.9, 0.25, 0.2))

    def test_equal_is_rejected(self) -> None:
        patch, got, loss, ok = self.run_try(1.0)
        self.assertFalse(ok)
        self.assertTrue(torch.equal(got, patch))
        self.assertEqual(loss, (1.0, 0.5, 0.1))

    def test_higher_is_rejected(self) -> None:
        patch, got, loss, ok = self.run_try(1.5)
        self.assertFalse(ok)
        self.assertTrue(torch.equal(got, patch))
        self.assertEqual(loss[0], 1.0)

    def test_the_total_decides_not_the_det_part(self) -> None:
        _, _, ok = rs_try(torch.zeros(3, 4, 4), (1.0, 0.9, 0.1), 2, np.random.default_rng(0),
                             lambda c: (1.2, 0.1, 1.1))  # det much lower but total higher
        self.assertFalse(ok)


class RsBatchTest(unittest.TestCase):
    def test_same_seed_and_period_give_the_same_batch(self) -> None:
        args, train = batch_args("--seed", "3"), fake_train()
        first = rs_build_batch(train, args, 2, "cpu")
        np.random.default_rng(99).random(10)  # unrelated random state must not matter
        torch.manual_seed(1234)
        torch.rand(5)
        second = rs_build_batch(train, args, 2, "cpu")
        self.assertTrue(same_batch(first, second))
        self.assertEqual(len(first["imgs"]), 3)
        self.assertEqual(len(set(first["pseeds"])), 3)

    def test_the_next_period_and_another_seed_give_other_batches(self) -> None:
        args, train = batch_args("--seed", "3"), fake_train()
        k2 = rs_build_batch(train, args, 2, "cpu")
        self.assertFalse(same_batch(k2, rs_build_batch(train, args, 3, "cpu")))
        self.assertFalse(same_batch(k2, rs_build_batch(train, args, 1, "cpu")))
        other = rs_build_batch(train, batch_args("--seed", "4"), 2, "cpu")
        self.assertNotEqual(k2["pseeds"], other["pseeds"])

    def test_batch_follows_the_documented_generator(self) -> None:
        args, train = batch_args("--seed", "5"), fake_train()
        batch = rs_build_batch(train, args, 4, "cpu")
        prng = np.random.default_rng([5, 7919, 4])
        idx = prng.choice(len(train), size=3, replace=False)
        for pos, i in enumerate(idx):
            spots = up.placements(train[i]["targets"], args.patch_scale, min_person_px=args.min_person_px,
                                  scale_jitter=args.scale_jitter, pos_jitter=args.pos_jitter, rng=prng)
            self.assertEqual(batch["spots"][pos], spots)
            self.assertEqual(batch["pseeds"][pos], int(prng.integers(2**31)))
            self.assertTrue(torch.equal(batch["imgs"][pos], up.to_tensor(train[i]["img"], "cpu")))

    def test_batch_is_capped_by_the_training_set_and_drops_small_people(self) -> None:
        train = fake_train(2)
        train[0]["targets"] = np.array([[0, 0, 10, 30], [100, 100, 200, 300]], np.float32)  # first is 30 px tall
        batch = rs_build_batch(train, batch_args("--rs-batch", "30"), 0, "cpu")
        self.assertEqual(len(batch["imgs"]), 2)
        for spots, pboxes in zip(batch["spots"], batch["pboxes"], strict=True):
            self.assertEqual(len(spots), len(pboxes))
        self.assertIn(1, [len(s) for s in batch["spots"]])

    def test_evaluating_a_patch_twice_gives_the_identical_loss_noise_included(self) -> None:
        args = batch_args("--seed", "1", "--tv-weight", "0.05")
        batch = rs_build_batch(fake_train(), args, 0, "cpu")
        patch = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(0))
        first = rs_batch_loss(patch, batch, FakeHandle(), args)
        torch.manual_seed(777)  # whatever the global RNG did in between
        torch.rand(100)
        self.assertEqual(rs_batch_loss(patch, batch, FakeHandle(), args), first)
        other = rs_batch_loss(1 - patch, batch, FakeHandle(), args)
        self.assertNotEqual(other[1], first[1])  # the loss does respond to the patch
        # the random transforms matter: dropping the noise changes the loss
        quiet = batch_args("--seed", "1", "--tv-weight", "0.05", "--noise", "0")
        self.assertNotEqual(rs_batch_loss(patch, batch, FakeHandle(), quiet)[1], first[1])

    def test_each_photo_restarts_the_torch_noise_stream_from_its_own_seed(self) -> None:
        args = batch_args("--seed", "2", "--rot-max", "0", "--bright", "0", "--contrast", "0")
        batch = rs_build_batch(fake_train(), args, 0, "cpu")
        seen = []

        class Spy(FakeHandle):
            def __call__(self, x):
                seen.append(x.clone())
                return super().__call__(x)

        patch = torch.full((3, 16, 16), 0.5)
        rs_batch_loss(patch, batch, Spy(), args)
        for pos, (img, spots, pseed) in enumerate(zip(batch["imgs"], batch["spots"], batch["pseeds"], strict=True)):
            torch.manual_seed(pseed)
            want = paste(img, patch, spots, noise=args.noise, rng=np.random.default_rng(pseed))
            self.assertTrue(torch.equal(seen[0][pos], want))

    def test_loss_is_the_adam_objective_on_that_batch(self) -> None:
        for mode in ("boxmax", "topk", "hinge"):
            args = batch_args("--seed", "1", "--tv-weight", "0.07", "--loss", mode, "--hinge-margin", "-0.5")
            batch = rs_build_batch(fake_train(), args, 1, "cpu")
            patch = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(4))
            total, det, tv = rs_batch_loss(patch, batch, FakeHandle(), args)
            xs = []
            for img, spots, pseed in zip(batch["imgs"], batch["spots"], batch["pseeds"], strict=True):
                torch.manual_seed(pseed)
                xs.append(paste(img, patch, spots, rot_max=args.rot_max, bright=args.bright,
                                contrast=args.contrast, noise=args.noise, rng=np.random.default_rng(pseed)))
            h = FakeHandle()
            logits = person_logits(h(torch.stack(xs)))
            if mode == "boxmax":
                want = boxmax_loss(logits, h.centers(), batch["pboxes"], args.hinge_margin)
            else:
                want = up.det_loss(logits, mode, args.topk, args.hinge_margin)
            self.assertAlmostEqual(det, float(want), delta=1e-5 * max(1.0, abs(det)), msg=mode)
            self.assertAlmostEqual(tv, float(total_variation(patch)), places=6)
            self.assertAlmostEqual(total, det + 0.07 * tv, delta=1e-5 * max(1.0, abs(total)))
            self.assertGreater(det, 0.0)


class RsArgsTest(unittest.TestCase):
    def test_defaults_leave_adam_alone(self) -> None:
        args = parse_args(BASE)
        self.assertEqual((args.optimizer, args.rs_alpha_init, args.rs_batch, args.rs_resample),
                         ("adam", 0.3, 30, 2000))
        self.assertEqual(args.lr_decays, 1)  # the adam default is unchanged

    def test_rs_with_the_finder_defense_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args([*BASE, "--optimizer", "rs", "--lr-decays", "0", "--defense", "finder", "--finder-module",
                        "pf.py", "--sac-root", "sac", "--finder-ckpt", "w.pth"])

    def test_rs_with_lr_decays_is_refused_and_zero_is_fine(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args([*BASE, "--optimizer", "rs"])  # --lr-decays defaults to 1
        with self.assertRaises(SystemExit):
            parse_args([*BASE, "--optimizer", "rs", "--lr-decays", "2"])
        self.assertEqual(parse_args([*BASE, "--optimizer", "rs", "--lr-decays", "0"]).optimizer, "rs")
        parse_args([*BASE, "--lr-decays", "2"])  # adam keeps its decays

    def test_nonsense_rs_settings_are_refused(self) -> None:
        for bad in (["--rs-batch", "0"], ["--rs-resample", "0"], ["--rs-alpha-init", "0"], ["--rs-alpha-init", "1.5"]):
            with self.assertRaises(SystemExit, msg=str(bad)):
                rs_args(*bad)

    def test_help_names_the_papers(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
            parse_args(["--help"])
        text = " ".join(buf.getvalue().split()).replace("- ", "-")
        self.assertIn("Sparse-RS", text)
        self.assertIn("Square Attack", text)
        self.assertIn("--batch-size and --lr are unused in rs mode", text)


class RsEndToEndTest(unittest.TestCase):
    def make_data(self, root: Path) -> None:
        for name in ("train", "val"):
            (root / name / "images").mkdir(parents=True)
            (root / name / "labels").mkdir()
            for k in range(4):
                cv2.imwrite(str(root / name / "images" / f"{k}.png"), np.full((64, 48, 3), 4 * k, np.uint8))  # dark: the grey patch is the brightest
                (root / name / "labels" / f"{k}.txt").write_text("0 0.5 0.5 0.5 0.8\n")

    def base(self, root: Path, *extra: str) -> list[str]:
        return ["--train-set", str(root / "train"), "--val-set", str(root / "val"), "--targets", "gt",
                "--loss", "hinge", "--hinge-margin", "-3", "--patch-px", "16", "--steps", "12", "--val-every", "6",
                "--checkpoint-every", "6", "--device", "cpu", "--output-dir", str(root / "runs"), "--init", "grey",
                "--tv-weight", "0.001", "--noise", "0.03", "--seed", "0", *extra]

    def run_main(self, argv: list[str]) -> str:
        buf = io.StringIO()
        with (mock.patch.object(up, "Handle", FakeHandle), mock.patch.object(up, "Scorer", FakeScorer),
              contextlib.redirect_stdout(buf)):
            up.main(argv)
        return buf.getvalue()

    def rs_flags(self, *extra: str) -> list[str]:
        return ["--optimizer", "rs", "--lr-decays", "0", "--rs-batch", "2", "--rs-resample", "4",
                "--rs-alpha-init", "0.3", "--seed", "1", *extra]

    def test_rs_run_logs_checkpoints_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_data(root)
            periods: list[int] = []
            oks: list[bool] = []
            real_build, real_try, real_loss = up.rs_build_batch, up.rs_try, up.rs_batch_loss
            current: dict = {}
            argv = [*self.base(root), *self.rs_flags(), "--run-name", "r"]
            targs = parse_args(argv)

            def spy_build(train, args, period, device):
                periods.append(period)
                current["batch"] = real_build(train, args, period, device)
                return current["batch"]

            def spy_loss(patch, batch, handle, args):
                self.assertFalse(patch.requires_grad)  # rs mode keeps no gradient on the patch (or candidates)
                return real_loss(patch, batch, handle, args)

            def spy_try(patch, loss, side, rng, loss_fn):
                # the loss carried between steps is the true loss of the current patch on the current batch
                true = real_loss(patch, current["batch"], FakeHandle(), targs)
                self.assertAlmostEqual(loss[0], true[0], places=6)
                got = real_try(patch, loss, side, rng, loss_fn)
                oks.append(got[2])
                return got

            with (mock.patch.object(up, "rs_build_batch", spy_build), mock.patch.object(up, "rs_try", spy_try),
                  mock.patch.object(up, "rs_batch_loss", spy_loss)):
                out = self.run_main(argv)
            self.assertEqual(periods, [0, 1, 2])  # steps 1-4, 5-8, 9-12
            run = root / "runs" / "r"
            hist = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines()]
            rows = [h for h in hist if "alpha" in h]
            self.assertEqual([h["step"] for h in rows], [1, 10])
            self.assertEqual(rows[0]["alpha"], round(rs_alpha(1, 12, 0.3), 6))
            self.assertEqual(rows[1]["alpha"], round(rs_alpha(10, 12, 0.3), 6))
            for h in rows:
                self.assertEqual(set(h), {"step", "det", "tv", "alpha", "accept"})
                self.assertTrue(0.0 <= h["accept"] <= 1.0)
            self.assertEqual([h["step"] for h in hist if "val" in h], [0, 6, 12])
            self.assertIn("alpha", out)
            ck = torch.load(run / "checkpoint.pt", map_location="cpu")
            self.assertIsNone(ck["opt"])
            self.assertEqual(ck["step"], 12)
            self.assertEqual(set(ck["rs"]), {"proposed", "accepted"})
            self.assertEqual(ck["rs"]["proposed"], 12)
            self.assertEqual(ck["rs"]["accepted"], sum(oks))  # every kept square counted, nothing else
            self.assertEqual(len(oks), 12)
            self.assertGreater(sum(oks), 0)
            # the rate is over the last 100 proposals (all 10 so far), not a shorter window
            self.assertNotEqual(sum(oks[:10]) / 10, sum(oks[5:10]) / 5, "pick another --seed: window not told apart")
            self.assertEqual(rows[1]["accept"], round(sum(oks[:10]) / 10, 4))
            self.assertEqual(rows[0]["accept"], float(oks[0]))
            # grey start: every pixel is still grey or a cube corner, and some squares were kept
            p = ck["patch"]
            self.assertTrue(bool(((p == 0.5) | (p == 0) | (p == 1)).all()))
            self.assertTrue(bool((p != 0.5).any()))
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["schedule"], {"best": summary["schedule"]["best"], "bad": 0, "decays": 0,
                                                   "stopped": None, "alpha_final": rs_alpha(12, 12, 0.3),
                                                   "proposed": 12, "accepted": ck["rs"]["accepted"]})
            self.assertNotIn("lr_final", summary["schedule"])
            self.assertEqual(summary["config"]["optimizer"], "rs")
            self.assertEqual(summary["config"]["rs_batch"], 2)
            self.assertTrue((run / "patch_best.png").exists() and (run / "patch_last.png").exists())

            periods.clear()
            argv2 = [*self.base(root), "--resume", *self.rs_flags(), "--run-name", "r", "--steps", "15"]
            targs = parse_args(argv2)
            with (mock.patch.object(up, "rs_build_batch", spy_build), mock.patch.object(up, "rs_try", spy_try),
                  mock.patch.object(up, "rs_batch_loss", spy_loss)):
                out2 = self.run_main(argv2)
            self.assertIn("resumed at step 12", out2)
            self.assertEqual(periods, [3])  # step 13 starts period 3 (rebuilt, not carried over)
            ck2 = torch.load(run / "checkpoint.pt", map_location="cpu")
            self.assertEqual(ck2["step"], 15)
            self.assertEqual(ck2["rs"]["proposed"], 15)  # the counts carried over
            self.assertGreaterEqual(ck2["rs"]["accepted"], ck["rs"]["accepted"])
            self.assertIsNone(ck2["opt"])
            hist2 = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines()]
            self.assertEqual([h["step"] for h in hist2 if "alpha" in h], [1, 10])  # appended, not restarted
            self.assertEqual([h["step"] for h in hist2 if "val" in h], [0, 6, 12, 15])
            summary2 = json.loads((run / "summary.json").read_text())
            self.assertEqual((summary2["schedule"]["proposed"], summary2["schedule"]["alpha_final"]),
                             (15, rs_alpha(15, 15, 0.3)))

    def test_plateau_may_stop_an_rs_run(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_data(root)
            out = self.run_main([*self.base(root, "--plateau-patience", "1"), *self.rs_flags(), "--run-name", "p"])
            self.assertIn("plateau: stopping", out)  # the fake scorer never improves: first check stops it
            run = root / "runs" / "p"
            ck = torch.load(run / "checkpoint.pt", map_location="cpu")
            self.assertEqual((ck["step"], ck["rs"]["proposed"]), (6, 6))
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["schedule"]["stopped"], 6)
            self.assertEqual(summary["schedule"]["alpha_final"], rs_alpha(6, 12, 0.3))

    def test_resume_refuses_a_checkpoint_of_the_other_optimizer(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_data(root)
            adam = ["--batch-size", "2", "--run-name"]
            self.run_main([*self.base(root, "--steps", "2", "--val-every", "2", "--checkpoint-every", "2"),
                           *adam, "a"])
            ck = torch.load(root / "runs" / "a" / "checkpoint.pt", map_location="cpu")
            self.assertIsNotNone(ck["opt"])
            self.assertNotIn("rs", ck)  # the adam checkpoint is unchanged
            with self.assertRaises(SystemExit) as cm:
                self.run_main([*self.base(root, "--resume"), *self.rs_flags(), "--run-name", "a"])
            self.assertIn("adam", str(cm.exception))
            self.run_main([*self.base(root, "--steps", "2", "--val-every", "2", "--checkpoint-every", "2"),
                           *self.rs_flags(), "--run-name", "r"])
            with self.assertRaises(SystemExit) as cm:
                self.run_main([*self.base(root, "--resume", "--steps", "4"), *adam, "r"])
            self.assertIn("rs", str(cm.exception))
            # the matching optimizer still resumes
            out = self.run_main([*self.base(root, "--resume", "--steps", "4", "--val-every", "2",
                                            "--checkpoint-every", "2"), *adam, "a"])
            self.assertIn("resumed at step 2", out)


if __name__ == "__main__":
    unittest.main()

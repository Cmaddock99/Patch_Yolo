from __future__ import annotations

import math
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.defense_in_loop import FinderErase, evasion_loss, load_finder_module

ROOT = Path(__file__).resolve().parents[2]
YBT_FINDER = Path(os.environ.get("YBT_PATCH_FINDER", ROOT.parent / "YOLO-Bad-Triangle/src/lab/defenses/patch_finder.py"))
SAC_ROOT = Path(os.environ.get("SAC_ROOT", "~/third_party/SegmentAndComplete")).expanduser()


class BoxNet(torch.nn.Module):
    """Stands in for a patch finder: high logits inside one box, low elsewhere (no input dependence)."""

    def __init__(self, box: tuple[int, int, int, int] | None) -> None:
        super().__init__()
        self.box = box

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full((x.shape[0], 1, *x.shape[-2:]), -8.0)
        if self.box is not None:
            top, left, bottom, right = self.box
            out[..., top:bottom, left:right] = 8.0
        return out + 0.0 * x[:, :1]  # keeps the graph so callers can backprop


class RedNet(torch.nn.Module):
    """Logits rise with the red channel, so the finder output depends on the input."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 6.0 * (x[:, :1] - 0.5)


class HoleNet(BoxNet):
    """A BoxNet that misses a hole in the middle of its box."""

    def __init__(self, box: tuple[int, int, int, int], hole: tuple[int, int, int, int]) -> None:
        super().__init__(box)
        self.hole = hole

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        top, left, bottom, right = self.hole
        out[..., top:bottom, left:right] = -8.0
        return out


@unittest.skipUnless(YBT_FINDER.is_file(), "YBT patch_finder.py not found next to this repo")
class FinderEraseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pf = load_finder_module(YBT_FINDER)
        rng = np.random.default_rng(0)
        self.img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)

    def make(self, net: torch.nn.Module, **kw) -> FinderErase:
        return FinderErase(net, self.pf, **kw)

    def test_training_forward_equals_the_exact_numpy_defense(self) -> None:
        for complete, dilate in (("none", 0), ("bbox", 3)):
            d = self.make(BoxNet((10, 20, 30, 44)), complete=complete, dilate_px=dilate)
            x = torch.from_numpy(self.img).permute(2, 0, 1).float().div(255)[None]
            defended, z, m_hard = d.defend(x)
            expected, mask = d.erase_numpy(self.img)
            got = (defended[0].detach().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(m_hard[0, 0].numpy() > 0, mask > 0)
            self.assertTrue(mask[15, 25] and not mask[40, 5])
            self.assertEqual(tuple(z.shape), (1, 1, 48, 64))

    def test_square_completion_forward_equals_the_exact_numpy_defense(self) -> None:
        # The finder marks a 24 px patch but misses a 10 px hole; square completion (YBT) fills it.
        img = np.random.default_rng(1).integers(0, 256, (64, 72, 3), dtype=np.uint8)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255)[None]
        net = HoleNet((8, 10, 32, 34), (15, 17, 25, 27))
        marked = self.make(net, complete="none", close_px=0)
        self.assertFalse(marked.erase_numpy(img)[1][20, 22])
        d = self.make(net, complete="square", close_px=0)
        defended, _z, m_hard = d.defend(x)
        expected, mask = d.erase_numpy(img)
        got = (defended[0].detach().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(m_hard[0, 0].numpy() > 0, mask > 0)
        self.assertTrue(mask[20, 22] and mask[8:32, 10:34].all())
        self.assertEqual(d.settings()["complete"], "square")

    def test_gradient_reaches_completed_pixels_through_the_finder(self) -> None:
        # Pixels the finder missed but completion erased get gradient through the finder output
        # (straight-through, as for marked pixels), and none through the direct path.
        img = np.full((64, 64, 3), 60, np.uint8)
        img[8:32, 8:32, 0] = 255  # a red square the RedNet finder marks ...
        img[15:25, 15:25, 0] = 40  # ... except a dark hole in its middle
        d = self.make(RedNet(), threshold=0.5, min_area_px=4, close_px=0, complete="square")
        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255)[None].requires_grad_(True)
        defended, _z, m_hard = d.defend(x)
        self.assertTrue(bool(m_hard[0, 0, 20, 20]))  # the hole was erased by completion
        defended.sum().backward()
        g = x.grad[0]
        self.assertEqual(float(g[1:, 20, 20].abs().sum()), 0.0)
        self.assertNotEqual(float(g[0, 20, 20]), 0.0)

    def test_nothing_found_is_identity_up_to_uint8_rounding(self) -> None:
        d = self.make(BoxNet(None))
        x = torch.rand(1, 3, 20, 30, requires_grad=True)
        defended, _, m_hard = d.defend(x)
        self.assertEqual(float(m_hard.sum()), 0.0)
        np.testing.assert_allclose(defended.detach().numpy(), (x.detach() * 255).round().numpy() / 255, atol=1e-6)
        defended.sum().backward()
        np.testing.assert_allclose(x.grad.numpy(), np.ones((1, 3, 20, 30)))  # identity gradient
        out, mask = d.erase_numpy(self.img)
        np.testing.assert_array_equal(out, self.img)
        self.assertFalse(mask.any())

    def test_gradient_reaches_masked_pixels_only_through_the_finder(self) -> None:
        img = np.full((40, 40, 3), 60, np.uint8)
        img[10:26, 12:28, 0] = 255  # a red square the RedNet finder marks
        d = self.make(RedNet(), threshold=0.5, min_area_px=4, close_px=0)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255)[None].requires_grad_(True)
        defended, _z, m_hard = d.defend(x)
        self.assertTrue(bool(m_hard[0, 0, 18, 20]) and not bool(m_hard[0, 0, 2, 2]))
        defended.sum().backward()
        g = x.grad[0]
        np.testing.assert_allclose(g[:, 2, 2].numpy(), [1.0, 1.0, 1.0], atol=1e-6)  # untouched pixel: direct
        self.assertEqual(float(g[1:, 18, 20].abs().sum()), 0.0)  # erased pixel: no direct path
        self.assertNotEqual(float(g[0, 18, 20]), 0.0)  # ... but the finder (red channel) still gets one

    def test_activation_checkpointing_does_not_change_the_gradient(self) -> None:
        img = np.full((40, 40, 3), 60, np.uint8)
        img[10:26, 12:28, 0] = 230
        grads = []
        for checkpoint in (True, False):
            d = self.make(RedNet(), threshold=0.5, min_area_px=4, close_px=0)
            d.checkpoint = checkpoint
            x = torch.from_numpy(img).permute(2, 0, 1).float().div(255)[None].requires_grad_(True)
            defended, z, _ = d.defend(x)
            (defended.square().sum() + z.sum()).backward()
            grads.append(x.grad.clone())
        torch.testing.assert_close(grads[0], grads[1])

    def test_bad_settings_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.make(BoxNet(None), complete="hull")
        with self.assertRaises(ValueError):
            self.make(BoxNet(None), threshold=1.0)
        with self.assertRaises(ValueError):
            self.make(BoxNet(None)).defend(torch.zeros(2, 3, 8, 8))

    @unittest.skipUnless((SAC_ROOT / "ckpts" / "coco_at.pth").is_file(), "SegmentAndComplete clone not found")
    def test_real_sac_finder_loads_records_provenance_and_backprops_on_odd_sizes(self) -> None:
        d = FinderErase.from_files(YBT_FINDER, SAC_ROOT, SAC_ROOT / "ckpts" / "coco_at.pth", threshold=0.5)
        self.assertEqual(len(d.settings()["finder_checkpoint_sha256"]), 64)
        self.assertEqual(d.settings()["complete"], "none")
        x = torch.rand(1, 3, 61, 83, requires_grad=True)
        defended, z, _ = d.defend(x)
        self.assertEqual(tuple(z.shape[-2:]), (61, 83))
        (defended.sum() + z.sum()).backward()
        self.assertGreater(float(x.grad.abs().sum()), 0.0)

    def _photos(self) -> list[np.ndarray]:
        """Three sizes; the RedNet finder marks the red squares of the first two, nothing in the third."""
        photos = []
        for h, w, square in ((40, 40, (10, 26, 12, 28)), (52, 36, (5, 20, 4, 30)), (30, 44, None)):
            img = np.full((h, w, 3), 60, np.uint8)
            if square:
                top, bottom, left, right = square
                img[top:bottom, left:right, 0] = 230
            photos.append(img)
        return photos

    def _run(self, d: FinderErase, many: bool, workers: int | None = None) -> list[tuple]:
        xs = [torch.from_numpy(p).permute(2, 0, 1).float().div(255)[None].requires_grad_(True) for p in self._photos()]
        outs = d.defend_many(xs, workers=workers) if many else [d.defend(x) for x in xs]
        sum(defended.square().sum() + z.sum() for defended, z, _ in outs).backward()
        return [(o[0].detach(), o[1].detach(), o[2], x.grad.clone()) for o, x in zip(outs, xs, strict=True)]

    def test_defend_many_equals_defending_photo_by_photo(self) -> None:
        d = self.make(RedNet(), threshold=0.5, min_area_px=4, close_px=0)
        one_by_one, together = self._run(d, many=False), self._run(d, many=True)
        self.assertTrue(bool(one_by_one[0][2].any()) and not bool(one_by_one[2][2].any()))
        for a, b in zip(one_by_one, together, strict=True):
            for got, want in zip(b, a, strict=True):
                self.assertTrue(torch.equal(got, want))  # outputs, logits, masks and gradients

    def test_defend_many_gives_the_same_result_with_more_threads(self) -> None:
        d = self.make(RedNet(), threshold=0.5, min_area_px=4, close_px=0)
        for a, b in zip(self._run(d, many=True, workers=1), self._run(d, many=True, workers=3), strict=True):
            for got, want in zip(b, a, strict=True):
                self.assertTrue(torch.equal(got, want))


class EvasionLossTest(unittest.TestCase):
    def test_hinge_below_threshold_minus_margin_on_patch_pixels_only(self) -> None:
        t = math.log(0.3 / 0.7) - 1.0  # logit(0.3) - margin 1
        z = torch.tensor([[t + 2.0, t - 5.0], [t + 4.0, 100.0]], requires_grad=True)
        where = torch.tensor([[1.0, 1.0], [1.0, 0.0]])  # the 100 is outside the patch
        loss = evasion_loss(z, where, 0.3, 1.0)
        self.assertAlmostEqual(float(loss.detach()), (2.0 + 0.0 + 4.0) / 3, places=5)
        loss.backward()
        np.testing.assert_allclose(z.grad.numpy(), [[1 / 3, 0.0], [1 / 3, 0.0]], atol=1e-6)
        self.assertEqual(float(evasion_loss(z, torch.zeros(2, 2), 0.3, 1.0).detach()), 0.0)


if __name__ == "__main__":
    unittest.main()

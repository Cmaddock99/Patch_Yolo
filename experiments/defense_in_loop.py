"""Defenses inside the patch-training loop, for adaptive attacks (2026-11-26).

An adaptive attacker trains the patch through the defense it will face. The defense here is YBT's
``learned_patch_recover``. A SAC-style U-Net marks the pixels it thinks belong to a patch. The
marked map is cleaned up (threshold, morphological close, connected components, area limits,
optional bounding-box or SAC square completion, and dilation) and the kept regions are painted over
with OpenCV inpainting. There are two views of that defense:

* ``FinderErase.erase_numpy`` runs it exactly as YBT does, uint8 in and uint8 out, through the same
  YBT functions. The trainer uses it for validation.
* ``FinderErase.defend`` is the training-time version. Its forward pass is the real defense: the
  image is rounded to uint8 levels, then the same hard mask and the same inpainting fill are
  applied. The backward pass uses three approximations (BPDA):
    - a straight-through estimator for the threshold and the post-processing, i.e. identity from
      the hard mask to the finder probability, as in SAC's ``ThresholdSTEFunction``;
    - the inpainting fill is treated as a constant;
    - the uint8 rounding is treated as identity.
  So gradients reach the patch two ways: directly, through the pixels the defense leaves alone,
  and through the finder's output.

``evasion_loss`` adds the second objective of a two-loss attack: push the finder's logits on the
pasted patch pixels below its threshold, minus a margin.

The finder code is YBT's ``src/lab/defenses/patch_finder.py``. It is loaded by file path, so the
two repositories stay independent and the trainer runs exactly the post-processing YBT scores with.
The SAC U-Net class comes from a SegmentAndComplete clone (``sac_root``). It is not vendored,
because that repository has no license.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

_MODULE_NAME = "_ybt_patch_finder"
COMPLETE_MODES = ("none", "bbox", "square")


def load_finder_module(path: Path) -> ModuleType:
    """Import YBT's ``patch_finder.py`` from its file (no YBT package imports needed)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"patch_finder.py not found at {path} (YBT src/lab/defenses/patch_finder.py)")
    module = sys.modules.get(_MODULE_NAME)
    if module is not None and getattr(module, "__file__", None) == str(path):
        return module
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def git_commit(folder: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def evasion_loss(z: torch.Tensor, paste_mask: torch.Tensor, threshold: float, margin: float) -> torch.Tensor:
    """Mean over pasted patch pixels of relu(finder logit - (logit(threshold) - margin)).

    ``z`` and ``paste_mask`` have the same spatial size (any leading dims). Zero once every patch
    pixel sits ``margin`` logits below the threshold."""
    total = paste_mask.sum()
    if float(total) <= 0:
        return z.sum() * 0.0
    return (paste_mask * F.relu(z - (logit(threshold) - margin))).sum() / total


class FinderErase:
    """YBT's ``learned_patch_recover`` defense, usable inside a training loop."""

    def __init__(
        self,
        net: torch.nn.Module,
        finder_module: ModuleType,
        *,
        threshold: float = 0.3,
        min_area_px: int = 16,
        max_area_frac: float = 0.25,
        complete: str = "none",
        close_px: int = 2,
        dilate_px: int = 0,
        inpaint_radius: float = 7.0,
        device: str = "cpu",
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        if complete not in COMPLETE_MODES:
            raise ValueError(f"complete must be one of {list(COMPLETE_MODES)}, got {complete!r}")
        if dilate_px < 0 or close_px < 0 or inpaint_radius <= 0:
            raise ValueError("dilate_px and close_px must be >= 0 and inpaint_radius > 0")
        self.net = net.eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.pf = finder_module
        self.threshold = float(threshold)
        self.min_area_px = int(min_area_px)
        self.max_area_frac = float(max_area_frac)
        self.complete = complete
        self.close_px = int(close_px)
        self.dilate_px = int(dilate_px)
        self.inpaint_radius = float(inpaint_radius)
        self.device = device
        self.checkpoint = True  # native images can be large: keep finder activations out of memory
        self.provenance: dict[str, Any] = {}

    @classmethod
    def from_files(
        cls,
        finder_module: Path,
        sac_root: Path,
        checkpoint: Path,
        *,
        device: str = "cpu",
        base_filter: int = 16,
        **settings: Any,
    ) -> FinderErase:
        pf = load_finder_module(finder_module)
        net = pf.load_patch_finder("sac_unet", Path(checkpoint), sac_root=Path(sac_root), base_filter=base_filter,
                                   device=device)
        obj = cls(net, pf, device=device, **settings)
        obj.provenance = {
            "finder_checkpoint": str(Path(checkpoint).resolve()),
            "finder_checkpoint_sha256": pf.sha256_file(Path(checkpoint)),
            "finder_module": str(Path(finder_module).resolve()),
            "finder_module_sha256": pf.sha256_file(Path(finder_module)),
            "sac_root": str(Path(sac_root).resolve()),
            "sac_commit": git_commit(Path(sac_root)),
            "base_filter": base_filter,
        }
        return obj

    def settings(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "min_area_px": self.min_area_px,
            "max_area_frac": self.max_area_frac,
            "complete": self.complete,
            "close_px": self.close_px,
            "dilate_px": self.dilate_px,
            "inpaint_radius": self.inpaint_radius,
            "inpaint_method": "telea",
            **self.provenance,
        }

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Finder logits (B,1,H,W) for RGB images (B,3,H,W) in [0, 1] at native resolution."""
        z = self.net(x)
        if tuple(z.shape[-2:]) != tuple(x.shape[-2:]):
            z = F.interpolate(z, size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False)
        return z

    def hard_mask(self, prob: np.ndarray) -> np.ndarray:
        """uint8 erase mask (255 = erase) from a probability map, exactly as YBT builds it."""
        mask, boxes = self.pf.regions_from_probability(
            prob, threshold=self.threshold, min_area_px=self.min_area_px, max_area_frac=self.max_area_frac,
            complete=self.complete, close_px=self.close_px,
        )
        if boxes and self.dilate_px > 0:
            size = 2 * self.dilate_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            mask = cv2.dilate(mask, kernel, iterations=1)
        return mask

    def _inpaint_rgb(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        out = cv2.inpaint(bgr, mask, self.inpaint_radius, cv2.INPAINT_TELEA)
        return np.ascontiguousarray(out[:, :, ::-1])

    def erase_numpy(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The defense exactly as YBT runs it, on an RGB uint8 image -> (defended RGB uint8, mask)."""
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        prob = self.pf.patch_probability(self.net, bgr, input_scale=1.0, device=self.device)
        mask = self.hard_mask(prob)
        if not mask.any():
            return rgb.copy(), mask
        return self._inpaint_rgb(rgb, mask), mask

    def defend(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training-time defense on one image (1,3,H,W) RGB in [0, 1].

        Returns ``(defended image, finder logits, hard mask (1,1,H,W))``. Forward = the real defense
        on the uint8-rounded image; backward = straight-through mask, constant fill."""
        xq, z, p = self._finder(x)
        mask = self.hard_mask(p[0, 0].detach().float().cpu().numpy())
        fill = self._inpaint_rgb(self._uint8(xq), mask) if mask.any() else None
        return self._assemble(x, xq, z, p, mask, fill)

    def defend_many(
        self, xs: Sequence[torch.Tensor], workers: int | None = None
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """``defend`` on several images (each (1,3,H,W)), with the CPU part in parallel threads.

        The finder runs photo by photo as in ``defend``; then the hard masks and Telea inpaints,
        plain CPU work that releases the GIL, run on ``workers`` threads (default: one per photo,
        up to the CPU count). Same results as calling ``defend`` on each image, gradients included."""
        staged = [self._finder(x) for x in xs]
        jobs = [(p[0, 0].detach().float().cpu().numpy(), self._uint8(xq)) for xq, _, p in staged]
        workers = workers or min(len(jobs), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            cpu = list(pool.map(lambda job: self._mask_and_fill(*job), jobs))
        return [self._assemble(x, *s, *c) for x, s, c in zip(xs, staged, cpu, strict=True)]

    def _finder(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """uint8-rounded image (identity gradient), finder logits and probability for one image."""
        if x.shape[0] != 1:
            raise ValueError("defend() takes one image at a time (native sizes differ)")
        xq = x + ((x.clamp(0, 1) * 255).round() / 255 - x).detach()  # uint8 levels, identity gradient
        if self.checkpoint and xq.requires_grad:  # recompute finder activations on the way back (memory)
            z = torch.utils.checkpoint.checkpoint(self.logits, xq, use_reentrant=False)
        else:
            z = self.logits(xq)
        return xq, z, torch.sigmoid(z)

    @staticmethod
    def _uint8(xq: torch.Tensor) -> np.ndarray:
        return (xq[0].detach().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    def _mask_and_fill(self, prob: np.ndarray, u8: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The CPU part: hard mask, and the inpainted image when anything is marked."""
        mask = self.hard_mask(prob)
        return mask, self._inpaint_rgb(u8, mask) if mask.any() else None

    @staticmethod
    def _assemble(
        x: torch.Tensor, xq: torch.Tensor, z: torch.Tensor, p: torch.Tensor, mask: np.ndarray, fill: np.ndarray | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_hard = torch.from_numpy(mask > 0).to(device=x.device, dtype=x.dtype)[None, None]
        if fill is None:
            return xq, z, m_hard
        fill_t = torch.from_numpy(fill).permute(2, 0, 1).to(x.device, x.dtype)[None] / 255
        m = m_hard + (p - p.detach())  # straight-through: forward = hard mask, backward = identity to p
        return xq * (1 - m) + fill_t * m, z, m_hard

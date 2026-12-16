#!/usr/bin/env python3
"""Universal person-hiding patch trainer for Ultralytics YOLO (built for YOLO26; works for v8/v11).

One patch is trained to hide *every* person it is placed on, across a whole training set. Written
2026-11-23 for the YOLO26 focus. The capstone trainer (``experiments/ultralytics_patch.py``) stays
untouched so the submission results remain reproducible. Differences from it:

* **Gradient handle in eval mode.** A forward pre-hook grabs the Detect head's input features and
  ``head.forward_head(feats, **branch)`` recomputes the class logits without the internal detach.
  For YOLO26 (end2end) the branch is ``one2one``, the one stock inference uses; for v8/v11 it is
  ``one2many``. The model stays in ``eval()``, so BatchNorm never switches to batch statistics.
  (Ultralytics 8.4.23/8.4.41 feed the one2one branch detached features in every mode, so a loss on
  YOLO26's stock output has no gradient.)
* **Patch sized to each person** (side = ``--patch-scale`` x person box height, default 0.25) and
  pasted on **every** labelled person's torso, not one fixed-pixel patch on the largest person.
* **Every person gets a patch:** ground truth plus clean detections (``--targets gt+det``), because
  INRIA's training labels miss many people. Validation scores labelled people only.
* **Ground-truth boxes** from YOLO-format labels (e.g. ``inria/train614`` built by YBT's
  ``scripts/make_inria_test.py --split Train``), **letterboxed** like Ultralytics predict.
* **Projected Adam:** the patch is clamped back to [0, 1] after every step. The capstone trainer
  clamps only inside the forward pass, so pixels that drift outside [0, 1] get zero gradient and
  stay frozen.
* **EOT:** per-paste random size (+-``--scale-jitter``), position (+-``--pos-jitter`` of person
  height), rotation (+-``--rot-max`` deg), brightness/contrast and pixel noise.
* **Honest validation:** every ``--val-every`` steps the patch is pasted (no EOT) on held-out
  images, rounded to uint8 and scored by a separate stock ``YOLO.predict`` (conf 0.25). It reports
  people found (recall at IoU 0.5 vs ground truth) with the patch and with a grey square of the
  same size, and keeps the patch with the largest gain over grey (``patch_best.png``).

Training/validation sets can also be given as folders with images/ and labels/ (``--train-set``,
``--val-set``, repeatable); validation then reports each set and keeps the patch with the best mean
per-set gain over grey.

**Adaptive attacker** (``--defense finder``, added 2026-11-26). The patch is trained through YBT's
learned patch finder + inpainting defense (``learned_patch_recover``; see
``experiments/defense_in_loop.py``), in the order YBT scores:

1. paste the patch on each image at its native resolution;
2. run the defense (the real forward pass; straight-through mask and constant fill backward);
3. letterbox the result and score it.

A second loss (``--evade-weight``) pushes the finder's logits on patch pixels below its threshold.
Validation scores the defended images at native resolution and keeps the patch with the largest
gain over grey *under the defense*. The default finder settings match YBT's ``sac_ft_n0`` row.
Without ``--defense`` the trainer behaves exactly as before.

**Attack strength options** (added 2026-11-28 for adaptive_v2; off by default, so earlier runs are
unchanged): ``--combine orthogonal`` takes the detection and evasion gradients separately and drops the
part of each that works against the other (Bryniarski et al. 2022, conflict-only form);
``--plateau-patience`` / ``--plateau-min-delta`` / ``--lr-decays`` / ``--lr-decay-factor`` /
``--min-steps`` run until the validation gain stops improving, cutting the learning rate first
(``PlateauSchedule``; its state is saved in the checkpoint).

**Attacking other weights, scored the pipeline's way** (added 2026-12-08 for fortify_v1_attack; off by
default): ``--weights`` attacks any detector file (e.g. a hardened YOLO26n's ``last.pt``) instead of
``<--model>.pt``. ``--val-metric ap50 --val-pipeline FILE`` scores every validation check with YBT's
own person AP50 on photos patched exactly as YBT's ``pretrained_patch`` patches them (placements
exported from a finished YBT run; ``experiments/val_pipeline.py``), and keeps the best patch and runs
the plateau on the AP50 damage (clean minus patched, mean over the sets) instead of the gain over grey.
adaptive_v3 found the two can rank checks almost in reverse. The found-at-0.25 numbers are still logged.

**Gradient-free random search** (``--optimizer rs``, added 2026-12-15 for blend_attack_v1; off by default, so
the Adam path is unchanged): the sanity check for gradient masking (Athalye et al. 2018; Tramer et al.
2020). Sparse-RS universal patches (Croce et al. AAAI 2022) with Square Attack's square proposals and
size schedule (Andriushchenko et al. ECCV 2020): each step sets one random square of the stored patch to
a random corner of the RGB cube and keeps it only if the loss on a fixed batch gets strictly lower; the
batch (photos, placements, random transforms) is redrawn every ``--rs-resample`` steps from (seed, period).
Validation, best patch, plateau stop and checkpoints are shared with the Adam path.

Example (CPU pilot on the NUC)::

    .venv/bin/python experiments/universal_patch.py --model yolo26n \\
        --images ../YOLO-Bad-Triangle/inria/train614/images \\
        --labels ../YOLO-Bad-Triangle/inria/train614/labels \\
        --steps 300 --batch-size 4 --val-n 48 --val-every 50 --run-name v26n_pilot

Score the result with YBT (``pretrained_patch``, every-person mode, ``person_scale`` = the same
``--patch-scale``) on INRIA test288 and COCO person282, against grey/shuffled controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMG = 640
PERSON = 0
CONF = 0.25
GREY = 114 / 255.0
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------------------- data


def letterbox(rgb: np.ndarray, size: int = IMG) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect (long side = size), pad centred with 114. Returns (img, r, top, left)."""
    h, w = rgb.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, top, left


def yolo_labels_to_xyxy(
    lines: Sequence[str], w0: int, h0: int, r: float, top: int, left: int, cls: int = PERSON
) -> np.ndarray:
    """YOLO-normalised label lines of the original image -> xyxy pixels in the letterboxed image."""
    boxes = []
    for line in lines:
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != cls:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1, x2 = (cx - bw / 2) * w0 * r + left, (cx + bw / 2) * w0 * r + left
        y1, y2 = (cy - bh / 2) * h0 * r + top, (cy + bh / 2) * h0 * r + top
        boxes.append((x1, y1, x2, y2))
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def load_dataset(
    images: Path, labels: Path, size: int = IMG, limit: int | None = None, keep_native: bool = False
) -> list[dict]:
    """Letterboxed images + person boxes in letterboxed pixels. ``keep_native`` also keeps the
    original RGB image and the letterbox mapping (``r``, ``top``, ``left``) for native-resolution
    pipelines (the defense-in-the-loop path)."""
    items = []
    for path in sorted(p for p in images.iterdir() if p.suffix.lower() in EXTS):
        label = labels / f"{path.stem}.txt"
        if not label.exists():
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = bgr[:, :, ::-1]
        h0, w0 = rgb.shape[:2]
        img, r, top, left = letterbox(rgb, size)
        boxes = yolo_labels_to_xyxy(label.read_text().splitlines(), w0, h0, r, top, left)
        if len(boxes):
            item = {"name": path.name, "img": img, "boxes": boxes}
            if keep_native:
                item.update(native=np.ascontiguousarray(rgb), r=r, top=top, left=left)
            items.append(item)
        if limit and len(items) >= limit:
            break
    return items


def native_boxes(boxes: np.ndarray, it: dict) -> np.ndarray:
    """Letterboxed xyxy boxes -> pixels of the item's original image (needs ``keep_native``)."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] -= it["left"]
    b[:, [1, 3]] -= it["top"]
    return b / it["r"]


def letterbox_tensor(x: torch.Tensor, r: float, top: int, left: int, size: int = IMG) -> torch.Tensor:
    """Differentiable ``letterbox`` for a (3,H,W) tensor with a known mapping (bilinear, like
    cv2.INTER_LINEAR; grey 114 padding)."""
    _, h, w = x.shape
    nh, nw = round(h * r), round(w * r)
    y = F.interpolate(x[None], size=(nh, nw), mode="bilinear", align_corners=False)[0]
    return F.pad(y, (left, size - left - nw, top, size - top - nh), value=GREY)


# ----------------------------------------------------------------------------- placement / paste


def placements(
    boxes: np.ndarray,
    scale: float,
    size: int | tuple[int, int] = IMG,
    min_person_px: float = 40.0,
    min_patch_px: int = 8,
    scale_jitter: float = 0.0,
    pos_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int, int]]:
    """(top, left, side) of a square patch on each person's torso (35% down the box).

    side = scale x box height (x (1 +- scale_jitter)); centre moved by +-pos_jitter x box height.
    Persons shorter than ``min_person_px`` are skipped. ``size`` is the image side, or (H, W).
    """
    rng = rng or np.random.default_rng()
    height, width = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    out = []
    for x1, y1, x2, y2 in boxes:
        h = float(y2 - y1)
        if h < min_person_px:
            continue
        s = scale * (1 + rng.uniform(-scale_jitter, scale_jitter)) if scale_jitter else scale
        side = int(np.clip(round(s * h), min_patch_px, min(height, width)))
        dx, dy = (rng.uniform(-pos_jitter, pos_jitter, 2) * h) if pos_jitter else (0.0, 0.0)
        cx, cy = (x1 + x2) / 2 + dx, y1 + 0.35 * h + dy
        top = int(np.clip(round(cy - side / 2), 0, height - side))
        left = int(np.clip(round(cx - side / 2), 0, width - side))
        out.append((top, left, side))
    return out


def rotate(t: torch.Tensor, degrees: float) -> torch.Tensor:
    """Rotate a (C,S,S) tensor about its centre (bilinear, zeros outside). Differentiable."""
    if degrees == 0:
        return t
    a = math.radians(degrees)
    theta = torch.tensor(
        [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]], dtype=t.dtype, device=t.device
    )[None]
    grid = F.affine_grid(theta, [1, *t.shape], align_corners=False)
    return F.grid_sample(t[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def paste(
    img: torch.Tensor,
    patch: torch.Tensor,
    spots: Sequence[tuple[int, int, int]],
    rot_max: float = 0.0,
    bright: float = 0.0,
    contrast: float = 0.0,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Paste ``patch`` (3,P,P in [0,1]) at every (top, left, side) spot of ``img`` (3,H,W).

    Each paste gets its own resize and (optional) rotation / brightness / contrast / noise.
    Gradients flow to ``patch``. ``return_mask`` also returns where patch pixels landed (1,H,W).
    """
    rng = rng or np.random.default_rng()
    _, H, W = img.shape
    out = img
    cover = torch.zeros(1, H, W, dtype=img.dtype, device=img.device) if return_mask else None
    for top, left, side in spots:
        # antialias when shrinking, otherwise bilinear samples only a few stored pixels per step
        p = F.interpolate(patch[None], size=(side, side), mode="bilinear", align_corners=False,
                          antialias=side < patch.shape[-1])[0]
        if contrast or bright:
            c = 1 + rng.uniform(-contrast, contrast) if contrast else 1.0
            b = rng.uniform(-bright, bright) if bright else 0.0
            p = p * c + b
        if noise:
            p = p + torch.empty_like(p).uniform_(-noise, noise)
        p = p.clamp(0, 1)
        m = torch.ones(1, side, side, dtype=img.dtype, device=img.device)
        if rot_max:
            deg = rng.uniform(-rot_max, rot_max)
            p, m = rotate(p, deg), rotate(m, deg)
        pad = (left, W - left - side, top, H - top - side)
        out = out * (1 - F.pad(m, pad)) + F.pad(p * m, pad)
        if cover is not None:
            mm = F.pad(m, pad).detach()
            cover = cover + mm * (1 - cover)
    if cover is not None:
        return out, cover
    return out


# ----------------------------------------------------------------------------- losses


def person_logits(preds: torch.Tensor) -> torch.Tensor:
    """(B,80,A) raw class logits -> (B,A) person logits. (B,84,A) legacy probs -> logits."""
    if preds.shape[1] == 80:
        return preds[:, PERSON]
    return torch.logit(preds[:, 4 + PERSON].clamp(1e-6, 1 - 1e-6))


def det_loss(logits: torch.Tensor, mode: str, topk: int = 10, margin: float = -3.0) -> torch.Tensor:
    """Per-image person objective, averaged over the batch. logits: (B, A)."""
    if mode == "topk":  # capstone-style: mean of the top-k sigmoid scores
        return logits.sigmoid().topk(min(topk, logits.shape[1]), dim=1).values.mean()
    if mode == "max":  # Thys et al. 2019: highest person score per image
        return logits.sigmoid().max(dim=1).values.mean()
    if mode == "hinge":  # push every person logit below ``margin``
        return (logits - margin).clamp(min=0).sum(dim=1).mean()
    raise ValueError(f"unknown loss mode {mode!r}")


def anchor_centers(feats: Sequence[torch.Tensor], img_size: int = IMG) -> torch.Tensor:
    """(A, 2) xy pixel centres of the head's anchors, in the order forward_head flattens them
    (per level, row-major over the h x w grid)."""
    out = []
    for f in feats:
        h, w = f.shape[-2:]
        sy, sx = img_size / h, img_size / w
        ys, xs = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
        out.append(torch.stack([(xs.reshape(-1) + 0.5) * sx, (ys.reshape(-1) + 0.5) * sy], dim=1))
    return torch.cat(out).float()


def boxmax_loss(
    logits: torch.Tensor, centers: torch.Tensor, boxes: Sequence[np.ndarray], margin: float = -1.5
) -> torch.Tensor:
    """Mean over patched people of relu(max person logit among anchors centred in that person's box
    - margin). Only people who carry a patch count, so people the patch cannot reach (too small,
    unpatched) do not swamp the loss. logits: (B, A); boxes: per image (n, 4) xyxy."""
    terms = []
    for b, bx in enumerate(boxes):
        for x1, y1, x2, y2 in np.asarray(bx).reshape(-1, 4):
            inside = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
            if bool(inside.any()):
                terms.append((logits[b][inside].max() - margin).clamp(min=0))
    return torch.stack(terms).mean() if terms else logits.sum() * 0.0


def patched_boxes(boxes: np.ndarray, min_person_px: float) -> np.ndarray:
    """The target boxes that get a patch (same rule as ``placements``)."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return b[(b[:, 3] - b[:, 1]) >= min_person_px]


def total_variation(patch: torch.Tensor) -> torch.Tensor:
    return (patch[:, 1:, :] - patch[:, :-1, :]).abs().mean() + (patch[:, :, 1:] - patch[:, :, :-1]).abs().mean()


def combine_grads(g_det: torch.Tensor, g_ev: torch.Tensor, mode: str = "sum") -> tuple[torch.Tensor, float]:
    """One patch gradient from the detection gradient and the (weighted) finder-evasion gradient.

    ``sum``: plain sum (the weighted-sum loss). ``orthogonal``: when the two point against each other
    (negative dot product), each loses its component along the other before they are added
    (Bryniarski et al. 2022's orthogonal step in the conflict-only form, as in PCGrad), so a step
    never works against either loss to first order. Returns the gradient and the cosine between the
    two inputs (0.0 if either is zero)."""
    if mode not in ("sum", "orthogonal"):
        raise ValueError(f"unknown combine mode {mode!r}")
    dot = float((g_det * g_ev).sum())
    n_det, n_ev = float((g_det * g_det).sum()), float((g_ev * g_ev).sum())
    cos = dot / math.sqrt(n_det * n_ev) if n_det > 0 and n_ev > 0 else 0.0
    if mode == "sum" or dot >= 0 or n_det == 0 or n_ev == 0:
        return g_det + g_ev, cos
    return (g_det - (dot / n_ev) * g_ev) + (g_ev - (dot / n_det) * g_det), cos


def backward_combined(
    patch: torch.Tensor, loss_det: torch.Tensor, loss_ev: torch.Tensor | None, mode: str = "sum"
) -> float | None:
    """Set ``patch.grad`` (replacing any old value) from the detection loss (incl. TV) and the weighted
    evasion loss, combined by ``combine_grads``. ``sum`` (or no evasion loss) is one plain backward
    pass; ``orthogonal`` takes the two gradients separately. Returns their cosine, or None when they
    were not taken separately."""
    patch.grad = None
    if loss_ev is None:
        loss_det.backward()
        return None
    if mode == "sum":
        (loss_det + loss_ev).backward()
        return None
    g_det = torch.autograd.grad(loss_det, patch, retain_graph=True)[0]
    g_ev = torch.autograd.grad(loss_ev, patch)[0]
    patch.grad, cos = combine_grads(g_det, g_ev, mode)
    return cos


class PlateauSchedule:
    """Run until more steps stop helping (adaptive_v2's plateau rule), with a step-size schedule.

    ``update`` is called with every validation score (higher = stronger attack). A score counts as
    progress when it beats the best so far by at least ``min_delta``. After ``patience`` validations
    in a row without progress, and not before ``min_step``, it returns ``"decay"`` (the caller
    multiplies the learning rate by its factor) until ``max_decays`` cuts are used, then ``"stop"``.
    ``patience`` 0 switches it off (always ``"continue"``). The state goes into the checkpoint."""

    def __init__(self, patience: int, min_delta: float = 0.005, max_decays: int = 1, min_step: int = 0) -> None:
        self.patience, self.min_delta, self.max_decays, self.min_step = patience, min_delta, max_decays, min_step
        self.best: float | None = None
        self.bad = 0
        self.decays = 0
        self.stopped: int | None = None

    def start(self, score: float) -> None:
        """The starting patch's score sets the first bar (a warm start must beat it)."""
        self.best = score

    def update(self, step: int, score: float) -> str:
        if self.patience <= 0:
            return "continue"
        if self.best is None or score - self.best >= self.min_delta - 1e-9:
            self.best, self.bad = score, 0
            return "continue"
        self.bad += 1
        if self.bad < self.patience or step < self.min_step:
            return "continue"
        if self.decays < self.max_decays:
            self.decays, self.bad = self.decays + 1, 0
            return "decay"
        self.stopped = step
        return "stop"

    def state_dict(self) -> dict:
        return {"best": self.best, "bad": self.bad, "decays": self.decays, "stopped": self.stopped}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.bad = state["best"], state["bad"]
        self.decays, self.stopped = state["decays"], state["stopped"]


# ----------------------------------------------------------------------------- random search (--optimizer rs)

# Square Attack's p_selection ladder: (last i of the stage, divisor of alpha_init), i in 1/10000 of the run
RS_STAGES = ((10, 1), (50, 2), (200, 4), (500, 8), (1000, 16), (2000, 32), (4000, 64), (6000, 128), (8000, 256))
RS_SEED_TAG = 7919  # keeps the period generators apart from the main seed stream


def rs_alpha(step: int, steps: int, alpha_init: float) -> float:
    """Share of the patch area one square covers at ``step`` (Square Attack's ``p_selection``, rescaled
    from its 10000 iterations to a run of ``steps``)."""
    i = int(step / steps * 10000)
    for last, divisor in RS_STAGES:
        if i <= last:
            return alpha_init / divisor
    return alpha_init / 512


def rs_period(step: int, resample: int) -> int:
    """Index of the fixed-batch period a (1-based) step belongs to."""
    return (step - 1) // resample


def rs_side(alpha: float, patch_px: int) -> int:
    """Square side in stored-patch pixels: at least 1, at most the patch side."""
    return min(patch_px, max(1, round(math.sqrt(alpha) * patch_px)))


def rs_propose(patch: torch.Tensor, side: int, rng: np.random.Generator) -> torch.Tensor:
    """Copy of ``patch`` (3,P,P) with one ``side`` x ``side`` square, wholly inside it, set to a random
    corner of the RGB cube (Sparse-RS / Patch-RS proposal). Draw order: top, left, colour."""
    size = patch.shape[-1]
    top = int(rng.integers(0, size - side + 1))
    left = int(rng.integers(0, size - side + 1))
    colour = torch.as_tensor(rng.integers(0, 2, size=3), dtype=patch.dtype, device=patch.device)
    out = patch.detach().clone()
    out[:, top : top + side, left : left + side] = colour[:, None, None]
    return out


def rs_build_batch(train: list[dict], args: argparse.Namespace, period: int, device: str) -> dict:
    """The fixed batch of one period (Sparse-RS universal scheme): photos, placements and a paste seed
    per photo. Depends only on (``--seed``, ``period``), so a resumed run rebuilds the same batch."""
    prng = np.random.default_rng([args.seed, RS_SEED_TAG, period])
    idx = prng.choice(len(train), size=min(args.rs_batch, len(train)), replace=False)
    batch: dict[str, list] = {"imgs": [], "spots": [], "pseeds": [], "pboxes": []}
    for i in idx:
        it = train[i]
        spots = placements(it["targets"], args.patch_scale, min_person_px=args.min_person_px,
                           scale_jitter=args.scale_jitter, pos_jitter=args.pos_jitter, rng=prng)
        batch["spots"].append(spots)
        batch["pseeds"].append(int(prng.integers(2**31)))
        batch["imgs"].append(to_tensor(it["img"], device))
        batch["pboxes"].append(patched_boxes(it["targets"], args.min_person_px))
    return batch


def rs_batch_loss(
    patch: torch.Tensor, batch: dict, handle: Any, args: argparse.Namespace
) -> tuple[float, float, float]:
    """(total, det, tv) of ``patch`` on the period's batch, the adam path's objective. Fully
    deterministic: every photo's random transforms are re-seeded from its stored seed."""
    with torch.no_grad():
        xs = []
        for img, spots, pseed in zip(batch["imgs"], batch["spots"], batch["pseeds"], strict=True):
            g = np.random.default_rng(pseed)
            torch.manual_seed(pseed)
            xs.append(paste(img, patch, spots, rot_max=args.rot_max, bright=args.bright,
                            contrast=args.contrast, noise=args.noise, rng=g))
        logits = person_logits(handle(torch.stack(xs)))
        if args.loss == "boxmax":
            det = boxmax_loss(logits, handle.centers(), batch["pboxes"], args.hinge_margin)
        else:
            det = det_loss(logits, args.loss, args.topk, args.hinge_margin)
        tv = total_variation(patch)
        return float(det + args.tv_weight * tv), float(det), float(tv)


def rs_try(
    patch: torch.Tensor,
    loss: tuple[float, float, float],
    side: int,
    rng: np.random.Generator,
    loss_fn: Callable[[torch.Tensor], tuple[float, float, float]],
) -> tuple[torch.Tensor, tuple[float, float, float], bool]:
    """One random-search step: propose a square, keep it only if the total loss is strictly lower."""
    cand = rs_propose(patch, side, rng)
    cand_loss = loss_fn(cand)
    if cand_loss[0] < loss[0]:
        return cand, cand_loss, True
    return patch, loss, False


# ----------------------------------------------------------------------------- model / scoring


class Handle:
    """Differentiable class logits of the branch stock inference uses, model kept in eval()."""

    def __init__(self, weights: str, device: str) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights).model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.head = self.model.model[-1]
        self.end2end = bool(getattr(self.head, "end2end", False))
        self.branch = self.head.one2one if self.end2end else self.head.one2many
        self._feats: list[torch.Tensor] | None = None
        self.head.register_forward_pre_hook(self._grab)

    def _grab(self, module: Any, inputs: tuple) -> None:
        self._feats = list(inputs[0])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.model(x)
        return self.head.forward_head(self._feats, **self.branch)["scores"]

    def centers(self) -> torch.Tensor:
        """Anchor centres for the last forward pass (call after ``__call__``)."""
        return anchor_centers(self._feats, IMG)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def merge_targets(gt: np.ndarray, det: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Ground truth plus detections that match no ground-truth box or earlier added detection.

    INRIA's training labels miss many people (yolo26n finds ~2.6 unlabelled people per image, median
    ~140 px tall). Unpatched people keep the detector's scores high and swamp the loss, so training
    patches every person in ``gt`` + ``det``. Validation still counts only labelled people.
    """
    out = [b for b in gt.reshape(-1, 4)]
    for b in det.reshape(-1, 4):
        if not out or box_iou(b[None], np.asarray(out)).max() < thr:
            out.append(b)
    return np.asarray(out, dtype=np.float32).reshape(-1, 4)


def found(gt: np.ndarray, det: np.ndarray, thr: float = 0.5) -> int:
    """Ground-truth persons matched by a detection at IoU >= thr (greedy, one-to-one)."""
    if len(gt) == 0 or len(det) == 0:
        return 0
    iou = box_iou(gt, det)
    n = 0
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        n += 1
        iou[i, :] = -1
        iou[:, j] = -1
    return n


class Scorer:
    def __init__(self, weights: str, device: str) -> None:
        from ultralytics import YOLO

        self.yolo, self.device = YOLO(weights), device

    def persons(self, rgb_uint8: np.ndarray) -> np.ndarray:
        r = self.yolo.predict(
            source=rgb_uint8[:, :, ::-1].copy(), conf=CONF, classes=[PERSON], imgsz=IMG,
            device=self.device, verbose=False,
        )[0]
        return r.boxes.xyxy.cpu().numpy().reshape(-1, 4) if r.boxes is not None else np.zeros((0, 4))


def to_tensor(rgb: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    return (x.detach().clamp(0, 1).permute(1, 2, 0).double().cpu().numpy() * 255).round().astype(np.uint8)


def validate(scorer: Scorer, val: list[dict], patch: torch.Tensor, args: argparse.Namespace, device: str) -> dict:
    """People found (labelled, IoU 0.5, conf 0.25) with the patch vs a grey square, per validation set.

    ``gain_over_grey`` (used to keep the best patch) is the mean of the per-set gains, so a small
    set counts as much as a big one.
    """
    grey = torch.full_like(patch, GREY)
    per: dict[str, dict[str, int]] = {}
    with torch.no_grad():
        for it in val:
            c = per.setdefault(it.get("set", "val"), {"persons": 0, "patch": 0, "grey": 0, "new": 0})
            spots = placements(it["targets"], args.patch_scale, min_person_px=args.min_person_px)
            x = to_tensor(it["img"], device)
            c["persons"] += len(it["boxes"])
            for which, p in (("patch", patch), ("grey", grey)):
                det = scorer.persons(to_uint8(paste(x, p, spots)))
                c[which] += found(it["boxes"], det)
                if which == "patch" and len(det):
                    tg = it["targets"]
                    c["new"] += int((box_iou(det, tg).max(axis=1) < 0.5).sum()) if len(tg) else len(det)
    out: dict[str, Any] = {}
    gains = []
    for name, c in per.items():
        n = max(c["persons"], 1)
        gain = (c["grey"] - c["patch"]) / n
        gains.append(gain)
        out[name] = {"found_patch": round(c["patch"] / n, 4), "found_grey": round(c["grey"] / n, 4),
                     "gain": round(gain, 4), "new_boxes": c["new"], "persons": c["persons"]}
    tot = sum(c["persons"] for c in per.values())
    out.update({
        "people_found_patch": round(sum(c["patch"] for c in per.values()) / max(tot, 1), 4),
        "people_found_grey": round(sum(c["grey"] for c in per.values()) / max(tot, 1), 4),
        "gain_over_grey": round(float(np.mean(gains)) if gains else 0.0, 4),
        "new_boxes_patch": sum(c["new"] for c in per.values()),
        "persons": tot,
    })
    return out


def defend_photos(defense: Any, photos: Sequence[torch.Tensor], workers: int) -> list[tuple]:
    """``defense.defend`` on each (1,3,H,W) photo; with ``workers`` > 0, ``defend_many`` runs the CPU
    part (masks, inpainting) of all of them on that many threads. Both give the same results."""
    if workers > 0:
        return defense.defend_many(photos, workers=workers)
    return [defense.defend(x) for x in photos]


def validate_defended(
    scorer: Scorer, val: list[dict], patch: torch.Tensor, args: argparse.Namespace, device: str, defense: Any
) -> dict:
    """``validate`` for the adaptive attacker: native resolution, defense applied after the paste.

    For each image: paste (no EOT) at native resolution, round to uint8, score it as is
    (``*_plain``), run ``defense.erase_numpy`` and score again. Done for the patch and a grey
    square of the same size. ``gain_over_grey`` (used to keep the best patch) is the mean per-set
    gain *under the defense*. ``finder_found`` is the share of pasted patches with at least half
    of their pixels marked by the finder (patch_finder_eval's rule) and ``finder_coverage`` the
    mean marked share."""
    grey = torch.full_like(patch, GREY)
    per: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for it in val:
            c = per.setdefault(it.get("set", "val"), {"persons": 0, "patch": 0, "grey": 0, "patch_plain": 0,
                                                      "grey_plain": 0, "new": 0, "shares": []})
            height, width = it["native"].shape[:2]
            spots = placements(native_boxes(patched_boxes(it["targets"], args.min_person_px), it), args.patch_scale,
                               size=(height, width), min_person_px=0.0)
            gt, targets = native_boxes(it["boxes"], it), native_boxes(it["targets"], it)
            x = to_tensor(it["native"], device)
            c["persons"] += len(gt)
            for which, p in (("patch", patch), ("grey", grey)):
                adv = to_uint8(paste(x, p, spots))
                c[f"{which}_plain"] += found(gt, scorer.persons(adv))
                defended, mask = defense.erase_numpy(adv)
                det = scorer.persons(defended)
                c[which] += found(gt, det)
                if which == "patch":
                    if len(det):
                        c["new"] += int((box_iou(det, targets).max(axis=1) < 0.5).sum()) if len(targets) else len(det)
                    for top, left, side in spots:
                        c["shares"].append(float((mask[top : top + side, left : left + side] > 0).mean()))
    out: dict[str, Any] = {}
    gains, gains_plain, shares = [], [], []
    for name, c in per.items():
        n = max(c["persons"], 1)
        gain, gain_plain = (c["grey"] - c["patch"]) / n, (c["grey_plain"] - c["patch_plain"]) / n
        gains.append(gain)
        gains_plain.append(gain_plain)
        shares += c["shares"]
        s = np.asarray(c["shares"], dtype=float)
        out[name] = {
            "found_patch": round(c["patch"] / n, 4), "found_grey": round(c["grey"] / n, 4), "gain": round(gain, 4),
            "found_patch_plain": round(c["patch_plain"] / n, 4), "found_grey_plain": round(c["grey_plain"] / n, 4),
            "gain_plain": round(gain_plain, 4), "new_boxes": c["new"], "persons": c["persons"],
            "finder_found": round(float((s >= 0.5).mean()), 4) if s.size else None,
            "finder_coverage": round(float(s.mean()), 4) if s.size else None, "patches": int(s.size),
        }
    tot = sum(c["persons"] for c in per.values())
    s = np.asarray(shares, dtype=float)
    out.update({
        "people_found_patch": round(sum(c["patch"] for c in per.values()) / max(tot, 1), 4),
        "people_found_grey": round(sum(c["grey"] for c in per.values()) / max(tot, 1), 4),
        "gain_over_grey": round(float(np.mean(gains)) if gains else 0.0, 4),
        "gain_over_grey_plain": round(float(np.mean(gains_plain)) if gains_plain else 0.0, 4),
        "finder_found": round(float((s >= 0.5).mean()), 4) if s.size else None,
        "finder_coverage": round(float(s.mean()), 4) if s.size else None,
        "new_boxes_patch": sum(c["new"] for c in per.values()),
        "persons": tot,
        "defended": True,
    })
    return out


def save_png(patch: torch.Tensor, path: Path) -> None:
    cv2.imwrite(str(path), to_uint8(patch)[:, :, ::-1])


def save_val_patch(patch: torch.Tensor, run: Path, step: int) -> Path:
    """The patch of one validation check, as ``run/patch_step<step, 6 digits>.png``."""
    path = run / f"patch_step{step:06d}.png"
    save_png(patch, path)
    return path


# ----------------------------------------------------------------------------- main


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="yolo26n", help="ultralytics weights name without .pt")
    ap.add_argument("--images", type=Path, default=None, help="single training set (with --labels); "
                    "--val-n images are split off for validation unless --val-set is given")
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--train-set", type=Path, action="append", default=None,
                    help="training set folder with images/ and labels/ (repeatable)")
    ap.add_argument("--val-set", type=Path, action="append", default=None,
                    help="fixed validation set folder with images/ and labels/ (repeatable)")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/universal"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--loss", default="boxmax", choices=["topk", "max", "hinge", "boxmax"],
                    help="boxmax: per patched person, the top person logit inside their box (recommended)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--hinge-margin", type=float, default=-1.5)
    ap.add_argument("--tv-weight", type=float, default=0.1)
    ap.add_argument("--patch-px", type=int, default=100, help="stored patch resolution")
    ap.add_argument("--patch-scale", type=float, default=0.25, help="patch side / person box height")
    ap.add_argument("--targets", default="gt+det", choices=["gt", "gt+det"],
                    help="who gets a patch in training/validation: labelled people, or labelled + "
                    "clean detections (conf --target-conf); validation always scores labelled people")
    ap.add_argument("--target-conf", type=float, default=0.4)
    ap.add_argument("--min-person-px", type=float, default=40.0, help="skip persons shorter than this")
    ap.add_argument("--scale-jitter", type=float, default=0.15)
    ap.add_argument("--pos-jitter", type=float, default=0.05)
    ap.add_argument("--rot-max", type=float, default=10.0)
    ap.add_argument("--bright", type=float, default=0.08)
    ap.add_argument("--contrast", type=float, default=0.15)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--init", default="random", help="random | grey | path to a PNG")
    ap.add_argument("--val-n", type=int, default=64, help="held-out training images for validation")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="load at most N images (smoke tests)")
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default=None)
    d = ap.add_argument_group("adaptive attacker: train through a defense (defaults = YBT row sac_ft_n0)")
    d.add_argument("--defense", default="none", choices=["none", "finder"],
                   help="finder: YBT learned_patch_recover (patch finder + inpainting) in the training loop")
    d.add_argument("--finder-module", type=Path, default=None, help="YBT src/lab/defenses/patch_finder.py")
    d.add_argument("--sac-root", type=Path, default=None, help="SegmentAndComplete clone (U-Net code)")
    d.add_argument("--finder-ckpt", type=Path, default=None, help="finder weights (.pth state dict)")
    d.add_argument("--finder-threshold", type=float, default=0.3)
    d.add_argument("--finder-min-area", type=int, default=16)
    d.add_argument("--finder-max-area-frac", type=float, default=0.25)
    d.add_argument("--finder-close", type=int, default=2)
    d.add_argument("--finder-complete", default="none", choices=["none", "bbox", "square"],
                   help="square = SAC's robust square completion (YBT patch_finder.square_completion)")
    d.add_argument("--finder-dilate", type=int, default=0)
    d.add_argument("--inpaint-radius", type=float, default=7.0)
    d.add_argument("--defend-workers", type=int, default=0,
                   help="threads for the defense's CPU part (masks + inpainting) of a step's photos; "
                        "0 = photo by photo. Same results either way")
    d.add_argument("--evade-weight", type=float, default=1.0,
                   help="weight of the finder-evasion loss on patch pixels (0 = end-to-end loss only)")
    d.add_argument("--evade-margin", type=float, default=1.0,
                   help="push patch-pixel finder logits this far below logit(threshold)")
    s = ap.add_argument_group("attack strength (added for adaptive_v2)")
    s.add_argument("--combine", default="sum", choices=["sum", "orthogonal"],
                   help="sum: weighted-sum loss (v1); orthogonal: drop the part of each gradient that works "
                   "against the other loss (needs --defense finder)")
    s.add_argument("--plateau-patience", type=int, default=0,
                   help="validations in a row without progress before the learning rate is cut / the run "
                   "stops (0 = off: run all --steps)")
    s.add_argument("--plateau-min-delta", type=float, default=0.005,
                   help="progress = the validation score (gain over grey; AP50 damage with --val-metric ap50) "
                   "beats the best so far by at least this")
    s.add_argument("--lr-decays", type=int, default=1, help="learning-rate cuts on a plateau before stopping")
    s.add_argument("--lr-decay-factor", type=float, default=0.5)
    s.add_argument("--min-steps", type=int, default=0, help="never cut or stop before this step")
    s.add_argument("--save-val-patches", action="store_true",
                   help="also keep the patch of every validation check as patch_step<N>.png (added for "
                   "adaptive_v3, which scores several checks per run)")
    r = ap.add_argument_group("gradient-free random search (added for blend_attack_v1; off by default)")
    r.add_argument("--optimizer", default="adam", choices=["adam", "rs"],
                   help="rs = gradient-free random search on the patch (Sparse-RS universal patches, Croce et al. "
                   "AAAI 2022; square proposals from Square Attack, Andriushchenko et al. ECCV 2020); "
                   "--batch-size and --lr are unused in rs mode")
    r.add_argument("--rs-alpha-init", type=float, default=0.3,
                   help="rs: share of the patch area a proposed square covers at the start (shrinks on "
                   "Square Attack's schedule, rescaled to --steps)")
    r.add_argument("--rs-batch", type=int, default=30,
                   help="rs: training photos in the fixed batch every proposal is scored on")
    r.add_argument("--rs-resample", type=int, default=2000,
                   help="rs: steps between draws of a new fixed batch (photos, placements, random transforms)")
    v = ap.add_argument_group("target weights and pipeline validation (added for fortify_v1_attack; off by default)")
    v.add_argument("--weights", type=Path, default=None,
                   help="detector weights file to attack (e.g. a hardened model's last.pt); default <--model>.pt")
    v.add_argument("--val-metric", default="found", choices=["found", "ap50"],
                   help="found: people found at conf 0.25, patch vs grey (gain over grey keeps the best patch "
                   "and drives the plateau); ap50: YBT's own person AP50 on photos patched exactly as YBT "
                   "patches them (val_pipeline.py), and the AP50 damage (clean - patched, mean over the "
                   "sets) keeps the best patch and drives the plateau. found is still logged")
    v.add_argument("--val-pipeline", type=Path, default=None,
                   help="placements file from `val_pipeline.py export` (needed for --val-metric ap50)")
    v.add_argument("--val-root", type=Path, default=Path("."),
                   help="folder the --val-pipeline photo sets are relative to")
    v.add_argument("--val-workdir", type=Path, default=None,
                   help="where --val-metric ap50 writes its patched photos (default: a new temp folder)")
    args = ap.parse_args(argv)
    if args.optimizer == "rs":
        if args.defense == "finder":
            ap.error("--optimizer rs can't be combined with --defense finder (the random search scores the "
                     "undefended pipeline only)")
        if args.lr_decays > 0:
            ap.error("--optimizer rs follows Square Attack's fixed square-size schedule: pass --lr-decays 0 "
                     "(the plateau rule may only stop an rs run)")
        if args.rs_batch < 1 or args.rs_resample < 1 or not 0 < args.rs_alpha_init <= 1:
            ap.error("--optimizer rs needs --rs-batch >= 1, --rs-resample >= 1 and 0 < --rs-alpha-init <= 1")
    if args.combine != "sum" and args.defense != "finder":
        ap.error("--combine orthogonal needs --defense finder (there is no second loss without it)")
    if args.val_metric == "ap50" and args.val_pipeline is None:
        ap.error("--val-metric ap50 needs --val-pipeline")
    if args.val_metric == "ap50" and args.defense != "none":
        ap.error("--val-metric ap50 scores the undefended pipeline; it can't be combined with --defense yet")
    if args.defense == "finder":
        missing = [f"--{k.replace('_', '-')}" for k in ("finder_module", "sac_root", "finder_ckpt")
                   if getattr(args, k) is None]
        if missing:
            ap.error(f"--defense finder needs {', '.join(missing)}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    run = args.output_dir / (args.run_name or f"{args.model}_universal_s{int(args.patch_scale * 100)}_{args.loss}")
    run.mkdir(parents=True, exist_ok=True)
    use_defense = args.defense == "finder"  # adaptive attacker: native resolution + defense in the loop

    train, val = [], []
    if args.images is not None:
        data = load_dataset(args.images, args.labels, limit=args.limit, keep_native=use_defense)
        for it in data:
            it["set"] = args.images.parent.name
        if args.val_set:
            train += data
        else:
            order = np.random.default_rng(12345).permutation(len(data))  # fixed split, independent of --seed
            val += [data[i] for i in order[: args.val_n]]
            train += [data[i] for i in order[args.val_n :]]
    for folder in args.train_set or []:
        part = load_dataset(folder / "images", folder / "labels", limit=args.limit, keep_native=use_defense)
        for it in part:
            it["set"] = folder.name
        train += part
    for folder in args.val_set or []:
        part = load_dataset(folder / "images", folder / "labels", limit=args.limit, keep_native=use_defense)
        for it in part:
            it["set"] = folder.name
        val += part
    data = train + val
    if not train:
        raise SystemExit("no training images left after the validation split")
    print(f"device {device}; {len(train)} train / {len(val)} val images; "
          f"{sum(len(t['boxes']) for t in train)} train persons", flush=True)

    weights = str(args.weights) if args.weights is not None else f"{args.model}.pt"
    handle, scorer = Handle(weights, device), Scorer(weights, device)
    n_extra = 0
    for it in data:
        if args.targets == "gt":
            it["targets"] = it["boxes"]
            continue
        r = scorer.yolo.predict(source=it["img"][:, :, ::-1].copy(), conf=args.target_conf, classes=[PERSON],
                                imgsz=IMG, device=device, verbose=False)[0]
        det = r.boxes.xyxy.cpu().numpy().reshape(-1, 4) if r.boxes is not None else np.zeros((0, 4))
        it["targets"] = merge_targets(it["boxes"], det)
        n_extra += len(it["targets"]) - len(it["boxes"])
    print(f"targets {args.targets}: {n_extra} unlabelled detected people added", flush=True)
    import ultralytics

    defense, evasion_loss = None, None
    if use_defense:
        try:
            from experiments.defense_in_loop import FinderErase, evasion_loss
        except ImportError:  # run as a script from experiments/ (or a Colab copy next to it)
            from defense_in_loop import FinderErase, evasion_loss  # type: ignore[no-redef]
        defense = FinderErase.from_files(
            args.finder_module, args.sac_root, args.finder_ckpt, device=device, threshold=args.finder_threshold,
            min_area_px=args.finder_min_area, max_area_frac=args.finder_max_area_frac,
            complete=args.finder_complete, close_px=args.finder_close, dilate_px=args.finder_dilate,
            inpaint_radius=args.inpaint_radius,
        )
        print(f"defense in the loop: {defense.settings()}", flush=True)

    # --val-metric ap50: YBT's own person AP50 on photos patched exactly as YBT patches them
    pipeline, clean_ap50 = None, None
    if args.val_metric == "ap50":
        try:
            from experiments.val_pipeline import PipelineVal
        except ImportError:  # run as a script from experiments/ (or a Colab copy next to it)
            from val_pipeline import PipelineVal  # type: ignore[no-redef]
        import tempfile

        workdir = args.val_workdir or Path(tempfile.mkdtemp(prefix="pipeline_val_"))
        pipeline = PipelineVal(args.val_pipeline, args.val_root, workdir, weights, device)
        clean_ap50 = pipeline.ap50(None)
        print(f"pipeline validation: clean AP50 {clean_ap50} ({workdir})", flush=True)
    score_key = "damage_mean" if pipeline is not None else "gain_over_grey"

    def run_validation(p: torch.Tensor) -> dict:
        if defense is not None:
            return validate_defended(scorer, val, p, args, device, defense)
        v = validate(scorer, val, p, args, device)
        if pipeline is not None:
            ap50 = pipeline.ap50(p)
            damage = {k: clean_ap50[k] - ap50[k] for k in ap50}
            v.update({"ap50": {k: round(x, 6) for k, x in ap50.items()},
                      "ap50_mean": round(float(np.mean(list(ap50.values()))), 6),
                      "damage": {k: round(x, 6) for k, x in damage.items()},
                      "damage_mean": round(float(np.mean(list(damage.values()))), 6)})
        return v

    if args.init == "random":
        patch = torch.rand(3, args.patch_px, args.patch_px, device=device)
    elif args.init == "grey":
        patch = torch.full((3, args.patch_px, args.patch_px), 0.5, device=device)
    else:
        rgb = cv2.cvtColor(cv2.imread(args.init), cv2.COLOR_BGR2RGB)
        patch = to_tensor(cv2.resize(rgb, (args.patch_px, args.patch_px)), device)
    use_rs = args.optimizer == "rs"
    patch.requires_grad_(not use_rs)  # random search needs no gradient
    opt = None if use_rs else torch.optim.Adam([patch], lr=args.lr)

    ckpt_path, hist_path = run / "checkpoint.pt", run / "history.jsonl"
    start, best = 1, {score_key: -1.0, "step": 0}
    rs_counts = {"proposed": 0, "accepted": 0}
    sched = PlateauSchedule(args.plateau_patience, args.plateau_min_delta, args.lr_decays, args.min_steps)
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        if use_rs and (ck.get("opt") is not None or ck.get("rs") is None):
            raise SystemExit(f"{ckpt_path}: that checkpoint was made by --optimizer adam; resume it with adam")
        if not use_rs and (ck.get("opt") is None or ck.get("rs") is not None):
            raise SystemExit(f"{ckpt_path}: that checkpoint was made by --optimizer rs; resume it with rs")
        with torch.no_grad():
            patch.copy_(ck["patch"].to(device))
        if use_rs:
            rs_counts = {"proposed": int(ck["rs"]["proposed"]), "accepted": int(ck["rs"]["accepted"])}
        else:
            opt.load_state_dict(ck["opt"])  # restores the learning rate too, including any plateau cut
        start, best = ck["step"] + 1, ck["best"]
        if score_key not in best:
            raise SystemExit(f"{ckpt_path}: that run kept its best patch by another --val-metric; resume it with "
                             "its own settings")
        if ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        rng = np.random.default_rng(args.seed + ck["step"])
        print(f"resumed at step {ck['step']}", flush=True)
    else:
        hist_path.write_text("")

    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "device": device, "end2end": handle.end2end, "train_images": len(train), "val_images": len(val),
              "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__},
              "defense_settings": defense.settings() if defense is not None else None,
              "started_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    if args.weights is not None:
        config["weights_sha256"] = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    if pipeline is not None:
        config["pipeline_val"] = {"spec_sha256": pipeline.spec_sha256, "clean_ap50": clean_ap50,
                                  "workdir": str(pipeline.workdir)}
    (run / "config.json").write_text(json.dumps(config, indent=1, default=str))

    def log(rec: dict) -> None:
        with hist_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    if start == 1:
        v = run_validation(patch.detach())
        hits = hits_defended = unmatched = 0
        for it in val:
            img = it["native"] if defense is not None else it["img"]
            gt = native_boxes(it["boxes"], it) if defense is not None else it["boxes"]
            tg = native_boxes(it["targets"], it) if defense is not None else it["targets"]
            det = scorer.persons(img)
            n = found(gt, det)
            hits = hits + n
            if defense is not None:
                hits_defended += found(gt, scorer.persons(defense.erase_numpy(img)[0]))
            if len(det):
                unmatched += int((box_iou(det, tg).max(axis=1) < 0.5).sum()) if len(tg) else len(det)
        v["people_found_clean"] = round(hits / max(v["persons"], 1), 4)
        if defense is not None:
            v["people_found_clean_defended"] = round(hits_defended / max(v["persons"], 1), 4)
        v["new_boxes_clean"] = unmatched  # boxes matching no target, for reference
        print(f"step 0 val {v}", flush=True)
        log({"step": 0, "val": v})
        best = {**v, "step": 0}  # a warm-start patch must beat its own starting point
        save_png(patch, run / "patch_best.png")
        if args.save_val_patches:
            save_val_patch(patch, run, 0)
        sched.start(v[score_key])

    t0, running, running_ev, running_marked, running_cos = time.time(), [], [], [], []
    rs_batch, rs_loss, rs_cur, rs_recent, last_step = None, (0.0, 0.0, 0.0), None, deque(maxlen=100), start - 1
    for step in range(start, args.steps + 1):
        if sched.stopped is not None:  # resumed after a plateau stop: nothing left to train
            break
        last_step = step
        if use_rs:
            period = rs_period(step, args.rs_resample)
            if rs_cur != period:  # first step of a run/resume or of a new period: new fixed batch
                rs_batch, rs_cur = rs_build_batch(train, args, period, device), period
                rs_loss = rs_batch_loss(patch, rs_batch, handle, args)
            alpha = rs_alpha(step, args.steps, args.rs_alpha_init)
            patch_new, rs_loss, ok = rs_try(patch.detach(), rs_loss, rs_side(alpha, args.patch_px), rng,
                                            lambda c: rs_batch_loss(c, rs_batch, handle, args))
            with torch.no_grad():
                patch.copy_(patch_new)
            rs_counts["proposed"] += 1
            rs_counts["accepted"] += int(ok)
            rs_recent.append(ok)
            if step % 10 == 0 or step == 1:
                rate = (time.time() - t0) / (step - start + 1)
                rec = {"step": step, "det": round(rs_loss[1], 5), "tv": round(rs_loss[2], 5),
                       "alpha": round(alpha, 6), "accept": round(sum(rs_recent) / len(rs_recent), 4)}
                print(f"step {step}/{args.steps} det {rec['det']:.4f} tv {rec['tv']:.4f} alpha {rec['alpha']} "
                      f"accept {rec['accept']} {rate:.2f}s/step", flush=True)
                log(rec)
        else:
            idx = rng.choice(len(train), size=min(args.batch_size, len(train)), replace=False)
            batch, pboxes, ev_terms = [], [], []
            staged = []  # adaptive path: (item, targets, pasted photo, paste mask), defended together below
            for i in idx:
                it = train[i]
                if defense is None:
                    spots = placements(it["targets"], args.patch_scale, min_person_px=args.min_person_px,
                                       scale_jitter=args.scale_jitter, pos_jitter=args.pos_jitter, rng=rng)
                    batch.append(paste(to_tensor(it["img"], device), patch, spots, rot_max=args.rot_max,
                                       bright=args.bright, contrast=args.contrast, noise=args.noise, rng=rng))
                    pboxes.append(patched_boxes(it["targets"], args.min_person_px))
                    continue
                # adaptive path: paste at native resolution, defend, then letterbox for the detector
                targets = patched_boxes(it["targets"], args.min_person_px)
                height, width = it["native"].shape[:2]
                spots = placements(native_boxes(targets, it), args.patch_scale, size=(height, width), min_person_px=0.0,
                                   scale_jitter=args.scale_jitter, pos_jitter=args.pos_jitter, rng=rng)
                pasted, where = paste(to_tensor(it["native"], device), patch, spots, rot_max=args.rot_max,
                                      bright=args.bright, contrast=args.contrast, noise=args.noise, rng=rng,
                                      return_mask=True)
                staged.append((it, targets, pasted, where))
            defended_all = defend_photos(defense, [s[2][None] for s in staged], args.defend_workers) if staged else []
            for (it, targets, _, where), (defended, z, m_hard) in zip(staged, defended_all, strict=True):
                if float(where.sum()) > 0:
                    ev_terms.append(evasion_loss(z[0], where, defense.threshold, args.evade_margin))
                    running_marked.append(float((m_hard[0] * where).sum() / where.sum()))
                batch.append(letterbox_tensor(defended[0], it["r"], it["top"], it["left"]))
                pboxes.append(targets)
            x = torch.stack(batch)
            logits = person_logits(handle(x))
            if args.loss == "boxmax":
                loss_det = boxmax_loss(logits, handle.centers(), pboxes, args.hinge_margin)
            else:
                loss_det = det_loss(logits, args.loss, args.topk, args.hinge_margin)
            loss_tv = total_variation(patch)
            loss_ev = torch.stack(ev_terms).mean() if ev_terms else None
            if loss_ev is not None:
                running_ev.append(loss_ev.item())
            opt.zero_grad()
            cos = backward_combined(patch, loss_det + args.tv_weight * loss_tv,
                                    None if loss_ev is None else args.evade_weight * loss_ev, args.combine)
            if cos is not None:
                running_cos.append(cos)
            opt.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            running.append(loss_det.item())

        if not use_rs and (step % 10 == 0 or step == 1):
            rate = (time.time() - t0) / (step - start + 1)
            rec = {"step": step, "det": round(float(np.mean(running[-10:])), 5), "tv": round(loss_tv.item(), 5)}
            extra = ""
            if defense is not None:
                rec["evade"] = round(float(np.mean(running_ev[-10:])), 5) if running_ev else None
                rec["marked"] = round(float(np.mean(running_marked[-80:])), 4) if running_marked else None
                extra = f" evade {rec['evade']} marked {rec['marked']}"
                if running_cos:  # --combine orthogonal: how often the two gradients fight
                    rec["cos"] = round(float(np.mean(running_cos[-10:])), 4)
                    rec["conflict"] = round(float(np.mean(np.asarray(running_cos[-10:]) < 0)), 2)
                    extra += f" cos {rec['cos']} conflict {rec['conflict']}"
            print(f"step {step}/{args.steps} det {rec['det']:.4f} tv {rec['tv']:.4f}{extra} {rate:.2f}s/step",
                  flush=True)
            log(rec)
        if step % args.val_every == 0 or step == args.steps:
            v = run_validation(patch.detach())
            print(f"step {step} val {v}", flush=True)
            log({"step": step, "val": v})
            save_png(patch, run / "patch_last.png")
            if args.save_val_patches:
                save_val_patch(patch, run, step)
            if v[score_key] > best[score_key]:
                best = {**v, "step": step}
                save_png(patch, run / "patch_best.png")
            action = sched.update(step, v[score_key])
            if action == "decay":
                for group in opt.param_groups:
                    group["lr"] *= args.lr_decay_factor
                lr_now = opt.param_groups[0]["lr"]
                print(f"step {step} plateau: learning rate cut to {lr_now:g}", flush=True)
                log({"step": step, "event": "lr_decay", "lr": lr_now})
            elif action == "stop":
                print(f"step {step} plateau: stopping (no progress after {sched.decays} learning-rate cut(s))",
                      flush=True)
                log({"step": step, "event": "plateau_stop"})
        if step % args.checkpoint_every == 0 or step == args.steps or sched.stopped is not None:
            torch.save({"patch": patch.detach().cpu(), "opt": None if use_rs else opt.state_dict(),
                        **({"rs": dict(rs_counts)} if use_rs else {}), "step": step, "best": best,
                        "sched": sched.state_dict()}, ckpt_path)
        if sched.stopped is not None:
            break

    with torch.no_grad():
        for k, it in enumerate(val[:4]):
            if defense is not None:  # patched | defended, native resolution, detections in green
                height, width = it["native"].shape[:2]
                spots = placements(native_boxes(patched_boxes(it["targets"], args.min_person_px), it),
                                   args.patch_scale, size=(height, width), min_person_px=0.0)
                adv = to_uint8(paste(to_tensor(it["native"], device), patch.detach(), spots))
                panels = []
                for img in (adv, defense.erase_numpy(adv)[0]):
                    for x1, y1, x2, y2 in scorer.persons(img):
                        img = cv2.rectangle(img.copy(), (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    panels.append(img)
                cv2.imwrite(str(run / f"sample_{k}.jpg"), np.hstack(panels)[:, :, ::-1])
                continue
            spots = placements(it["targets"], args.patch_scale, min_person_px=args.min_person_px)
            img = to_uint8(paste(to_tensor(it["img"], device), patch.detach(), spots))
            for x1, y1, x2, y2 in scorer.persons(img):
                img = cv2.rectangle(img.copy(), (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.imwrite(str(run / f"sample_{k}.jpg"), img[:, :, ::-1])
    schedule = ({**sched.state_dict(), "alpha_final": rs_alpha(max(last_step, 1), args.steps, args.rs_alpha_init),
                 **rs_counts} if use_rs else {**sched.state_dict(), "lr_final": opt.param_groups[0]["lr"]})
    (run / "summary.json").write_text(json.dumps({"best": best, "config": config,
                                                   "minutes": round((time.time() - t0) / 60, 1),
                                                   "schedule": schedule},
                                                  indent=1, default=str))
    print(f"DONE best {best}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

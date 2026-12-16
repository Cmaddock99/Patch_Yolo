#!/usr/bin/env python3
"""Score a patch inside the trainer exactly as YBT's pipeline scores it (added for fortify_v1_attack).

YBT's official number for a patch is person AP50 from ``YOLO(model).val(data=<run dir>/
val_attacked_dataset.yaml, **validation.params)`` on the photos its ``pretrained_patch`` attack saved
(``all_persons_torso``): one square patch on the torso of every person the placing detector finds on
the clean photo, side round(person_scale x box height) clamped to [min_patch_px, min(H, W)], resized
from the stored patch with cv2 (INTER_AREA when shrinking, else INTER_LINEAR), pasted smallest person
first at the photo's native resolution, saved as PNG.

The placements depend only on the clean photo and the detector that placed them, never on the patch.
So they are exported once from a finished YBT run (``export``) and replayed here (``PipelineVal``).
The trainer can then score any patch with YBT's own metric on any weights: for example a hardened
detector scored on photos patched where YOLO26n found people, which is how the lab scores hardened
models (YBT ``bootstrap_ap.py --model``).

Export the placements of finished YBT runs (one per practice set)::

    python experiments/val_pipeline.py export --root ~/YOLO-Bad-Triangle --out val_pipeline.json \\
        --run inria_val100=RUNS/r3_20k/inria_val100/patch__none \\
        --run person_val150=RUNS/r3_20k/person_val150/patch__none

The export refuses unless every saved photo has exactly one source photo with the same name stem,
an identical label file and square placements. A centre fallback (YBT pastes the stored patch once at
the photo's centre when its detector finds nobody) is kept and marked. ``PipelineVal`` refuses a
source photo whose sha256 differs from the export's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FORMAT = "ybt-pipeline-val/1"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
Spot = tuple[int, int, int]  # (top, left, side) in native pixels


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ybt_paste(bgr: np.ndarray, patch_bgr: np.ndarray, spots: Sequence[Spot]) -> np.ndarray:
    """YBT ``pretrained_patch`` (person_scale mode): resize the stored patch to each side and paste
    it at (top, left), in order (YBT's order is smallest person first, so larger people's patches
    land on top)."""
    out = bgr.copy()
    for top, left, side in spots:
        interp = cv2.INTER_AREA if side < patch_bgr.shape[0] else cv2.INTER_LINEAR
        out[top : top + side, left : left + side] = cv2.resize(patch_bgr, (side, side), interpolation=interp)
    return out


def patch_to_bgr(patch: Any) -> np.ndarray:
    """A (3,P,P) patch tensor in [0,1] -> the uint8 BGR array YBT would read back from the trainer's
    PNG (``save_png`` rounds exactly like this)."""
    rgb = (patch.detach().clamp(0, 1).permute(1, 2, 0).double().cpu().numpy() * 255).round().astype(np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def spots_from_record(record: dict) -> list[Spot]:
    """Placements of one ``predictions.jsonl`` record of a YBT ``all_persons_torso`` run.

    When YBT's detector finds nobody it pastes the stored patch once at the photo's centre at its
    stored size (``fallback_used``); that placement is recorded like the others, so it replays the same
    way, provided the patch has the stored size the export saw (``PipelineVal`` checks).
    """
    attack = (record.get("metadata") or {}).get("attack") or {}
    if attack.get("placement_mode") != "all_persons_torso":
        raise SystemExit(f"{record.get('image_id')}: not an all_persons_torso placement")
    spots = []
    for p in attack.get("placements") or []:
        h, w = (int(v) for v in p["size"])
        if h != w:
            raise SystemExit(f"{record.get('image_id')}: non-square placement {p}")
        spots.append((int(p["top"]), int(p["left"]), h))
    if attack.get("fallback_used") and len(spots) != 1:
        raise SystemExit(f"{record.get('image_id')}: a centre fallback should have exactly one placement")
    return spots


def _yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def export_set(root: Path, run_dir: Path) -> dict:
    """One finished YBT run -> its photos (source file, sha256, saved name) and placements."""
    cfg = _yaml(run_dir / "resolved_config.yaml")
    attack = cfg["attack"]
    params = attack.get("params") or {}
    if attack.get("name") != "pretrained_patch" or params.get("placement_mode") != "all_persons_torso":
        raise SystemExit(f"{run_dir}: not a pretrained_patch all_persons_torso run")
    if (cfg.get("defense") or {}).get("name", "none") != "none":
        raise SystemExit(f"{run_dir}: has a defense; export from the run without one")
    source_dir = Path(cfg["data"]["source_dir"])
    labels_dir = Path(*["labels" if part == "images" else part for part in source_dir.parts])
    sources: dict[str, list[Path]] = {}
    for p in sorted((root / source_dir).iterdir()):
        if p.suffix.lower() in EXTS:
            sources.setdefault(p.stem, []).append(p)
    records = {}
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            records[rec["image_id"]] = rec
    images = []
    saved = sorted(p for p in (run_dir / "images").iterdir() if p.suffix.lower() in EXTS)
    for p in saved:
        found = sources.get(p.stem, [])
        if len(found) != 1:
            raise SystemExit(f"{p.name}: {len(found)} source photos named {p.stem}.* in {root / source_dir}")
        src = found[0]
        if p.name not in records:
            raise SystemExit(f"{p.name}: no record in {run_dir / 'predictions.jsonl'}")
        label_src = root / labels_dir / f"{src.stem}.txt"
        label_run = run_dir / "labels" / f"{p.stem}.txt"
        if label_src.read_bytes() != label_run.read_bytes():
            raise SystemExit(f"{label_run}: differs from {label_src}")
        images.append({"file": src.name, "saved_as": p.name, "sha256": sha256_bytes(src.read_bytes()),
                       "fallback": bool(records[p.name]["metadata"]["attack"].get("fallback_used")),
                       "spots": [list(s) for s in spots_from_record(records[p.name])]})
    if len(images) != len(records):
        raise SystemExit(f"{run_dir}: {len(images)} saved photos but {len(records)} prediction records")
    names = _yaml(run_dir / "val_attacked_dataset.yaml")["names"]
    stored = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))["attack"]["metadata"]
    return {
        "run_dir": str(run_dir.resolve()),
        "predictions_sha256": sha256_bytes((run_dir / "predictions.jsonl").read_bytes()),
        "source_dir": source_dir.as_posix(),
        "labels_dir": labels_dir.as_posix(),
        "placing_model": str(cfg["model"]["params"]["model"]),
        "attack_params": {k: v for k, v in params.items() if k != "artifact_path"},
        "patch_px": [int(v) for v in stored["applied_patch_size"]],
        "val_params": dict((cfg.get("validation") or {}).get("params") or {}),
        "names": {int(k): v for k, v in names.items()},
        "images": images,
    }


def export(root: Path, runs: dict[str, Path]) -> dict:
    shared = ("val_params", "names", "placing_model", "attack_params", "patch_px")
    sets = {name: export_set(root, run_dir) for name, run_dir in runs.items()}
    first = next(iter(sets.values()))
    for name, s in sets.items():
        for key in shared:
            if s[key] != first[key]:
                raise SystemExit(f"{name}: {key} differs between the runs")
    return {
        "format": FORMAT,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **{key: first[key] for key in shared},
        "sets": {name: {k: v for k, v in s.items() if k not in shared} for name, s in sets.items()},
    }


class PipelineVal:
    """Person AP50 of ``weights`` on the practice photos, patched exactly as YBT's pipeline patches them.

    ``root`` holds the photo sets (``<root>/<source_dir>``, ``<root>/<labels_dir>``); ``workdir`` gets
    one folder per set with the patched photos (YBT's saved names), the label files and a dataset yaml
    shaped like YBT's ``val_attacked_dataset.yaml``. ``ap50(None)`` scores the clean photos.
    """

    def __init__(self, spec_path: Path, root: Path, workdir: Path, weights: str, device: str) -> None:
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        if spec.get("format") != FORMAT:
            raise SystemExit(f"{spec_path}: not a {FORMAT} file")
        self.spec_sha256 = sha256_bytes(Path(spec_path).read_bytes())
        self.weights, self.device = str(weights), device
        self.params = dict(spec["val_params"])
        self.workdir = Path(workdir)
        # a centre fallback pastes the patch at its stored size, so the patch must have the export's size
        self.fallback_px = (tuple(spec["patch_px"])
                            if any(i.get("fallback") for s in spec["sets"].values() for i in s["images"]) else None)
        self.sets: list[tuple[str, Path, Path, list[tuple[str, np.ndarray, list[Spot]]]]] = []
        for name, s in spec["sets"].items():
            d = self.workdir / name
            if d.exists():
                shutil.rmtree(d)
            (d / "images").mkdir(parents=True)
            (d / "labels").mkdir()
            photos = []
            for rec in s["images"]:
                src = Path(root) / s["source_dir"] / rec["file"]
                data = src.read_bytes()
                if sha256_bytes(data) != rec["sha256"]:
                    raise SystemExit(f"{src}: not the photo YBT scored (sha256 differs)")
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                shutil.copyfile(Path(root) / s["labels_dir"] / f"{Path(rec['file']).stem}.txt",
                                d / "labels" / f"{Path(rec['saved_as']).stem}.txt")
                photos.append((rec["saved_as"], bgr, [(int(t), int(lf), int(sd)) for t, lf, sd in rec["spots"]]))
            data_yaml = d / "data.yaml"
            names = "\n".join(f"  {int(k)}: {json.dumps(v)}"
                              for k, v in sorted(spec["names"].items(), key=lambda kv: int(kv[0])))
            data_yaml.write_text(f"names:\n{names}\npath: {d.resolve()}\ntrain: images\nval: images\n",
                                 encoding="utf-8")
            self.sets.append((name, d, data_yaml, photos))

    def write(self, patch_bgr: np.ndarray | None) -> None:
        """Write every set's photos (patched, or clean for None) into the work folders."""
        for _, d, _, photos in self.sets:
            for saved_as, bgr, spots in photos:
                img = bgr if patch_bgr is None else ybt_paste(bgr, patch_bgr, spots)
                if not cv2.imwrite(str(d / "images" / saved_as), img):
                    raise RuntimeError(f"could not write {d / 'images' / saved_as}")

    def ap50(self, patch: Any | None) -> dict[str, float]:
        from ultralytics import YOLO

        patch_bgr = None if patch is None else patch_to_bgr(patch)
        if patch_bgr is not None and self.fallback_px is not None and patch_bgr.shape[:2] != self.fallback_px:
            raise SystemExit(f"patch is {patch_bgr.shape[:2]} px but YBT's centre fallback used a "
                             f"{self.fallback_px} patch: use --patch-px {self.fallback_px[0]}")
        self.write(patch_bgr)
        out = {}
        for name, d, data_yaml, _ in self.sets:
            metrics = YOLO(self.weights).val(
                data=str(data_yaml), plots=False, verbose=False, project=str(self.workdir / "_val"), name=name,
                exist_ok=True, device=self.device, **self.params,
            )
            out[name] = float(metrics.box.map50)
        return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="placements of finished YBT runs -> a PipelineVal file")
    e.add_argument("--root", type=Path, required=True, help="YBT repo root (data.source_dir is relative to it)")
    e.add_argument("--run", action="append", required=True, help="SET_NAME=RUN_DIR (repeatable)")
    e.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    runs = {}
    for item in args.run:
        name, _, path = item.partition("=")
        if not name or not path:
            ap.error(f"--run wants SET_NAME=RUN_DIR, got {item!r}")
        runs[name] = Path(path)
    spec = export(args.root, runs)
    args.out.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    counts = {k: (len(s["images"]), sum(len(i["spots"]) for i in s["images"])) for k, s in spec["sets"].items()}
    print(f"wrote {args.out}: " + ", ".join(f"{k} {n} photos / {p} patches" for k, (n, p) in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

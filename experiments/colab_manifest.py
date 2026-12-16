"""Pin the inputs of a Colab run: build a manifest on the lab box, verify it on Colab.

    python colab_manifest.py build OUT.json --file NAME=PATH ... --dir NAME=PATH ... --note KEY=VALUE
    python colab_manifest.py verify MANIFEST.json --path NAME=PATH ...

A file entry is the file's sha256. A dir entry is one sha256 over every file below it (sorted
relative paths, each with its own sha256; ``*.cache`` files are skipped), so a missing, extra or
changed file changes it. ``verify`` recomputes every manifest entry from the given paths, prints
one line each and returns False (exit 1) on any mismatch, missing or unknown entry, so a notebook
stops before spending GPU time on the wrong inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SKIP_SUFFIXES = (".cache",)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_dir(root: Path) -> tuple[str, int]:
    """(sha256 over every file below root, number of files counted)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and not p.name.endswith(SKIP_SUFFIXES)
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(
            f"{path.relative_to(root).as_posix()}\0{sha256_file(path)}\n".encode()
        )
    return digest.hexdigest(), len(files)


def entry(kind: str, path: Path) -> dict:
    if kind == "file":
        if not Path(path).is_file():
            raise FileNotFoundError(f"not a file: {path}")
        return {
            "kind": "file",
            "sha256": sha256_file(path),
            "bytes": Path(path).stat().st_size,
        }
    sha, count = digest_dir(path)
    return {"kind": "dir", "sha256": sha, "files": count}


def build(
    out: Path,
    files: list[tuple[str, str]],
    dirs: list[tuple[str, str]],
    notes: list[tuple[str, str]],
) -> dict:
    entries: dict[str, dict] = {}
    for kind, items in (("file", files), ("dir", dirs)):
        for name, path in items:
            if name in entries:
                raise ValueError(f"duplicate entry name {name!r}")
            entries[name] = entry(kind, Path(path))
    manifest = {"entries": entries, "notes": dict(notes)}
    Path(out).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def verify(manifest_path: Path, paths: list[tuple[str, str]]) -> bool:
    manifest = json.loads(Path(manifest_path).read_text())
    given = dict(paths)
    ok = True
    for name in sorted(manifest["entries"]):
        want = manifest["entries"][name]
        if name not in given:
            print(f"MISSING  {name}: no path given")
            ok = False
            continue
        try:
            got = entry(want["kind"], Path(given[name]))
        except FileNotFoundError as err:
            print(f"MISSING  {name}: {err}")
            ok = False
            continue
        same = got["sha256"] == want["sha256"]
        ok = ok and same
        label = "ok      " if same else "MISMATCH"
        print(
            f"{label} {name}: {got['sha256'][:16]} (want {want['sha256'][:16]}) {given[name]}"
        )
    for name in sorted(set(given) - set(manifest["entries"])):
        print(f"UNKNOWN  {name}: not in the manifest")
        ok = False
    print("ALL INPUTS MATCH" if ok else "INPUTS DO NOT MATCH THE MANIFEST")
    return ok


def pair(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    name, value = text.split("=", 1)
    return name, value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or verify a Colab input manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out", type=Path)
    b.add_argument("--file", type=pair, action="append", default=[])
    b.add_argument("--dir", type=pair, action="append", default=[])
    b.add_argument("--note", type=pair, action="append", default=[])
    v = sub.add_parser("verify")
    v.add_argument("manifest", type=Path)
    v.add_argument("--path", type=pair, action="append", default=[])
    args = ap.parse_args(argv)
    if args.cmd == "build":
        manifest = build(args.out, args.file, args.dir, args.note)
        for name, item in sorted(manifest["entries"].items()):
            print(f"{name}: {item['sha256'][:16]}")
        return 0
    return 0 if verify(args.manifest, args.path) else 1


if __name__ == "__main__":
    sys.exit(main())

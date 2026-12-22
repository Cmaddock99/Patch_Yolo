"""The Drive guards stop a notebook when /content/drive is not a real mount (kd_attack_v1 lesson, 2026-12-17)."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import colab_guards as g  # noqa: E402


def run(code, monkeypatch, *, mount_raises=None, is_mount=True, has_mydrive=True):
    drive = types.SimpleNamespace(calls=[])

    def mount(path):
        drive.calls.append(path)
        if mount_raises:
            raise mount_raises

    drive.mount = mount
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    google = types.ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr("os.path.ismount", lambda p: is_mount and p == "/content/drive")
    monkeypatch.setattr("os.path.isdir", lambda p: has_mydrive and p == "/content/drive/MyDrive")
    exec(compile(code, "<cell>", "exec"), {})
    return drive.calls


def test_cells_compile():
    compile(g.DRIVE_MOUNT, "mount", "exec")
    compile(g.DRIVE_CHECK, "check", "exec")


def test_mount_passes_on_a_real_mount(monkeypatch):
    assert run(g.DRIVE_MOUNT, monkeypatch) == ["/content/drive"]


def test_mount_error_stops_the_notebook(monkeypatch):
    with pytest.raises(RuntimeError, match="did not mount"):
        run(g.DRIVE_MOUNT, monkeypatch, mount_raises=ValueError("Mountpoint must not already contain files"))


@pytest.mark.parametrize("is_mount,has_mydrive", [(False, True), (True, False), (False, False)])
def test_mount_refuses_a_local_folder(monkeypatch, is_mount, has_mydrive):
    with pytest.raises(RuntimeError, match="not a real Google Drive mount"):
        run(g.DRIVE_MOUNT, monkeypatch, is_mount=is_mount, has_mydrive=has_mydrive)


def test_check_refuses_without_mount(monkeypatch):
    run(g.DRIVE_CHECK, monkeypatch)
    with pytest.raises(RuntimeError, match="not mounted"):
        run(g.DRIVE_CHECK, monkeypatch, is_mount=False)

"""Cell text shared by the Colab notebook generators (experiments/make_*_notebook.py).

DRIVE_MOUNT replaces the bare `drive.mount('/content/drive')` line. On 2026-12-17 (kd_attack_v1, session 2) the
mount raised "Mountpoint must not already contain files", Run all carried on, and the run cells wrote every arm to
the VM's own disk under /content/drive/MyDrive/..., saw no checkpoints, retrained everything and lost it when the
runtime ended. Now the mount cell stops unless /content/drive is a real mount point with MyDrive inside, and
DRIVE_CHECK (put at the top of every cell that trains or writes runs) refuses again, so a cell run on its own
can't fall back to local disk either.

Use in a generator:  from colab_guards import DRIVE_MOUNT, DRIVE_CHECK  (experiments/ is the script's folder)
"""

DRIVE_MOUNT = """
import os
from google.colab import drive
try:
    drive.mount('/content/drive')
except Exception as e:  # e.g. 'Mountpoint must not already contain files' after a reconnect
    raise RuntimeError(f'Google Drive did not mount ({e}). Runtime > Disconnect and delete runtime, '
                       'then Run all again. Nothing was trained.') from e
if not (os.path.ismount('/content/drive') and os.path.isdir('/content/drive/MyDrive')):
    raise RuntimeError('/content/drive is not a real Google Drive mount; refusing to train onto the VM disk. '
                       'Runtime > Disconnect and delete runtime, then Run all again.')
print('Drive mounted:', os.path.ismount('/content/drive'))
""".strip("\n")

DRIVE_CHECK = """
import os
if not (os.path.ismount('/content/drive') and os.path.isdir('/content/drive/MyDrive')):
    raise RuntimeError('Google Drive is not mounted: run the mount cell (or Run all) first; refusing to write runs '
                       'to the VM disk')
""".strip("\n")

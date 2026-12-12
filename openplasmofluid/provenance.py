"""Provenance record written into every dataset shard, task file and result (v0.7)."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

from . import PHYSICS_REVISION, __version__


def git_commit(path: str | Path | None = None) -> str:
    try:
        root = Path(path or Path(__file__).resolve().parent.parent)
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("+dirty" if dirty else "") if out.returncode == 0 else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def record() -> dict:
    import numpy
    from .particle.gans import SPHEROID_MODEL
    from .transport import QUAD_PTS
    rec = {"package_version": __version__, "physics_revision": PHYSICS_REVISION,
           "spheroid_model": SPHEROID_MODEL, "transport_quad_pts": QUAD_PTS, "git_commit": git_commit(), "python": platform.python_version(),
           "numpy": numpy.__version__}
    for mod in ("torch", "scipy", "iadpython", "miepython"):
        try:
            rec[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return rec


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

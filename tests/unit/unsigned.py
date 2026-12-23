"""The shipped rule files without the owner's signature, for tests that start unsigned.

The repo's own ``gate.yaml`` and ``governance.yaml`` carry the owner's hash lines. Tests of
signing, refusals and freezes must not depend on whether the owner has signed."""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
from functools import cache
from pathlib import Path

SHIPPED = Path(__file__).resolve().parents[2] / "config/intelligence"
_HASH_LINE = re.compile(r"^(approved_sha256|calibration_sha256): .*$", re.M)


def strip_signatures(config_dir: Path) -> None:
    """Set the hash lines of the rule files in ``config_dir`` (a copy) to null."""
    for name in ("gate.yaml", "governance.yaml"):
        path = config_dir / "intelligence" / name
        if path.exists():
            path.write_text(_HASH_LINE.sub(r"\1: null", path.read_text()))


@cache
def unsigned_intelligence() -> Path:
    """A temporary, read-only-by-convention copy of ``config/intelligence``, unsigned."""
    root = Path(tempfile.mkdtemp(prefix="unsigned-config-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    shutil.copytree(SHIPPED, root / "intelligence")
    strip_signatures(root)
    return root / "intelligence"

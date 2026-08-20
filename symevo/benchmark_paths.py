"""Resolve optional benchmark assets without machine-specific paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_default_cec_root = REPOSITORY_ROOT / "cec2017real"
CEC2017REAL_DIR = Path(
    os.environ.get("SYMEVO_CEC2017REAL_DIR", str(_default_cec_root))
).expanduser().resolve()
CEC2017REAL_CODE_DIR = CEC2017REAL_DIR / "code"


def find_cec2017real_lib() -> Path | None:
    """Return the CEC2017Real shared library for the current platform."""
    if sys.platform == "win32":
        preferred = ("cec17_test_func.dll", "libcec17_test_func.dll")
    elif sys.platform == "darwin":
        preferred = ("libcec17_test_func.dylib",)
    else:
        preferred = ("libcec17_test_func.so",)
    search_dirs = (
        CEC2017REAL_CODE_DIR,
        CEC2017REAL_CODE_DIR / "build",
        CEC2017REAL_CODE_DIR / "build" / "Release",
        CEC2017REAL_CODE_DIR / "build" / "Debug",
    )
    for directory in search_dirs:
        for name in preferred:
            candidate = directory / name
            if candidate.exists():
                return candidate
    return None

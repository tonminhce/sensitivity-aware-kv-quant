"""Names that depend on the machine a run is made on.

The stored results come from the Windows x86-64 workstation. Another machine uses
other CPU kernels, so its values can differ in the last digits. Its raw outputs and
result files therefore get their own names, and it never continues a stored run.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

STORED_HOST = "windows_x86_64"
IS_STORED_HOST = sys.platform == "win32"
HOST_TAG = STORED_HOST if IS_STORED_HOST else f"{'macos' if sys.platform == 'darwin' else sys.platform}_{platform.machine()}"
EXE = ".exe" if sys.platform == "win32" else ""


def matches(path: Path, sha256: str) -> bool:
    """Whether a text file is the one a lock names, ignoring only the line endings.

    The locks were written on Windows, where Git checks text files out with CRLF.
    """
    data = path.read_bytes()
    crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return sha256 in {hashlib.sha256(data).hexdigest(), hashlib.sha256(crlf).hexdigest()}


def raw_dir(j7_dir: Path) -> Path:
    """Directory of the raw outputs made on this machine."""
    return j7_dir / ("raw_runs" if IS_STORED_HOST else f"raw_runs_{HOST_TAG}")


def result_path(folder: Path, stem: str) -> Path:
    """`<stem>_<host>.json` for a result made on this machine."""
    return folder / f"{stem}_{HOST_TAG}.json"


def existing_or_own(folder: Path, stem: str) -> Path:
    """The stored workstation result if there is one, otherwise this machine's file."""
    stored = folder / f"{stem}_{STORED_HOST}.json"
    return stored if stored.exists() else result_path(folder, stem)

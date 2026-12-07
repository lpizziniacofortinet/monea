"""Where Monea keeps its files: ``$MONEA_HOME`` or ``~/.monea``."""

from __future__ import annotations

import os
from pathlib import Path


def monea_home() -> Path:
    base = os.environ.get("MONEA_HOME")
    return Path(base).expanduser() if base else Path.home() / ".monea"

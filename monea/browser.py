"""Open a report or the GUI in the user's browser, including from WSL.

Under WSL (Linux on Windows) there is usually no Linux browser, so Python's
``webbrowser`` hands the file to ``gio``/``xdg-open``, which fails with
"Failed to find default application". There we open it in the Windows
default browser instead: ``wslview`` if installed, else ``explorer.exe`` with
the Windows form of the path. A ``BROWSER`` variable set by the user always
wins, as it does for ``webbrowser``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from pathlib import Path


def is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def _spawn(cmd: list[str]) -> bool:
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    return True


def _windows_path(path: Path) -> str | None:
    try:
        out = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _open_from_wsl(target: Path | str) -> bool:
    if shutil.which("wslview"):
        return _spawn(["wslview", str(target)])
    explorer = shutil.which("explorer.exe")
    if not explorer:
        return False
    if isinstance(target, Path):
        win = _windows_path(target)
        return bool(win) and _spawn([explorer, win])
    return _spawn([explorer, target])


def open_in_browser(target: Path | str) -> bool:
    """Open a local file (``Path``) or a URL (``str``). Returns False if nothing could open it."""
    if isinstance(target, Path):
        target = target.resolve()
    if not os.environ.get("BROWSER") and is_wsl():
        # No Linux fallback here: under WSL, webbrowser would start xdg-open/gio, which report success
        # before failing with "Failed to find default application", hiding where the file is.
        return _open_from_wsl(target)
    try:
        return webbrowser.open(target.as_uri() if isinstance(target, Path) else target)
    except webbrowser.Error:
        return False


def open_or_tell(target: Path | str, stream) -> None:
    """Open ``target``; if that fails, say where it is instead of leaving the user with a cryptic error."""
    if not open_in_browser(target):
        print(f"Could not open a browser; open {target} yourself.", file=stream)

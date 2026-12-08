"""Opening reports and the GUI, including from WSL where Linux has no browser."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from monea import browser


@pytest.fixture
def calls(monkeypatch):
    seen: list = []
    monkeypatch.delenv("BROWSER", raising=False)
    monkeypatch.setattr(browser, "_spawn", lambda cmd: seen.append(("spawn", cmd)) or True)
    monkeypatch.setattr(browser.webbrowser, "open", lambda url: seen.append(("webbrowser", url)) or True)
    return seen


def test_wsl_prefers_wslview(monkeypatch, calls, tmp_path):
    monkeypatch.setattr(browser, "is_wsl", lambda: True)
    monkeypatch.setattr(browser.shutil, "which", lambda name: "/usr/bin/wslview" if name == "wslview" else None)
    assert browser.open_in_browser(tmp_path / "r.html")
    assert calls == [("spawn", ["wslview", str((tmp_path / "r.html").resolve())])]


def test_wsl_without_wslview_uses_explorer_with_the_windows_path(monkeypatch, calls, tmp_path):
    monkeypatch.setattr(browser, "is_wsl", lambda: True)
    monkeypatch.setattr(browser.shutil, "which", lambda name: "/mnt/c/Windows/explorer.exe" if name == "explorer.exe"
                        else None)
    monkeypatch.setattr(browser, "_windows_path", lambda p: r"C:\Users\me\r.html")
    assert browser.open_in_browser(tmp_path / "r.html")
    assert calls == [("spawn", ["/mnt/c/Windows/explorer.exe", r"C:\Users\me\r.html"])]
    calls.clear()
    assert browser.open_in_browser("http://127.0.0.1:8765/?token=x")  # URLs go as they are
    assert calls == [("spawn", ["/mnt/c/Windows/explorer.exe", "http://127.0.0.1:8765/?token=x"])]


def test_browser_variable_and_plain_linux_use_webbrowser(monkeypatch, calls, tmp_path):
    monkeypatch.setattr(browser, "is_wsl", lambda: True)
    monkeypatch.setenv("BROWSER", "firefox")
    browser.open_in_browser(tmp_path / "r.html")
    monkeypatch.delenv("BROWSER")
    monkeypatch.setattr(browser, "is_wsl", lambda: False)
    browser.open_in_browser("http://127.0.0.1:1/")
    assert calls == [("webbrowser", (tmp_path / "r.html").resolve().as_uri()), ("webbrowser", "http://127.0.0.1:1/")]


def test_failure_says_where_the_file_is(monkeypatch):
    monkeypatch.setattr(browser, "open_in_browser", lambda target: False)
    out = io.StringIO()
    browser.open_or_tell(Path("/tmp/r.html"), out)
    assert "open /tmp/r.html yourself" in out.getvalue()


def test_wsl_without_windows_launchers_reports_failure_instead_of_trying_xdg_open(monkeypatch, calls, tmp_path):
    monkeypatch.setattr(browser, "is_wsl", lambda: True)
    monkeypatch.setattr(browser.shutil, "which", lambda name: None)  # no wslview, Windows interop off
    assert browser.open_in_browser(tmp_path / "r.html") is False
    assert calls == []  # webbrowser (xdg-open/gio) not attempted

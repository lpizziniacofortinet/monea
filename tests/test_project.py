"""Project metadata consistency."""

from pathlib import Path

import monea

ROOT = Path(__file__).resolve().parents[1]


def test_changelog_has_entry_for_current_version():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{monea.__version__}]" in changelog, "bump CHANGELOG.md when changing __version__"


def test_pyproject_reads_version_from_package():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in text and 'attr = "monea.__version__"' in text


def test_bundled_chart_library_has_licence_and_notice():
    assets = ROOT / "monea" / "reporting" / "assets"
    for name in ("lightweight-charts.standalone.production.js", "LIGHTWEIGHT_CHARTS_LICENSE",
                 "LIGHTWEIGHT_CHARTS_NOTICE", "dashboard.html"):
        assert (assets / name).is_file(), name

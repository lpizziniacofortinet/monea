"""Build the demo watchlist dashboard from synthetic data and screenshot it.

    python docs/scripts/make_dashboard_demo.py [--chrome /path/to/chrome]

Writes docs/demo/watchlist-demo.html (open it in a browser) and, if
Playwright is installed (``pip install playwright && playwright install
chromium``), the screenshots in docs/images/. No network access needed.
The tickers are invented (DEMO-AX, ...) and every price is synthetic, produced by
Monea's demo provider through the same scan pipeline as live data.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from monea import MoneaConfig  # noqa: E402
from monea.reporting.html import render_dashboard  # noqa: E402

DEMO = ROOT / "docs" / "demo" / "watchlist-demo.html"
IMAGES = ROOT / "docs" / "images"

TICKERS = ["DEMO-AX", "DEMO-BR", "DEMO-CY", "DEMO-DL", "DEMO-EV", "DEMO-FN", "DEMO-GQ", "DEMO-HS",
           "DEMO-JT", "DEMO-KP", "SPY"]


def build() -> Path:
    """Run the real scan pipeline on the synthetic demo provider (market and sector factors included)."""
    from monea.data import demo_loader
    from monea.services import scan_tickers

    cfg = MoneaConfig()
    out = scan_tickers(TICKERS, cfg, demo_loader)
    errors = {**out.errors, "DEMO-ZZ": "No data for DEMO-ZZ (period=2y, interval=1d); check the symbol"}
    html = render_dashboard(out.items, errors, cfg, generated=datetime(2026, 12, 7, 17, 40), demo=True,
                            correlation=out.correlation)
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    DEMO.write_text(html, encoding="utf-8")
    print("wrote", DEMO)
    return DEMO


async def shoot(path: Path, chrome: str | None) -> None:
    from playwright.async_api import async_playwright

    url = path.resolve().as_uri()
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        shots = [  # (scheme, width, height, file, ticker to open, element to capture)
            ("light", 1360, 900, "dashboard.png", None, ".board"),
            ("light", 1360, 900, "dashboard_correlation.png", None, "#corr"),
            ("light", 1360, 1250, "dashboard_detail.png", "DEMO-AX", None),
            ("dark", 1360, 1250, "dashboard_dark.png", "DEMO-HS", None),
            ("light", 390, 844, "dashboard_mobile.png", "DEMO-AX", None),
        ]
        for scheme, w, h, name, ticker, element in shots:
            page = await browser.new_page(viewport={"width": w, "height": h}, color_scheme=scheme,
                                          device_scale_factor=2 if w < 500 else 1)
            await page.goto(url + (f"#{ticker}" if ticker else ""))
            await page.wait_for_timeout(700)
            target = page.locator(element) if element else page
            await target.screenshot(path=str(IMAGES / name))
            print("wrote", IMAGES / name)
            await page.close()
        await browser.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", help="Chrome/Chromium executable (default: Playwright's own)")
    args = ap.parse_args()
    path = build()
    try:
        asyncio.run(shoot(path, args.chrome))
    except ImportError:
        print("Playwright not installed: skipped screenshots")


if __name__ == "__main__":
    main()

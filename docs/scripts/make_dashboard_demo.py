"""Build the demo watchlist dashboard from synthetic data and screenshot it.

    python docs/scripts/make_dashboard_demo.py [--chrome /path/to/chrome]

Writes docs/demo/watchlist-demo.html (open it in a browser) and, if
Playwright is installed (``pip install playwright && playwright install
chromium``), the screenshots in docs/images/. No network access needed.
The tickers are invented (DEMO-AX, ...): every price is synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from monea import MoneaConfig, analyze  # noqa: E402
from monea.cli import _rank_key  # noqa: E402
from monea.reporting.html import ScanItem, render_dashboard  # noqa: E402

DEMO = ROOT / "docs" / "demo" / "watchlist-demo.html"
IMAGES = ROOT / "docs" / "images"

# ticker -> (seed, drift per 130-bar regime)
SPECS = {
    "DEMO-AX": (11, [0.0, 0.002, 0.0025, 0.002]),
    "DEMO-BR": (12, [0.001, -0.001, -0.0025, -0.002]),
    "DEMO-CY": (13, [0.0]),
    "DEMO-DL": (14, [0.002, -0.002, 0.0015, 0.0]),
    "DEMO-EV": (15, [-0.001, 0.0, 0.002, 0.003]),
    "DEMO-FN": (16, [0.0015, 0.0015, -0.0005, -0.003]),
    "DEMO-GQ": (17, [0.0003]),
    "DEMO-HS": (18, [-0.002, -0.001, 0.0, 0.0005]),
    "DEMO-JT": (19, [0.0]),
    "DEMO-KP": (20, [0.0025, 0.0, -0.0015, 0.001]),
}


def market(seed: int, drifts: list[float], vol: float = 0.014, n: int = 520) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = np.resize(np.repeat(drifts, 130), n)
    c = 50 * np.exp(np.cumsum(mu + rng.normal(0, vol, n))) * (1 + seed % 7)
    o = np.concatenate([[c[0]], c[:-1]]) * (1 + rng.normal(0, vol / 4, n))
    sp = np.abs(rng.normal(0, vol / 2, n)) * c
    idx = pd.bdate_range(end="2026-12-04", periods=n)
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + sp, "Low": np.minimum(o, c) - sp, "Close": c,
                         "Volume": rng.integers(400_000, 2_000_000, n).astype(float)}, index=idx)


def build() -> Path:
    cfg = MoneaConfig()
    items = []
    for t, (seed, drifts) in SPECS.items():
        df = market(seed, drifts)
        items.append(ScanItem(t, df, analyze(df, cfg, ticker=t)))
    items.sort(key=lambda i: _rank_key(i.analysis))
    html = render_dashboard(items, {"DEMO-ZZ": "No data for DEMO-ZZ (period=2y, interval=1d); check the symbol"},
                            cfg, generated=datetime(2026, 12, 7, 17, 40))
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
            ("light", 1360, 900, "dashboard.png", None, ".wrap"),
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

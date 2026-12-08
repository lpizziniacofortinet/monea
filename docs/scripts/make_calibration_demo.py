"""Run the calibration on synthetic prices and screenshot the report.

    python docs/scripts/make_calibration_demo.py [--jobs N]

Writes docs/demo/calibration-demo.html and, if Playwright is installed,
docs/images/calibration_report.png. Every price comes from Monea's demo
provider, so the figures say nothing about real markets; the page says so.
Takes a few minutes. Nothing is saved to your Monea home.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from monea import MoneaConfig  # noqa: E402
from monea.calibration.store import json_ready  # noqa: E402
from monea.data import demo_loader  # noqa: E402
from monea.reporting.calibration_report import calibration_html  # noqa: E402
from monea.services import calibrate  # noqa: E402

HTML = ROOT / "docs" / "demo" / "calibration-demo.html"
IMAGE = ROOT / "docs" / "images" / "calibration_report.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    result = json_ready(calibrate(MoneaConfig(), demo_loader, jobs=args.jobs, demo=True,
                                  progress=lambda k, n, t: print(f"\r{t[:50]:<50}", end="", flush=True)))
    print()
    HTML.parent.mkdir(parents=True, exist_ok=True)
    HTML.write_text(calibration_html(result), encoding="utf-8")
    print(f"wrote {HTML}")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed: skipping the screenshot")
        return
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1)
        page.goto(HTML.as_uri())
        box = page.locator("section").nth(1).bounding_box()
        clip = {"x": 0, "y": 0, "width": 1100, "height": box["y"] + box["height"] + 16}
        page.screenshot(path=str(IMAGE), full_page=True, clip=clip)
        browser.close()
    print(f"wrote {IMAGE}")


if __name__ == "__main__":
    main()

"""Open a dashboard inside a sandboxed ``srcdoc`` iframe, as chat and mail previews do.

    python docs/scripts/check_dashboard_sandbox.py docs/demo/watchlist-demo.html [--chrome PATH] [--shot out.png]

Needs Playwright with Chromium. Opens and closes the first row and exits
non-zero if the chart did not render or the page logged an error.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import sys
import tempfile
from pathlib import Path


async def check(page_file: Path, chrome: str | None, shot: str | None) -> int:
    from playwright.async_api import async_playwright

    doc = html.escape(page_file.read_text(encoding="utf-8"), quote=True)
    host = Path(tempfile.gettempdir()) / "monea-sandbox-host.html"
    host.write_text(
        '<!doctype html><iframe id="f" style="width:1300px;height:1100px" '
        f'sandbox="allow-scripts" srcdoc="{doc}"></iframe>',
        encoding="utf-8",
    )
    errors: list[str] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
        page = await browser.new_page(viewport={"width": 1340, "height": 1150})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(host.as_uri())
        frame = page.frame_locator("#f")
        await frame.locator("tr.row .tk").first.click()
        await page.wait_for_timeout(600)
        canvases = await frame.locator("tr.detail canvas").count()
        if shot:
            await page.screenshot(path=shot)
        await frame.locator("tr.row .tk").first.click()
        await page.wait_for_timeout(200)
        closed = await frame.locator("tr.detail").count() == 0
        await browser.close()
    print(f"chart canvases: {canvases}, closed again: {closed}, errors: {errors or 'none'}")
    return 0 if canvases and closed and not errors else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("page", type=Path)
    ap.add_argument("--chrome", help="Chrome/Chromium executable (default: Playwright's own)")
    ap.add_argument("--shot", help="Save a screenshot with the first row open")
    args = ap.parse_args()
    sys.exit(asyncio.run(check(args.page, args.chrome, args.shot)))


if __name__ == "__main__":
    main()

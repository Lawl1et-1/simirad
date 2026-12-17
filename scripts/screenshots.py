"""Reproducible screenshots of the running SimiRad app (Playwright driving the installed Chrome; no browser download).

Captures, at a desktop (1400 px) and a laptop (1100 px) viewport:
  <tag>_main_<size>.png     the page as it opens
  <tag>_results_<size>.png  after searching with an example query (viewport and full page)

usage:  python scripts/screenshots.py --url http://127.0.0.1:7860 --query path/to/query.png --out docs/screenshots --tag after
Only use queries whose results may be published (no Montgomery / Shenzhen images: NLM terms).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import simirad  # noqa: F401  (routes TMP to the configured cache dir, so the browser profile is not written to C:)

SIZES = {"desktop": (1400, 900), "laptop": (1100, 760)}


def capture(url: str, query: Path, out: Path, tag: str, sources: list[str] | None = None,
            locale: str = "fr-FR") -> list[Path]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for size, (w, h) in SIZES.items():
            page = browser.new_page(viewport={"width": w, "height": h}, locale=locale)
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(1500)
            shots.append(out / f"{tag}_main_{size}.png")
            page.screenshot(path=str(shots[-1]))
            page.locator("input[type=file]").first.set_input_files(str(query))
            page.wait_for_timeout(1500)
            if sources:  # pick sources in the multiselect (optional)
                box = page.get_by_label("Source", exact=False).first
                for s in sources:
                    box.click()
                    box.fill(s)
                    page.keyboard.press("Enter")
                page.keyboard.press("Escape")
            page.get_by_role("button", name="Find similar exams").first.click()
            t0 = time.time()
            while time.time() - t0 < 60:
                if page.locator("img[alt*='retrieved exam'], img[alt*='Retrieved exam']").count() or \
                        page.get_by_text("No similar exam found").count() or page.get_by_text("Unsupported image").count():
                    break
                page.wait_for_timeout(500)
            page.wait_for_timeout(1500)
            shots.append(out / f"{tag}_results_{size}.png")
            page.screenshot(path=str(shots[-1]))
            shots.append(out / f"{tag}_results_{size}_full.png")
            page.screenshot(path=str(shots[-1]), full_page=True)
            page.close()
        browser.close()
    return shots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--tag", default="after")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--locale", default="fr-FR", help="browser locale (the UI must stay English in any locale)")
    args = ap.parse_args()
    for s in capture(args.url, Path(args.query), Path(args.out), args.tag, args.sources, args.locale):
        print(s)


if __name__ == "__main__":
    main()

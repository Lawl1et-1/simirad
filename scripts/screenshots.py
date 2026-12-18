"""Reproducible screenshots of the running SimiRad app (Playwright driving the installed Chrome; no browser download).

Captures, at a desktop (1400 px) and a laptop (1100 px) viewport:
  <tag>_main_<size>.png              the page as it opens
  <tag>_results_<size>[_full].png    after one search (viewport, and full page)

usage:  python scripts/screenshots.py --serve --query path/to/query.png --out docs/screenshots --tag after
        python scripts/screenshots.py --serve --text "pleural effusion" --tag text            (text only)
        python scripts/screenshots.py --serve --query q.png --region 0.55 0.15 0.95 0.55 --tag region
        (--serve starts the app on --port for the capture and stops it afterwards; without it, --url must be
        running. --region takes two corners as fractions of the image width and height.)
Only use queries whose results may be published (no Montgomery / Shenzhen images: NLM terms).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import simirad  # noqa: F401  (routes TMP to the configured cache dir, so the browser profile is not written to C:)

SIZES = {"desktop": (1400, 900), "laptop": (1100, 760)}


def _search(page, query: Path | None, text: str | None, region, heatmaps: bool, sources: list[str] | None):
    if query is not None:
        page.locator("input[type=file]").first.set_input_files(str(query))
        page.wait_for_timeout(1500)
    if region is not None:
        page.locator("#sr-region").first.click(position={"x": 30, "y": 15})
        img = page.locator("#sr-picker img").first
        img.wait_for(timeout=30000)
        page.wait_for_timeout(2500)
        box = img.bounding_box()
        for fx, fy in ((region[0], region[1]), (region[2], region[3])):
            page.mouse.click(box["x"] + fx * box["width"], box["y"] + fy * box["height"])
            page.wait_for_timeout(2500)
    if sources:
        dropdown = page.get_by_label("Source / institution").first
        for s in sources:
            dropdown.click()
            dropdown.fill(s)
            page.keyboard.press("Enter")
        page.keyboard.press("Escape")
    if heatmaps:
        page.locator("#sr-heat input[type=checkbox]").first.check()
    if text:
        page.locator("#sr-text textarea").first.fill(text)
        page.wait_for_timeout(500)
    page.locator("#sr-search").first.click()
    t0 = time.time()
    while time.time() - t0 < 90:
        if page.locator(".sr-card").count() or page.locator("text=/No similar exam found|Aucun examen similaire|"
                                                            "Unsupported image type|Type d'image non pris/").count():
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(1500)


def capture(url: str, query: Path | None, out: Path, tag: str, sources: list[str] | None = None,
            locale: str = "fr-FR", heatmaps: bool = False, text: str | None = None, region=None,
            params: str = "") -> list[Path]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for size, (w, h) in SIZES.items():
            page = browser.new_page(viewport={"width": w, "height": h}, locale=locale)
            page.goto(url + (f"/?{params}" if params else ""), wait_until="load")  # not "networkidle": Gradio
            # keeps a session heartbeat open
            page.locator("#sr-search").first.wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            shots.append(out / f"{tag}_main_{size}.png")
            page.screenshot(path=str(shots[-1]))
            _search(page, query, text, region, heatmaps, sources)
            heads = page.locator(".sr-head").all_inner_texts()
            print(f"[{tag} {size}] cards:", " | ".join(h.split("·")[-1].strip() for h in heads) or "none")
            if any(name in h for h in heads for name in ("Montgomery", "Shenzhen")):
                print(f"[{tag} {size}] WARNING: NLM TB images on screen: do not publish these screenshots")
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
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
    ap.add_argument("--query", default=None)
    ap.add_argument("--text", default=None, help="text query (alone, or with --query)")
    ap.add_argument("--region", nargs=4, type=float, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--tag", default="after")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--locale", default="fr-FR", help="browser locale (the UI must stay English in any locale)")
    ap.add_argument("--serve", action="store_true", help="start the app for the capture, then stop it")
    ap.add_argument("--heatmaps", action="store_true", help="tick 'Show similarity heatmaps' before searching")
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--params", default="", help="URL query, e.g. 'lang=fr&__theme=dark'")
    args = ap.parse_args()
    if args.query is None and not args.text:
        ap.error("give --query, --text or both")
    demo = None
    if args.serve:
        from simirad.app import launch, make_demo
        from simirad.config import load_config

        cfg = load_config()
        demo = make_demo(cfg)
        launch(demo, cfg, port=args.port, prevent_thread_lock=True, quiet=True)
        args.url = f"http://127.0.0.1:{args.port}"
    try:
        for s in capture(args.url, Path(args.query) if args.query else None, Path(args.out), args.tag, args.sources,
                         args.locale, args.heatmaps, args.text, args.region, args.params):
            print(s)
    finally:
        if demo is not None:
            demo.close()


if __name__ == "__main__":
    main()

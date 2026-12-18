"""Check the published browser demo end to end in headless Chrome: loading (and, on a second visit, the browser cache),
an image search, the guard, a region search, a quick-pick text search, both languages and themes, desktop and phone
widths. Screenshots go to --out.

    python scripts/web_live_check.py --url https://lawl1et-1.github.io/simirad/demo/
    python scripts/web_live_check.py --local      # this checkout's docs/ with the published Hugging Face assets
"""

import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from simirad.webtest import DOCS, StaticServer, launch_chrome


def search(page):
    before = page.evaluate("window.simirad.searches")
    page.click("#sr-search")
    page.wait_for_function(f"window.simirad.searches > {before}", timeout=900000)
    return page.evaluate("window.simirad.view()")


def visit(context, url, out, tag, problems):
    page = context.new_page()
    page.on("pageerror", lambda e: problems.append(f"{tag} pageerror: {e}"))
    page.on("console", lambda m: m.type == "error" and problems.append(f"{tag} console: {m.text[:200]}"))
    page.on("response", lambda r: r.status >= 400 and not r.url.endswith("favicon.ico")
            and problems.append(f"{tag} HTTP {r.status} {r.url[:150]}"))
    t = time.time()
    page.goto(url)
    page.wait_for_function("window.simirad && (window.simirad.ready() || window.simirad.error())", timeout=1800000)
    err = page.evaluate("window.simirad.error()")
    ready_s = time.time() - t
    print(f"[{tag}] ready in {ready_s:.1f} s, error={err!r}, status: {page.inner_text('#sr-status')[:120]!r}")
    return page, ready_s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--out", default="D:/cache/tmp/live")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as p:
        srv = StaticServer({"": DOCS}).__enter__() if args.local else None
        base = (srv.url + "/demo/") if srv else args.url
        sep = "&" if "?" in base else "?"
        browser = launch_chrome(p)
        context = browser.new_context(viewport={"width": 1400, "height": 950})
        page, first = visit(context, f"{base}{sep}debug=1", out, "first visit", problems)
        page.click(".example >> nth=0")
        page.wait_for_function("window.simirad.queries > 0")
        v = search(page)
        print("[image]", v["status"], v["mode"], v["ids"], [round(s, 3) for s in v["scores"]])
        page.screenshot(path=str(out / "en_dark_desktop.png"))
        page.click(".example >> nth=4")
        page.wait_for_function("window.simirad.queries > 1")
        v = search(page)
        print("[guard]", v["status"])
        page.click(".example >> nth=2")
        page.wait_for_function("window.simirad.queries > 2")
        page.click("#sr-region > summary")
        picker = page.locator("#sr-picker")
        picker.scroll_into_view_if_needed()
        box = picker.bounding_box()
        picker.click(position={"x": box["width"] * 0.18, "y": box["height"] * 0.30})
        picker.click(position={"x": box["width"] * 0.45, "y": box["height"] * 0.62})
        t = time.time()
        v = search(page)
        print(f"[region] {v['status']} {v['mode']} {v['ids']} ({time.time() - t:.1f} s incl. features)")
        page.click("#sr-clear-region")
        page.click("#sr-remove")
        before = page.evaluate("window.simirad.searches")
        page.click(".chip[data-f='effusion']")                 # a quick pick runs the keyword search itself
        page.wait_for_function(f"window.simirad.searches > {before}", timeout=900000)
        v = page.evaluate("window.simirad.view()")
        print("[keyword quick pick]", v["status"], v["mode"], v["ids"])
        page.fill("#sr-text", "pneumonia")
        v = search(page)
        print("[keyword typed]", v["status"], v["mode"], v["ids"], "|", page.inner_text("#sr-summary")[:160].replace("\n", " "))
        page.click("[data-set-lang='fr']")
        page.click("#theme-toggle")
        page.wait_for_timeout(500)
        page.screenshot(path=str(out / "fr_light_desktop.png"))
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(500)
        page.screenshot(path=str(out / "fr_light_phone.png"))
        page.click("[data-set-lang='en']")
        page.click("#theme-toggle")
        page.wait_for_timeout(500)
        page.screenshot(path=str(out / "en_dark_phone.png"))
        page.close()
        page, second = visit(context, f"{base}{sep}debug=1", out, "second visit", problems)
        print(f"[cache] first visit {first:.1f} s, second visit {second:.1f} s")
        browser.close()
        if srv:
            srv.__exit__(None, None, None)
    print("problems:", problems or "none")


if __name__ == "__main__":
    main()

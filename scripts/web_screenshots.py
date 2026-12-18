"""Screenshots of the browser demo for the README and the project page (docs/assets/*.jpg), from a local copy of the
web assets, in headless Chrome. Only the public archive is in the demo, so no NLM TB image can appear.

    python scripts/web_screenshots.py [--assets D:/cache/simirad_web/upload/web] [--theme dark] [--lang en]
"""

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from simirad.webtest import DOCS, StaticServer, launch_chrome

OUT = DOCS / "assets"


def search(page):
    before = page.evaluate("window.simirad.searches")
    page.click("#sr-search")
    page.wait_for_function(f"window.simirad.searches > {before}", timeout=900000)
    page.wait_for_function("[...document.querySelectorAll('#sr-cards img')].every(i => i.complete)", timeout=60000)
    page.wait_for_timeout(700)


def shot(page, name, size, top_selector=".cols"):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate(f"document.querySelector('{top_selector}').scrollIntoView()")
    page.evaluate("window.scrollBy(0, -66)")         # the sticky top bar is 54 px high
    page.wait_for_timeout(500)
    png = page.screenshot()
    Image.open(io.BytesIO(png)).convert("RGB").save(OUT / f"{name}.jpg", "JPEG", quality=86, optimize=True)
    print("wrote", OUT / f"{name}.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default="D:/cache/simirad_web/upload/web")
    ap.add_argument("--theme", default="dark")
    ap.add_argument("--lang", default="en")
    args = ap.parse_args()
    with StaticServer({"": DOCS, "/assets": Path(args.assets)}) as srv, sync_playwright() as p:
        browser = launch_chrome(p)
        page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1)
        page.goto(f"{srv.url}/demo/?assets=/assets/&debug=1&lang={args.lang}&theme={args.theme}")
        page.wait_for_function("window.simirad && window.simirad.ready()", timeout=900000)
        page.click(".example >> nth=0")
        page.wait_for_function("window.simirad.state.query !== null")
        search(page)
        shot(page, "results", (1400, 900))
        page.check("#sr-heat")
        page.wait_for_function("window.simirad.view() && window.simirad.view().heat !== null", timeout=900000)
        page.wait_for_timeout(1500)
        page.evaluate("document.querySelector('#sr-cards').scrollIntoView()")
        shot(page, "heatmaps", (1400, 900), "#sr-summary")
        page.uncheck("#sr-heat")
        if page.evaluate("!!window.simirad.state.archive.manifest.regions"):
            page.click("#sr-region > summary")
            picker = page.locator("#sr-picker")
            picker.scroll_into_view_if_needed()
            box = picker.bounding_box()
            picker.click(position={"x": box["width"] * 0.18, "y": box["height"] * 0.30})
            picker.click(position={"x": box["width"] * 0.45, "y": box["height"] * 0.62})
            page.wait_for_function("window.simirad.state.box && window.simirad.state.box.box")
            search(page)
            assert page.evaluate("window.simirad.view().mode") == "region"
            shot(page, "region", (1400, 900), "#sr-region")
            page.click("#sr-clear-region")
            page.click("#sr-region > summary")
        page.click("#sr-remove")
        page.fill("#sr-text", "pleural effusion")
        search(page)
        shot(page, "text", (1100, 760), ".cols")
        browser.close()


if __name__ == "__main__":
    main()

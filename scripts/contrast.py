"""WCAG 2 contrast ratios of the site's, the web demo's and the Gradio app's colour pairs (teal accent), light and dark.

Text needs >= 4.5:1; focus rings and other non-text indicators need >= 3:1 against what they sit on. Focus rings are
drawn 2 px outside the focused element (outline-offset), so they sit on the page background or a surface, also around
the teal buttons.

    python scripts/contrast.py
"""

PALETTES = {
    "dark": {"bg": "#0f1115", "surface": "#161a20", "text": "#e6e8eb", "muted": "#a8afb8", "accent": "#2dd4bf",
             "accent-text": "#042f2e", "link": "#5eead4", "focus": "#5eead4", "error": "#fca5a5", "error-bg": "#2a1215"},
    "light": {"bg": "#ffffff", "surface": "#f6f8fa", "text": "#1f2328", "muted": "#57606a", "accent": "#0f766e",
              "accent-text": "#ffffff", "link": "#0f766e", "focus": "#0f766e", "error": "#b91c1c", "error-bg": "#fef2f2"},
}
TEXT = [("text", "bg"), ("text", "surface"), ("muted", "bg"), ("muted", "surface"), ("link", "bg"), ("link", "surface"),
        ("accent-text", "accent"), ("error", "error-bg")]
NON_TEXT = [("focus", "bg"), ("focus", "surface"), ("accent", "bg"), ("accent", "surface")]


def luminance(hex_colour: str) -> float:
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# The Gradio app (simirad.app.THEME): its primary button, and the accent of checkboxes and sliders, on the page.
GRADIO_TEXT = [("button_primary_text_color", "button_primary_background_fill"),
               ("button_primary_text_color", "button_primary_background_fill_hover")]
GRADIO_NON_TEXT = [("color_accent", "background_fill_primary"), ("button_primary_background_fill", "background_fill_primary")]
NAMED = {"white": "#ffffff", "black": "#000000"}


def gradio_colour(theme, name: str, dark: bool) -> str:
    """Resolve a Gradio theme variable ("*primary_700", "white", "#0f766e") to a hex colour."""
    value = (getattr(theme, name + "_dark", None) if dark else None) or getattr(theme, name)
    while isinstance(value, str) and value.startswith("*"):
        ref = value[1:]
        value = (getattr(theme, ref + "_dark", None) if dark else None) or getattr(theme, ref)
    return NAMED.get(value, value)


# The app's keyword-search styles (app.CSS: .sr-tier-*, .sr-why mark), on the card and the evidence box backgrounds.
KEYWORD_TEXT = {False: [("#0f766e", "background_fill_primary"), ("#0f766e", "background_fill_secondary"),
                        ("#92400e", "background_fill_primary"), ("#92400e", "background_fill_secondary"),
                        ("#134e4a", "#ccfbf1")],
                True: [("#5eead4", "background_fill_primary"), ("#5eead4", "background_fill_secondary"),
                       ("#fcd34d", "background_fill_primary"), ("#fcd34d", "background_fill_secondary"),
                       ("#ccfbf1", "#134e4a")]}


def gradio_rows():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from simirad.app import THEME
    for dark in (False, True):
        for pairs, need, kind in ((GRADIO_TEXT, 4.5, "text"), (GRADIO_NON_TEXT, 3.0, "non-text")):
            for fg, bg in pairs:
                yield (f"gradio-{'dark' if dark else 'light'}", kind, fg, bg,
                       gradio_colour(THEME, fg, dark), gradio_colour(THEME, bg, dark), need)
        for fg, bg in KEYWORD_TEXT[dark]:
            yield (f"gradio-{'dark' if dark else 'light'}", "text", "keyword " + fg, bg, fg,
                   bg if bg.startswith("#") else gradio_colour(THEME, bg, dark), 4.5)


def main() -> int:
    bad = 0
    for theme, kind, fg, bg, a, b, need in gradio_rows():
        r = ratio(a, b)
        bad += r < need
        print(f"{theme:12s} {kind:8s} {fg} ({a}) on {bg} ({b}) {r:5.2f}:1 {'ok' if r >= need else 'FAIL'}")
    for theme, p in PALETTES.items():
        for pairs, need, kind in ((TEXT, 4.5, "text"), (NON_TEXT, 3.0, "non-text")):
            for fg, bg in pairs:
                r = ratio(p[fg], p[bg])
                ok = r >= need
                bad += not ok
                print(f"{theme:5s} {kind:8s} {fg:>11s} on {bg:<9s} {r:5.2f}:1 {'ok' if ok else 'FAIL'}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())

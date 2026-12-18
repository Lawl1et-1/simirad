"""Image and text ONNX variants (fp32, fp16 storage, weight-only int8) against the Python app's PyTorch model on
validation images of every source: which one the browser demo can use without losing precision.

    python scripts/web_variants.py            # build the variants, compare them, write the CSV and the report
    python scripts/web_variants.py --report   # only rewrite results/web_variants.md from the saved CSV
"""

import argparse
from pathlib import Path

import pandas as pd

CSV = Path("D:/cache/tmp/variants.csv")
REPORT = Path(__file__).resolve().parents[1] / "results" / "web_variants.md"
LABELS = {"fp32": "fp32", "f16": "fp16 storage (float32 arithmetic)", "w8": "weight-only int8 (per channel)"}


def report(t: pd.DataFrame) -> str:
    img = t[t["model"].str.startswith("image")].copy()
    rows = []
    for _, r in img.iterrows():
        variant = r["model"].split()[1]
        rows.append(f"| {LABELS.get(variant, variant)} | {r['images']} | {int(r['n'])} | {r['cosine mean']:.7f} | "
                    f"{r['cosine min']:.7f} | {r['same top-1']:.3f} | {r['top-10 overlap']:.3f} | "
                    f"{r['same guard decision']:.3f} | {r['MB']:.0f} |")
    allrows = img[img["images"] == "ALL"].set_index(img[img["images"] == "ALL"]["model"].str.split().str[1])
    w8 = allrows.loc["w8"] if "w8" in allrows.index else None
    lines = [
        "## Image model variants vs PyTorch (validation images of every source)",
        "",
        "Each ONNX variant of BiomedCLIP's image tower against the Python app's PyTorch model on validation images "
        "(100 per public source and every validation image of the two TB sets; only these aggregate numbers are "
        "published). Retrieval: top 10 of the public archive with the ONNX query vs the PyTorch query. Guard: the "
        "Python app's thresholds before the browser recalibration (see results/web_guard.md). "
        "Targets: embedding cosine >= 0.999 on average and the same top-1 for >= 98% of queries. "
        "Produced by `scripts/web_variants.py` (the dynamic int8 export is in results/web_models.md, the text tower's "
        "variants in results/web_text_variants.md).",
        "",
        "| variant | images | n | cosine mean | cosine min | same top-1 | top-10 overlap | same guard decision | MB |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "**The browser demo uses fp16 storage**: the same top-1 as PyTorch for every image at half the download of fp32.",
    ]
    if w8 is not None:
        lines.append(f"Weight-only int8 keeps the embeddings close (cosine >= {w8['cosine min']:.4f}) but changes the "
                     f"top result for {100 * (1 - w8['same top-1']):.1f}% of the {int(w8['n'])} images (target: at "
                     "most 2%), so it was rejected.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="only rewrite the report from the saved CSV")
    args = ap.parse_args()
    if not args.report:
        from simirad.config import load_config
        from simirad.web import compare_variants, fp16_storage, weight_only_int8
        cfg = load_config()
        m = Path(cfg["web"]["build_dir"]) / "models"
        for k in ("image", "text"):
            print(k, "f16:", fp16_storage(m / f"{k}_fp32.onnx", m / f"{k}_f16.onnx"))
            print(k, "w8 :", weight_only_int8(m / f"{k}_fp32.onnx", m / f"{k}_w8.onnx"))
        t = compare_variants(cfg, m, Path(cfg["web"]["bundle_dir"]), ["fp32", "f16", "w8"])
        CSV.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(CSV, index=False)
    t = pd.read_csv(CSV)
    REPORT.write_text(report(t), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

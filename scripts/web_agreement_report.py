"""results/web_agreement.md from the agreement runs (python -m simirad.webtest agreement, one per backend).

    python scripts/web_agreement_report.py D:/cache/tmp/agreement_wasm.csv D:/cache/tmp/agreement_webgpu.csv
"""

import sys
from pathlib import Path

import pandas as pd

from simirad.config import load_config
from simirad.evaluate import to_markdown

COLS = ["same decision", "same top-1", "same top-5 list", "top-5 overlap", "top-10 overlap"]


def summary(t: pd.DataFrame, backend: str) -> list[dict]:
    rows = []
    for src in [None, *sorted(t["source"].unique())]:
        m = t if src is None else t[t["source"] == src]
        ok = m.dropna(subset=["same top-1"])
        rows.append({"backend": backend, "queries": src or "ALL", "n": len(m),
                     "same accept/refuse": f"{int(m['same decision'].sum())}/{len(m)}",
                     "same top-1": f"{int(ok['same top-1'].sum())}/{len(ok)}",
                     "same top-5 list (order too)": f"{int(ok['same top-5 list'].sum())}/{len(ok)}",
                     "top-5 overlap": f"{ok['top-5 overlap'].mean():.3f}", "top-10 overlap": f"{ok['top-10 overlap'].mean():.3f}",
                     "mean abs score diff": f"{ok['mean |score diff|'].mean():.1e}",
                     "embedding cosine (mean / min)": f"{m['embedding cosine'].mean():.7f} / {m['embedding cosine'].min():.7f}"})
    return rows


def main(paths):
    cfg = load_config()
    rows = []
    for p in paths:
        backend = Path(p).stem.split("_")[-1]
        rows += summary(pd.read_csv(p), "WebGPU" if backend == "webgpu" else "WebAssembly")
    t = pd.DataFrame(rows)
    md = ("## Browser demo vs the Python app: 50 random held-out queries\n\n"
          "50 test queries drawn at random from the held-out query splits of the three public sources (original files, "
          "uploaded as a user would), searched in the real demo page in headless Chrome (local copy of the published "
          "assets) and in the Python app (`simirad-app` in hosted mode, same archive, its own PyTorch model and guard), "
          "both with their defaults: k = 5 (and k = 10 for the top-10 overlap), one result per patient, exams with a report "
          "first. Targets: embedding cosine >= 0.999 on average and the same top-1 for >= 98% of queries.\n\n"
          + to_markdown(t) + "\n")
    (cfg.path("results_dir") / "web_agreement.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main(sys.argv[1:])

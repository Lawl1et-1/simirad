from pathlib import Path
import pandas as pd
from simirad.config import load_config
from simirad.web import compare_variants, fp16_storage, weight_only_int8
cfg = load_config()
m = Path("D:/cache/simirad_web/models")
for k in ("image", "text"):
    print(k, "f16:", fp16_storage(m / f"{k}_fp32.onnx", m / f"{k}_f16.onnx"))
    print(k, "w8 :", weight_only_int8(m / f"{k}_fp32.onnx", m / f"{k}_w8.onnx"))
t = compare_variants(cfg, m, Path("D:/cache/simirad_bundle"), ["fp32", "f16", "w8"])
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
t.to_csv("D:/cache/tmp/variants.csv", index=False)
print(t.round(5).to_string(index=False))

"""SimiRad online demo (Hugging Face Space, free CPU).

Downloads the public archive bundle (index, guard, region features, display images, examples) from the dataset
repo, then serves the same Gradio app as `simirad-app`. Language: ?lang=en|fr; theme: ?__theme=dark|light.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("SIMIRAD_CONFIG", str(ROOT / "config.yaml"))
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download  # noqa: E402

from simirad.app import launch, make_hosted_demo  # noqa: E402
from simirad.config import load_config  # noqa: E402

cfg = load_config(ROOT / "config.yaml")
bundle = snapshot_download(cfg["deploy"]["dataset_repo"], repo_type="dataset")
demo = make_hosted_demo(cfg, bundle)
launch(demo, cfg)

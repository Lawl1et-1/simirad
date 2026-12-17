"""SimiRad: find similar past exams (content-based medical image retrieval research demo).

Research prototype. Not a medical device. It retrieves similar archived images to assist a
radiologist; it never produces a diagnosis.
"""

__version__ = "0.1.0"

# Route all downloads/caches/temp files to the locations in config.yaml (`cache:`) before any
# library (torch hub, huggingface_hub, gradio, matplotlib) decides where to write.
from .config import apply_cache_env as _apply_cache_env

_apply_cache_env()

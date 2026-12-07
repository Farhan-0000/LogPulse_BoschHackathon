"""Train TemporalFailureNet & export genuine FP32 + INT8 ONNX weights with SHA-256 checksums."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings
from src.core.onnx_builder import train_and_export_models, verify_model_checksums


def main() -> None:
    sizes = train_and_export_models(settings.models_dir)
    verified = verify_model_checksums(settings.models_dir)
    ratio = round(sizes["fp32_size_kb"] / max(0.1, sizes["int8_size_kb"]), 2)
    print(f"[LogPulse ONNX Export] FP32={sizes['fp32_size_kb']} KB | INT8={sizes['int8_size_kb']} KB ({ratio}x smaller)")
    print(f"[LogPulse Integrity] SHA-256 Verified: {verified} ({settings.models_dir / 'sha256sums.txt'})")


if __name__ == "__main__":
    main()

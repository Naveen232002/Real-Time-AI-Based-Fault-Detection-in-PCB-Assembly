"""Float-model accuracy for the small inputs an STM32N6 Nucleo could hold, whole image per inference.

"square" feeds the image resized to exactly N x N (what the camera pipeline does);
"padded" is the Ultralytics validator default, which adds a 16 px grey border around it.

Usage: python eval_small_inputs.py [sizes...]
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "hf_model" / "best_clean.pt"
DATA = ROOT / "dataset" / "solder_local.yaml"


def main():
    sizes = [int(argument) for argument in sys.argv[1:]] or [192, 160]
    for size in sizes:
        for label, options in (("square", {"rect": False}), ("padded", {})):
            model = YOLO(str(WEIGHTS))
            metrics = model.val(
                data=str(DATA), split="val", imgsz=size, batch=16, device=0, plots=False, verbose=False,
                project=str(ROOT / "eval_runs"), name="small_inputs", exist_ok=True, workers=0, **options,
            )
            print(f"RESULT {size}px {label}: mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":
    main()

"""Compare the two detection heads of the YOLO26 checkpoint (NMS-free one-to-one vs classic one-to-many + NMS).

Usage: python eval_heads.py <image size>
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "hf_model" / "best_clean.pt"
DATA = ROOT / "dataset" / "solder_local.yaml"


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    for label, options in (
        ("default head, rect batches", {}),
        ("end2end=True, square input", {"end2end": True, "rect": False}),
        ("end2end=False, square input", {"end2end": False, "rect": False}),
    ):
        model = YOLO(str(WEIGHTS))
        metrics = model.val(
            data=str(DATA), split="val", imgsz=size, batch=8, device=0, plots=False, verbose=False,
            project=str(ROOT / "eval_runs"), name="head_check", exist_ok=True, workers=0, **options,
        )
        head = model.model.model[-1]
        print(f"RESULT {label}: mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f} (head.end2end={getattr(head, 'end2end', None)})")


if __name__ == "__main__":
    main()

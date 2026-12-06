"""Validation accuracy of the original float model when the whole image is fed at different input sizes.

Shows how much of the published accuracy (measured at 800 px) survives at the small inputs an MCU can hold.
Usage: python eval_resolution.py [sizes...]
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "final_solder"
WEIGHTS = ROOT / "hf_model" / "best_clean.pt"


def main():
    sizes = [int(argument) for argument in sys.argv[1:]] or [800, 640, 512, 416, 320, 256, 224]
    data_yaml = ROOT / "dataset" / "solder_local.yaml"
    names = [
        "insufficient_solder", "excess_solder", "solder_bridge", "solder_void", "missing_component",
        "shifted_component", "burn", "physical_damage", "oxidation",
    ]
    lines = [f"path: {DATASET.as_posix()}", "train: images/val", "val: images/val", "test: images/test", "names:"]
    lines += [f"  {index}: {name}" for index, name in enumerate(names)]
    data_yaml.write_text("\n".join(lines) + "\n")

    rows = []
    for size in sizes:
        model = YOLO(str(WEIGHTS))
        metrics = model.val(
            data=str(data_yaml),
            split="val",
            imgsz=size,
            batch=8,
            device=0,
            end2end=False,
            plots=False,
            verbose=False,
            project=str(ROOT / "eval_runs"),
            name=f"full_image_{size}",
            exist_ok=True,
            workers=0,
        )
        per_class = {names[int(class_id)]: round(float(value), 3) for class_id, value in zip(metrics.box.ap_class_index, metrics.box.ap50)}
        rows.append((size, float(metrics.box.map50), float(metrics.box.map), per_class))
        print(f"RESULT imgsz={size}: mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
        print("   per-class AP50:", per_class)

    print("\nsummary (whole image, float model):")
    for size, map50, map5095, _per_class in rows:
        print(f"  {size:4d} px: mAP50 {map50:.3f}  mAP50-95 {map5095:.3f}")


if __name__ == "__main__":
    main()

"""Image and defect sizes in the validation split, expressed at the model's training scale (longest side 800 px)."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "final_solder"
TRAIN_SIZE = 800
NAMES = [
    "insufficient_solder", "excess_solder", "solder_bridge", "solder_void", "missing_component",
    "shifted_component", "burn", "physical_damage", "oxidation",
]


def main():
    image_paths = sorted((ROOT / "images" / "val").glob("*"))
    sizes = []
    box_sides = []
    box_classes = []
    boxes_per_image = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            width, height = image.size
        sizes.append((width, height))
        label_path = ROOT / "labels" / "val" / (image_path.stem + ".txt")
        rows = [line.split() for line in label_path.read_text().splitlines() if line.strip()] if label_path.exists() else []
        boxes_per_image.append(len(rows))
        scale = TRAIN_SIZE / max(width, height)
        for row in rows:
            class_id, _xc, _yc, box_w, box_h = int(row[0]), *map(float, row[1:5])
            box_sides.append((box_w * width * scale, box_h * height * scale))
            box_classes.append(class_id)

    sizes = np.array(sizes)
    box_sides = np.array(box_sides)
    box_classes = np.array(box_classes)
    longest = sizes.max(axis=1)
    print(f"images: {len(sizes)}")
    print("longest side px: min {:.0f}, median {:.0f}, mean {:.0f}, max {:.0f}".format(longest.min(), np.median(longest), longest.mean(), longest.max()))
    values, counts = np.unique(sizes, axis=0, return_counts=True)
    order = np.argsort(-counts)[:8]
    print("most common image sizes:", [(tuple(values[i]), int(counts[i])) for i in order])
    print(f"boxes: {len(box_sides)}, per image median {np.median(boxes_per_image):.0f}, max {max(boxes_per_image)}")

    larger = box_sides.max(axis=1)
    print("defect size at the 800 px training scale (longer box side, px):")
    for percentile in (5, 25, 50, 75, 90, 95, 99):
        print(f"  p{percentile}: {np.percentile(larger, percentile):.0f}")
    for threshold in (128, 192, 224, 256):
        print(f"  share of boxes with a side longer than {threshold} px: {100 * np.mean(larger > threshold):.1f} %")
    print("median longer side per class:")
    for class_id, name in enumerate(NAMES):
        selected = larger[box_classes == class_id]
        if len(selected):
            print(f"  {name:20s} n={len(selected):4d} median {np.median(selected):5.0f} px  p90 {np.percentile(selected, 90):5.0f} px")


if __name__ == "__main__":
    main()

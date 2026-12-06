"""Sizes and counts in the published component dataset, and a sheet of example tiles with their labels."""
import random

import numpy as np
from PIL import Image, ImageDraw

from common import CLASS_NAMES, RESULTS, SOURCE_DATASET, board_of, read_labels

COLOURS = [
    (255, 80, 80), (80, 160, 255), (255, 200, 0), (0, 220, 120), (200, 120, 255), (255, 140, 0), (255, 255, 255),
    (0, 220, 220), (255, 100, 200), (160, 255, 60), (255, 220, 160), (150, 150, 150), (90, 90, 255),
]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        image_paths = sorted((SOURCE_DATASET / "images" / split).glob("*.jpg"))
        boards = {board_of(path.name) for path in image_paths}
        sizes = {}
        long_sides = [[] for _ in CLASS_NAMES]
        short_sides = [[] for _ in CLASS_NAMES]
        per_tile = []
        for path in image_paths:
            with Image.open(path) as picture:
                width, height = picture.size
            sizes[(width, height)] = sizes.get((width, height), 0) + 1
            rows = read_labels(SOURCE_DATASET / "labels" / split / (path.stem + ".txt"))
            per_tile.append(len(rows))
            for class_id, _, _, box_width, box_height in rows:
                long_sides[class_id].append(max(box_width * width, box_height * height))
                short_sides[class_id].append(min(box_width * width, box_height * height))
        print(f"{split}: {len(image_paths)} tiles of {len(boards)} boards, tile sizes {sizes}")
        print(f"   boxes per tile: median {np.median(per_tile):.0f}, 90 % {np.percentile(per_tile, 90):.0f}, max {max(per_tile)}")
        all_long = np.concatenate([np.array(values) for values in long_sides if values])
        print(f"   all boxes: {len(all_long)}, long side px 10/50/90 %: {np.percentile(all_long, [10, 50, 90]).round(1)}")
        for class_id, name in enumerate(CLASS_NAMES):
            if long_sides[class_id]:
                long_px = np.percentile(long_sides[class_id], [10, 50, 90]).round(0)
                short_px = np.percentile(short_sides[class_id], [10, 50, 90]).round(0)
                print(f"   {name:24s} {len(long_sides[class_id]):6d}  long side {long_px}  short side {short_px}")

    random.seed(3)
    val_paths = sorted((SOURCE_DATASET / "images" / "val").glob("*.jpg"))
    chosen = random.sample(val_paths, 6)
    sheet = Image.new("RGB", (3 * 700, 2 * 700), "black")
    for index, path in enumerate(chosen):
        picture = Image.open(path).convert("RGB")
        width, height = picture.size
        draw = ImageDraw.Draw(picture)
        for class_id, x, y, box_width, box_height in read_labels(SOURCE_DATASET / "labels" / "val" / (path.stem + ".txt")):
            left, top = (x - box_width / 2) * width, (y - box_height / 2) * height
            right, bottom = (x + box_width / 2) * width, (y + box_height / 2) * height
            draw.rectangle([left, top, right, bottom], outline=COLOURS[class_id], width=2)
        sheet.paste(picture.resize((700, 700)), ((index % 3) * 700, (index // 3) * 700))
    sheet.save(RESULTS / "source_tiles_examples.jpg", quality=88)
    print("legend:", {name: COLOURS[index] for index, name in enumerate(CLASS_NAMES)})
    print("saved", RESULTS / "source_tiles_examples.jpg")


if __name__ == "__main__":
    main()

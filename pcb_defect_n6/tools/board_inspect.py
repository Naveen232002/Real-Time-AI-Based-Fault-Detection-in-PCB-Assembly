"""Inspect what lies under the camera with the detector that runs on the board, view by view.

For every view (typed as keys on the console: 0 = whole picture, 1..9 = section at 300 %, further
keys such as + or a to zoom and move) the debugger stops the application where a camera frame has
just been copied into the network input, reads that picture, lets the NPU compute it, reads the
tile map the NPU produced and lets the application go on. Picture and tile map therefore belong to
the same frame. The thresholds of the firmware are applied to the map here (one frame, without the
temporal filter of the firmware).

Written to bringup\\tilemap\\verify\\<label>: sheet.png with all views (flagged tiles tinted, groups
framed and named), the plain pictures, and results.json.

Usage: python board_inspect.py --label board_1 [--views 0 7 8 9 4 5 6 1 2 3] [--settle 2.0]
       python board_inspect.py --label board_2 --wait-for-change bringup\\tilemap\\verify\\board_1\\view_01.png
           waits until the whole picture differs from that reference and has come to rest, then inspects
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial
from scipy import ndimage

from board_gdb import run_commands

ROOT = Path(__file__).resolve().parents[1]
ELF = ROOT / "firmware" / "Application" / "NUCLEO-N657X0-Q-TileMap" / "build" / "app" / "obj" / "Project.elf"
THRESHOLDS = np.asarray(
    json.loads((ROOT / "tilemap" / "results" / "installed_thresholds.json").read_text())["thresholds"], dtype=np.float32
)
NAMES = ["insufficient", "excess", "bridge", "void", "missing", "shifted", "burn", "damage", "oxidation"]
# Same colours as the firmware (app_display.c), here as BGR
COLOURS = [
    (0, 255, 255), (0, 136, 255), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (255, 136, 68), (0, 68, 170), (255, 255, 255), (68, 255, 68),
]
SIZE, GRID, TILE = 384, 24, 16
LOGIT_STEP = 16.0 / 255.0
SCALE = 2
CAPTION = 58


def type_keys(keys, com):
    """Type view keys on the console; returns the last view the camera reported."""
    chunks = []
    with serial.Serial(com, 115200, timeout=0.2) as link:
        for key in keys:
            link.write(key.encode("ascii"))
            link.flush()
            deadline = time.time() + 0.35
            while time.time() < deadline:
                chunks.append(link.read(4096))
    views = re.findall(r"camera: view ([^\r\n]+)", b"".join(chunks).decode("utf-8", "replace"))
    return views[-1] if views else ""


def capture():
    """One frame as the network saw it (RGB, 384 x 384) and the tile map the NPU made of it (int8, 24 x 24 x 9)."""
    work = ELF.parent
    # The debugger connection now and then fails to come up: try again before giving up
    for attempt in range(3):
        for name in ("inspect_in.bin", "inspect_out.bin"):
            (work / name).unlink(missing_ok=True)
        log = run_commands(ELF, [
            "set $picture = (unsigned long) network_input",
            "set $map = (unsigned long) network_output",
            "tbreak stai_network_run",
            "continue",
            f"dump binary memory inspect_in.bin $picture $picture + {SIZE * SIZE * 3}",
            "finish",
            f"dump binary memory inspect_out.bin $map $map + {GRID * GRID * len(NAMES)}",
        ])
        if (work / "inspect_out.bin").exists():
            break
        time.sleep(2.0)
    else:
        print(log[-2000:])
        sys.exit("no picture: is the application running and the ST-LINK connected?")
    picture = np.frombuffer((work / "inspect_in.bin").read_bytes(), dtype=np.uint8).reshape(SIZE, SIZE, 3)
    tile_map = np.frombuffer((work / "inspect_out.bin").read_bytes(), dtype=np.int8).reshape(GRID, GRID, len(NAMES))
    for name in ("inspect_in.bin", "inspect_out.bin"):
        (work / name).unlink()
    return picture, tile_map


def find_groups(tile_map):
    """Groups of connected flagged tiles, class by class, as the firmware forms them."""
    logits = tile_map.astype(np.float32) * LOGIT_STEP
    groups = []
    for class_id, name in enumerate(NAMES):
        labels, count = ndimage.label(logits[:, :, class_id] >= THRESHOLDS[class_id], structure=np.ones((3, 3)))
        for group in range(1, count + 1):
            rows, columns = np.nonzero(labels == group)
            peak = float(logits[:, :, class_id][labels == group].max())
            groups.append({
                "class": name,
                "class_id": class_id,
                "score_percent": round(100.0 / (1.0 + np.exp(-peak)), 1),
                "tiles": int(len(rows)),
                "x_tiles": [int(columns.min()), int(columns.max())],
                "y_tiles": [int(rows.min()), int(rows.max())],
            })
    return groups


def annotate(picture, tile_map, groups):
    """The picture twice as large, flagged tiles tinted in the colour of their strongest class, groups framed."""
    canvas = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    logits = tile_map.astype(np.float32) * LOGIT_STEP
    margin = np.where(logits >= THRESHOLDS, logits - THRESHOLDS, -np.inf)
    step = TILE * SCALE
    tint = canvas.copy()
    for row, column in zip(*np.nonzero(np.isfinite(margin).any(axis=2))):
        colour = COLOURS[int(margin[row, column].argmax())]
        cv2.rectangle(tint, (column * step, row * step), ((column + 1) * step - 1, (row + 1) * step - 1), colour, -1)
    canvas = cv2.addWeighted(canvas, 0.67, tint, 0.33, 0.0)
    for group in groups:
        colour = COLOURS[group["class_id"]]
        x1, x2 = group["x_tiles"][0] * step, (group["x_tiles"][1] + 1) * step - 1
        y1, y2 = group["y_tiles"][0] * step, (group["y_tiles"][1] + 1) * step - 1
        label = f"{group['class']} {group['score_percent']:.0f}%"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_x = min(x1, canvas.shape[1] - width - 2)
        text_y = y1 - 4 if y1 >= height + 6 else min(y2 + height + 4, canvas.shape[0] - 3)
        cv2.rectangle(canvas, (text_x - 1, text_y - height - 2), (text_x + width + 1, text_y + 3), (0, 0, 0), -1)
        cv2.putText(canvas, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return canvas


def similarity(picture_a, picture_b):
    """How alike the layout of two pictures is: correlation of their heavily blurred 32 x 32 thumbnails.

    The same board gives more than 0.98, also after a nudge or a change of exposure; another board
    or an empty table gives far less.
    """
    layouts = [
        cv2.resize(cv2.GaussianBlur(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (0, 0), 10.0), (32, 32),
                   interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        for picture in (picture_a, picture_b)
    ]
    return float(np.corrcoef(layouts[0], layouts[1])[0, 1])


def detail(picture):
    """Amount of fine detail (variance of the Laplacian): large for a board in focus, small for a bare table."""
    return float(cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float64), cv2.CV_64F).var())


def wait_for_change(reference_path, com, timeout):
    """Wait until another board lies still under the camera.

    That is: the whole picture no longer resembles the reference, two pictures in a row agree, and
    the picture shows fine detail (a bare table while the boards are being swapped does not count).
    """
    reference = cv2.cvtColor(cv2.imread(str(reference_path)), cv2.COLOR_BGR2RGB)
    type_keys("0", com)
    started = time.time()
    previous = None
    while time.time() - started < timeout:
        picture, _ = capture()
        to_reference = similarity(picture, reference)
        to_previous = similarity(picture, previous) if previous is not None else 0.0
        print(f"  waiting: likeness to the last board {to_reference:.2f}, to the picture before {to_previous:.2f}, "
              f"detail {detail(picture):.0f}", flush=True)
        if to_reference < 0.8 and to_previous > 0.98 and detail(picture) > 0.3 * detail(reference):
            return True
        previous = picture
        time.sleep(1.0)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="name of the result folder, for example board_1")
    parser.add_argument("--views", nargs="+", default=["0", "7", "8", "9", "4", "5", "6", "1", "2", "3"])
    parser.add_argument("--settle", type=float, default=2.0, help="seconds between the keys and the picture")
    parser.add_argument("--wait-for-change", default=None, help="picture of the previous scene (whole view)")
    parser.add_argument("--timeout", type=float, default=300.0, help="longest wait for a new scene, seconds")
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--com", default="COM11")
    arguments = parser.parse_args()

    if arguments.wait_for_change and not wait_for_change(arguments.wait_for_change, arguments.com, arguments.timeout):
        sys.exit("the scene did not change within the time limit")

    folder = ROOT / "bringup" / "tilemap" / "verify" / arguments.label
    folder.mkdir(parents=True, exist_ok=True)
    results, tiles = [], []
    for number, keys in enumerate(arguments.views, start=1):
        view = type_keys(keys, arguments.com)
        time.sleep(arguments.settle)
        picture, tile_map = capture()
        groups = find_groups(tile_map)
        cv2.imwrite(str(folder / f"view_{number:02d}.png"), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
        np.save(folder / f"map_{number:02d}.npy", tile_map)
        listed = "; ".join(f"{group['class']} {group['score_percent']:.0f}% ({group['tiles']} tiles)" for group in groups)
        print(f"keys {keys:6s} {view.split(', zoom')[0]:44s} -> {listed or 'no defect'}", flush=True)
        results.append({"keys": keys, "view": view, "groups": groups, "brightness": float(picture.mean())})

        side = SIZE * SCALE
        tile = np.full((side + CAPTION, side, 3), 255, dtype=np.uint8)
        tile[:side] = annotate(picture, tile_map, groups)
        for row, line in enumerate((f"keys {keys}: {view.split(', zoom')[0]}", listed or "no defect")):
            cv2.putText(tile, line[:96], (4, side + 20 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    type_keys("0", arguments.com)

    columns = min(arguments.columns, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    height, width = tiles[0].shape[:2]
    sheet = np.full((rows * height + (rows - 1) * 8, columns * width + (columns - 1) * 8, 3), 255, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        top, left = (index // columns) * (height + 8), (index % columns) * (width + 8)
        sheet[top:top + height, left:left + width] = tile
    cv2.imwrite(str(folder / "sheet.png"), sheet)
    (folder / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    total = sum(len(entry["groups"]) for entry in results)
    print(f"{len(results)} views, {total} defect group(s) | WROTE {folder / 'sheet.png'}")


if __name__ == "__main__":
    main()

"""Record what the tile-map + component application sees and finds through the camera.

For every view (keys typed on the console, as in the terminal) the picture the networks are looking at is
taken out of the running application through the debugger, the board is asked for its list of components
(key l), and the boxes of the board are drawn on that picture. All views go into one sheet.

    python parts_live.py 0 5 1 2 3 --output ..\\bringup\\components\\live\\tour [--keys-first ..]

  0, 5, 55++ ...   one argument per view: the keys that select it (0 whole picture, 1..9 sections, + - w a s d)
  --keys-first     keys typed once before the first view, for example .. for more sensitivity

A sharpness figure (variance of the Laplacian) is printed for every view; it is comparable between pictures
of the same scene and view only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

from board_gdb import run_commands
from parts_inject import ask_for_list, parse_parts

ROOT = Path(__file__).resolve().parents[1]
ELF = ROOT / "firmware" / "Application" / "NUCLEO-N657X0-Q-Parts" / "build" / "app" / "obj" / "Project.elf"
SIZE = 384
DUMP = "live_dump.bin"  # written by gdb next to the ELF: no spaces in the name
COLOURS = {
    "Resistor": (255, 200, 100), "Capacitor": (100, 200, 255), "Electrolytic Capacitor": (0, 230, 255), "IC": (100, 255, 100),
    "Inductor": (255, 140, 200), "Diode": (70, 140, 255), "LED": (255, 255, 255), "Transistor": (220, 220, 0),
    "Oscillator": (200, 120, 255), "Connector": (70, 255, 170), "Switch/Button": (170, 220, 255), "Other": (170, 170, 170),
}  # BGR
SHORT = {
    "Resistor": "R", "Capacitor": "C", "Electrolytic Capacitor": "EC", "IC": "IC", "Inductor": "L", "Diode": "D", "LED": "LED",
    "Transistor": "Q", "Oscillator": "X", "Connector": "J", "Switch/Button": "SW", "Other": "?",
}


def type_keys(keys, com):
    if not keys:
        return
    with serial.Serial(com, 115200, timeout=0.2) as link:
        for key in keys:
            link.write(key.encode("ascii"))
            link.flush()
            time.sleep(0.3)


def take_picture():
    """The input of the tile-map network right after a camera frame was copied into it, BGR [384, 384, 3]."""
    dump = ELF.parent / DUMP
    dump.unlink(missing_ok=True)
    log = run_commands(ELF, [
        "set $picture = (unsigned long) network_input",
        "tbreak stai_network_run",
        "continue",
        f"dump binary memory {DUMP} $picture $picture + {SIZE * SIZE * 3}",
    ])
    if not dump.exists():
        print(log[-1500:])
        sys.exit("no picture: is the application running and the ST-LINK connected?")
    picture = np.frombuffer(dump.read_bytes(), dtype=np.uint8).reshape(SIZE, SIZE, 3)
    dump.unlink()
    return cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)


def draw(picture, parts, title, enlarge=2):
    canvas = cv2.resize(picture, None, fx=enlarge, fy=enlarge, interpolation=cv2.INTER_CUBIC)
    for part in parts:
        left, top, right, bottom = (value * enlarge for value in part["box"])
        colour = COLOURS.get(part["name"], (255, 255, 255))
        cv2.rectangle(canvas, (left, top), (right, bottom), colour, 1)
        text = SHORT.get(part["name"], part["name"])
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        y = top - 3 if top - height - 4 >= 0 else bottom + height + 3
        cv2.rectangle(canvas, (left, y - height - 2), (left + width + 2, y + 2), (0, 0, 0), -1)
        cv2.putText(canvas, text, (left + 1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(canvas, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views", nargs="+")
    parser.add_argument("--keys-first", default="")
    parser.add_argument("--settle", type=float, default=1.5, help="seconds between the keys of a view and its picture")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--output", required=True, help="base name: <output>.jpg, <output>.json and the single pictures")
    parser.add_argument("--columns", type=int, default=5)
    arguments = parser.parse_args()

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    type_keys(arguments.keys_first, arguments.com)
    drawn = []
    records = []
    for number, keys in enumerate(arguments.views, start=1):
        type_keys(keys, arguments.com)
        time.sleep(arguments.settle)
        picture = take_picture()
        time.sleep(0.4)
        parts = parse_parts(ask_for_list(arguments.com, 1.6))
        grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float64)
        sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        counts = {}
        for part in parts:
            counts[SHORT.get(part["name"], part["name"])] = counts.get(SHORT.get(part["name"], part["name"]), 0) + 1
        summary = ", ".join(f"{count} {name}" for name, count in counts.items())
        print(f"view {number} (keys {keys}): {len(parts)} parts ({summary}); brightness {grey.mean():.0f}, sharpness {sharp:.0f}", flush=True)
        cv2.imwrite(str(output.parent / f"{output.name}_view_{number:02d}.png"), picture)
        drawn.append(draw(picture, parts, f"keys {keys}: {len(parts)} parts"))
        records.append({"keys": keys, "parts": parts, "sharpness": sharp, "brightness": float(grey.mean())})

    columns = min(arguments.columns, len(drawn))
    rows = (len(drawn) + columns - 1) // columns
    side = drawn[0].shape[0]
    sheet = np.zeros((rows * side, columns * side, 3), np.uint8)
    for index, canvas in enumerate(drawn):
        sheet[(index // columns) * side:(index // columns + 1) * side, (index % columns) * side:(index % columns + 1) * side] = canvas
    cv2.imwrite(str(output.with_suffix(".jpg")), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    output.with_suffix(".json").write_text(json.dumps(records, indent=1))
    print("saved", output.with_suffix(".jpg"))


if __name__ == "__main__":
    main()

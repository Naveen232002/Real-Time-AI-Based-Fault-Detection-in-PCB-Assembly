"""Show pictures to the tile-map + component application on the board and collect what it finds.

The application must be running in its test picture mode (it enters it by itself when the camera does not
answer at start-up; see app_camera.c). Each picture is scaled to 384 x 384, written into the camera buffer
through the debugger, and after a short wait the board is asked for its list of components (key l) and,
if wanted, the USB preview with the boxes the board drew is saved.

    python parts_inject.py picture.jpg [more pictures] [--previews folder] [--compare] [--sheet sheet.jpg]

--compare   run the same picture through the quantised network and the reference post-processing on the PC
            (components\\postprocess.py) and count how many boxes of the board have a twin there
--sheet     one picture of all previews side by side
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

from board_gdb import run_commands
from board_run import GCC_BIN

ROOT = Path(__file__).resolve().parent.parent
ELF = ROOT / "firmware" / "Application" / "NUCLEO-N657X0-Q-Parts" / "build" / "app" / "obj" / "Project.elf"
COMPONENTS = ROOT / "components"
PICTURE_FILE = "parts_picture.bin"  # written next to the ELF: no spaces in the name for gdb
SIZE = 384
PART_LINE = re.compile(r"part\s+(\d+)\s+(.+?)\s+(\d+) %\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")


def buffer_address():
    """Address of the camera buffer the test picture source shows."""
    listing = subprocess.run([str(GCC_BIN / "arm-none-eabi-nm.exe"), str(ELF)], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if line.endswith(" capture_buffer_a"):
            return int(line.split()[0], 16)
    raise SystemExit("capture_buffer_a not found in the ELF")


def write_picture(picture_bgr, address):
    rgb = cv2.cvtColor(picture_bgr, cv2.COLOR_BGR2RGB)
    (ELF.parent / PICTURE_FILE).write_bytes(rgb.tobytes())
    log = run_commands(ELF, [f"restore {PICTURE_FILE} binary {address:#x}"])
    if "Restoring binary file" not in log:
        raise SystemExit("the picture could not be written:\n" + log[-800:])


def ask_for_list(com, wait):
    """Type l and return the lines the board answers with."""
    with serial.Serial(com, 115200, timeout=0.2) as link:
        link.reset_input_buffer()
        link.write(b"l")
        link.flush()
        chunks = []
        deadline = time.time() + wait
        while time.time() < deadline:
            data = link.read(8192)
            if data:
                chunks.append(data)
    return b"".join(chunks).decode("utf-8", "replace")


def parse_parts(text):
    parts = []
    for match in PART_LINE.finditer(text):
        parts.append({
            "name": match.group(2).strip(),
            "score": int(match.group(3)),
            "box": [int(match.group(index)) for index in range(4, 8)],
        })
    return parts


def grab_preview(path):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "dshow", "-video_size", "288x288",
        "-i", "video=STM32 uvc", "-frames:v", "12", "-update", "1", str(path),
    ]
    try:
        subprocess.run(command, capture_output=True, timeout=25)
    except subprocess.TimeoutExpired:
        return False
    return path.exists()


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(right - left, 0) * max(bottom - top, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


class Reference:
    """The quantised network and the reference post-processing on the PC."""

    def __init__(self):
        sys.path.insert(0, str(COMPONENTS))
        from common import CLASS_NAMES
        from evaluate import Network
        from postprocess import detections

        thresholds = json.loads((COMPONENTS / "results" / "thresholds.json").read_text())
        self.network = Network(COMPONENTS / "onnx" / thresholds["model"])
        self.thresholds = self.network.thresholds_int8(thresholds["logits"])
        self.names = CLASS_NAMES
        self.detections = detections

    def parts(self, picture_bgr):
        boxes, classes, _ = self.detections(self.network.cells(picture_bgr), self.network.quantisation, self.thresholds, SIZE)
        return [{"name": self.names[class_index], "box": [float(value) for value in box]} for box, class_index in zip(boxes, classes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pictures", nargs="+")
    parser.add_argument("--settle", type=float, default=0.8, help="seconds between the picture and the list")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--previews", help="folder for the USB previews of the board")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--sheet", help="all previews in one picture")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--output", help="JSON file for the lists")
    arguments = parser.parse_args()

    address = buffer_address()
    reference = Reference() if arguments.compare else None
    previews = Path(arguments.previews) if arguments.previews else None
    if previews:
        previews.mkdir(parents=True, exist_ok=True)
    records = []
    shown = []
    totals = {"board": 0, "pc": 0, "twins": 0, "same_name": 0}
    for name in arguments.pictures:
        picture = cv2.imread(name, cv2.IMREAD_COLOR)
        if picture is None:
            raise SystemExit(f"cannot read {name}")
        if picture.shape[:2] != (SIZE, SIZE):
            picture = cv2.resize(picture, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        write_picture(picture, address)
        time.sleep(arguments.settle)
        answer = ask_for_list(arguments.com, 1.6)
        parts = parse_parts(answer)
        record = {"picture": name, "parts": parts}
        line = f"{Path(name).name}: board {len(parts)} parts"
        if reference:
            expected = reference.parts(picture)
            twins = same = 0
            for part in parts:
                best = max(expected, key=lambda other: overlap(part["box"], other["box"]), default=None)
                if best is not None and overlap(part["box"], best["box"]) >= 0.7:
                    twins += 1
                    same += part["name"] == best["name"]
            totals["board"] += len(parts)
            totals["pc"] += len(expected)
            totals["twins"] += twins
            totals["same_name"] += same
            record["pc_parts"] = expected
            line += f", PC {len(expected)}; {twins} of the board's boxes have a twin on the PC, {same} with the same name"
        print(line, flush=True)
        if previews:
            target = previews / (Path(name).stem + "_preview.png")
            if grab_preview(target):
                shown.append(cv2.imread(str(target), cv2.IMREAD_COLOR))
            else:
                print("    no preview: is another program using the camera 'STM32 uvc'?")
        records.append(record)

    if reference and totals["board"]:
        print(f"all pictures: board {totals['board']} boxes, PC {totals['pc']}; {100 * totals['twins'] / totals['board']:.1f} % of the "
              f"board's boxes have a twin on the PC (overlap 0.7 or more), {100 * totals['same_name'] / max(totals['twins'], 1):.1f} % of "
              "those carry the same name")
    if arguments.output:
        Path(arguments.output).write_text(json.dumps(records, indent=1))
    if arguments.sheet and shown:
        columns = min(arguments.columns, len(shown))
        rows = (len(shown) + columns - 1) // columns
        sheet = np.zeros((rows * 288, columns * 288, 3), np.uint8)
        for index, preview in enumerate(shown):
            sheet[(index // columns) * 288:(index // columns + 1) * 288, (index % columns) * 288:(index % columns + 1) * 288] = preview
        sheet = cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(arguments.sheet, sheet)
        print("saved", arguments.sheet)


if __name__ == "__main__":
    main()

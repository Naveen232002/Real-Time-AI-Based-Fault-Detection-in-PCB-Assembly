"""Walk the running tile-map application through a list of views and keep what it shows and says.

For every view: the keys are typed on the console (ST-LINK virtual COM port), the application gets
a moment to settle (exposure, temporal filter), one picture is taken from its USB preview
("STM32 uvc", needs ffmpeg on the PATH) and the console report of that moment is read. All pictures
go into one sheet with the view and the reported defect groups written under each of them.

Usage: python board_tour.py 0 4 5 6 [--output ..\\bringup\\tilemap\\tour] [--settle 2.0] [--com COM11]
       each argument is one view, written as the keys that lead to it: 0 = whole picture,
       1..9 = section, "0+++a" = whole picture, three zoom steps, one step to the left
       --wait-for-change picture.png  first wait until the whole picture no longer resembles that
                                      preview picture and has come to rest (another board was placed)
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

CAMERA_NAME = "STM32 uvc"
PREVIEW_SIZE = 288
SCALE = 2
CAPTION_HEIGHT = 64


def read_for(link, seconds):
    chunks = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        data = link.read(4096)
        if data:
            chunks.append(data)
    return b"".join(chunks).decode("utf-8", "replace")


def grab_preview(path):
    """One picture of the USB preview: the last of ten frames, so that the stream has started properly."""
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "dshow",
        "-video_size", f"{PREVIEW_SIZE}x{PREVIEW_SIZE}", "-i", f"video={CAMERA_NAME}",
        "-frames:v", "10", "-update", "1", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not path.exists():
        sys.exit(f"ffmpeg could not read the camera \"{CAMERA_NAME}\": {result.stderr.strip()[-400:]}")
    return cv2.imread(str(path))


def describe(console):
    """(view line, report line, group lines) of the newest report in a piece of console text."""
    lines = [line.strip("\r") for line in console.splitlines() if line.strip()]
    views = [line for line in lines if line.startswith("camera: view")]
    reports = [index for index, line in enumerate(lines) if re.match(r"\[\s*\d+ s\]", line)]
    if not reports:
        return (views[-1] if views else ""), "", []
    last = reports[-1]
    groups = []
    for line in lines[last + 1:]:
        if not re.match(r"\s{6,}\S+\s+\d+ %", line):
            break
        groups.append(" ".join(line.split()))
    return (views[-1] if views else ""), lines[last], groups


def caption_tile(picture, texts):
    side = PREVIEW_SIZE * SCALE
    tile = np.full((side + CAPTION_HEIGHT, side, 3), 255, dtype=np.uint8)
    tile[:side] = cv2.resize(picture, (side, side), interpolation=cv2.INTER_NEAREST)
    for row, line in enumerate(texts):
        cv2.putText(tile, line[:78], (4, side + 18 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def layout(picture):
    """Heavily blurred 32 x 32 thumbnail of a preview picture, without its status line."""
    grey = cv2.cvtColor(picture[:PREVIEW_SIZE - 20], cv2.COLOR_BGR2GRAY)
    return cv2.resize(cv2.GaussianBlur(grey, (0, 0), 8.0), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def detail(picture):
    """Amount of fine detail: large for a board in focus, small for a bare table."""
    grey = cv2.cvtColor(picture[:PREVIEW_SIZE - 20], cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def wait_for_change(reference_path, scratch_path, com, timeout):
    """Wait until another board lies still under the camera.

    That is: the whole picture no longer resembles the reference, three pictures in a row agree,
    and the picture shows more fine detail than a bare table (a dark or slightly blurred board
    still shows several times more).
    """
    reference = cv2.imread(str(reference_path))
    with serial.Serial(com, 115200, timeout=0.2) as link:
        link.write(b"0")
        read_for(link, 1.0)
    started = time.time()
    previous = None
    resting = 0
    while time.time() - started < timeout:
        picture = grab_preview(scratch_path)
        to_reference = float(np.corrcoef(layout(picture), layout(reference))[0, 1])
        to_previous = float(np.corrcoef(layout(picture), layout(previous))[0, 1]) if previous is not None else 0.0
        print(f"  waiting: likeness to the last board {to_reference:.2f}, to the picture before {to_previous:.2f}, "
              f"detail {detail(picture):.0f}", flush=True)
        resting = resting + 1 if to_previous > 0.98 else 0
        if to_reference < 0.8 and resting >= 2 and detail(picture) > 300.0:
            return True
        previous = picture
        time.sleep(1.5)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views", nargs="+", help="keys of each view, for example 0 4 5 6")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "bringup" / "tilemap" / "tour"))
    parser.add_argument("--settle", type=float, default=2.0, help="seconds between the keys and the picture")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--wait-for-change", default=None, help="preview picture of the previous scene (whole view)")
    parser.add_argument("--timeout", type=float, default=300.0, help="longest wait for a new scene, seconds")
    arguments = parser.parse_args()

    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    if arguments.wait_for_change and not wait_for_change(arguments.wait_for_change, output / "waiting.png",
                                                         arguments.com, arguments.timeout):
        sys.exit("the scene did not change within the time limit")
    (output / "waiting.png").unlink(missing_ok=True)
    tiles = []
    report_lines = []
    with serial.Serial(arguments.com, 115200, timeout=0.2) as link:
        for number, keys in enumerate(arguments.views, start=1):
            console = ""
            for key in keys:
                link.write(key.encode("ascii"))
                link.flush()
                console += read_for(link, 0.3)
            console += read_for(link, arguments.settle)
            picture = grab_preview(output / f"view_{number:02d}.png")
            console += read_for(link, 1.3)
            view, report, groups = describe(console)
            view_text = view.replace("camera: view ", "").split(", ")
            found = re.search(r"(\d+) defect group\(s\), (\d+) tile\(s\)", report)
            summary = f"{found.group(1)} group(s), {found.group(2)} tile(s)" if found else "no report read"
            texts = [f"keys {keys}: {', '.join(view_text[:2])}", summary + (": " + "; ".join(groups) if groups else "")]
            if len(texts[1]) > 78:
                texts = [texts[0], texts[1][:78], texts[1][78:156]]
            tiles.append(caption_tile(picture, texts))
            report_lines += [f"--- keys {keys}", view, report, *groups]
            print("\n".join(report_lines[-(3 + len(groups)):]), flush=True)

    columns = min(arguments.columns, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    height, width = tiles[0].shape[:2]
    sheet = np.full((rows * height + (rows - 1) * 8, columns * width + (columns - 1) * 8, 3), 255, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        top = (index // columns) * (height + 8)
        left = (index % columns) * (width + 8)
        sheet[top:top + height, left:left + width] = tile
    cv2.imwrite(str(output / "tour.png"), sheet)
    (output / "tour.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("WROTE", output / "tour.png")


if __name__ == "__main__":
    main()

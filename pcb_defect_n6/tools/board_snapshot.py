"""Take the picture the network is looking at straight out of the running tile-map application.

The USB preview can only be opened by one program at a time. This goes through the debugger
instead: the processor is stopped for a moment where a complete camera frame has just been copied
into the network input, the 384 x 384 RGB picture is read from memory, and the application
continues. View keys can be typed first (and others afterwards) on the console.

A sharpness figure is printed with the picture: the variance of its Laplacian. It is only
comparable between pictures of the same scene and view; turn the lens for the largest value.

Usage: python board_snapshot.py [--keys 5++] [--after 0] [--settle 2.0] [--output picture.png]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

from board_gdb import run_commands

ROOT = Path(__file__).resolve().parents[1]
ELF = ROOT / "firmware" / "Application" / "NUCLEO-N657X0-Q-TileMap" / "build" / "app" / "obj" / "Project.elf"
SIZE = 384
DUMP = "snapshot_dump.bin"  # written by gdb next to the ELF: no spaces in the name


def type_keys(keys, com):
    if not keys:
        return
    with serial.Serial(com, 115200, timeout=0.2) as link:
        for key in keys:
            link.write(key.encode("ascii"))
            link.flush()
            time.sleep(0.3)


def take_picture():
    """The network input as an RGB array [384, 384, 3]."""
    dump = ELF.parent / DUMP
    dump.unlink(missing_ok=True)
    log = run_commands(ELF, [
        "set $picture = (unsigned long) network_input",
        "tbreak stai_network_run",
        "continue",
        f"dump binary memory {DUMP} $picture $picture + {SIZE * SIZE * 3}",
    ])
    if not dump.exists():
        print(log[-2000:])
        sys.exit("no picture: is the application running and the ST-LINK connected?")
    picture = np.frombuffer(dump.read_bytes(), dtype=np.uint8).reshape(SIZE, SIZE, 3)
    dump.unlink()
    return picture


def sharpness(picture):
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", default="", help="view keys to type before the picture, for example 5++")
    parser.add_argument("--after", default="", help="view keys to type after the picture, for example 0")
    parser.add_argument("--settle", type=float, default=2.0, help="seconds between the keys and the picture")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--output", default=str(ROOT / "bringup" / "tilemap" / "snapshot.png"))
    arguments = parser.parse_args()

    type_keys(arguments.keys, arguments.com)
    if arguments.keys:
        time.sleep(arguments.settle)
    picture = take_picture()
    type_keys(arguments.after, arguments.com)

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    print(f"sharpness {sharpness(picture):.1f} | brightness {picture.mean():.0f} | WROTE {output}")


if __name__ == "__main__":
    main()

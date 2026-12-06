"""Print what the board writes on the ST-LINK virtual COM port for a few seconds, optionally after
sending it some keys (the tile-map application takes view commands: + - w a s d 1..9 0 ?).

Usage: python board_console.py [--seconds 5] [--send "3"] [--com COM11] [--log file] [--wait 300]
       --wait 300   first wait up to 300 s until the port exists and the board writes something
                    (after plugging the board in), then print the next --seconds of its output
"""
import argparse
import time
from pathlib import Path

import serial


def wait_for_output(com, timeout):
    """Open the port as soon as it exists and return it with the first bytes the board writes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            link = serial.Serial(com, 115200, timeout=0.2)
        except serial.SerialException:
            time.sleep(0.5)
            continue
        try:
            while time.time() < deadline:
                data = link.read(4096)
                if data:
                    return link, data
        except serial.SerialException:
            pass  # the board was unplugged while the port was open: wait for it to come back
        link.close()
        time.sleep(0.5)
    return None, b""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--send", default="", help="characters to send first, one every 0.3 s")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--log", default=None)
    parser.add_argument("--wait", type=float, default=0.0, help="seconds to wait for the board to start writing")
    arguments = parser.parse_args()

    chunks = []
    if arguments.wait > 0.0:
        link, first = wait_for_output(arguments.com, arguments.wait)
        if link is None:
            raise SystemExit(f"nothing received on {arguments.com} within {arguments.wait:.0f} s")
        chunks.append(first)
    else:
        link = serial.Serial(arguments.com, 115200, timeout=0.2)
    with link:
        for character in arguments.send:
            link.write(character.encode("ascii"))
            link.flush()
            deadline = time.time() + 0.3
            while time.time() < deadline:
                data = link.read(4096)
                if data:
                    chunks.append(data)
        deadline = time.time() + arguments.seconds
        while time.time() < deadline:
            data = link.read(4096)
            if data:
                chunks.append(data)
    text = b"".join(chunks).decode("utf-8", "replace")
    print(text if text.strip() else "(nothing received)")
    if arguments.log:
        Path(arguments.log).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

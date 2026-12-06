"""Run dataset pictures through the network ON THE BOARD and measure the result.

The tile-map application must be running (tools\\tilemap_build_run.ps1 -Run). For each picture the
debugger

  1. stops the inference task at the entry of stai_network_run(), that is after the camera frame
     was copied into the network input,
  2. overwrites the network input with the test picture (384 x 384 RGB bytes),
  3. lets the NPU run that one inference and stops when stai_network_run() returns,
  4. reads the int8 tile map from the network output, and lets the application continue.

The same pictures go through the graph that ST Edge AI compiled (st_ai_output_tilemap\\*_OE_*.onnx)
with onnxruntime on the PC. Reported: how closely the two int8 maps agree, and the detection
figures (defects found, false alarms) computed from the board's maps and from the PC's maps with
the thresholds installed in the firmware (tilemap\\results\\installed_thresholds.json).

Usage: python board_inject.py [--split val] [--zoom 2] [--count 60] [--tag name]
       --count 0 takes every view of the split (about 1.2 s per view)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tilemap"))

from board_gdb import run_commands  # noqa: E402
from common import CLASS_NAMES  # noqa: E402
from dataset import EvaluationViews  # noqa: E402
from metrics import DefectIndex, format_summary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ELF = ROOT / "firmware" / "Application" / "NUCLEO-N657X0-Q-TileMap" / "build" / "app" / "obj" / "Project.elf"
COMPILED_DIR = ROOT / "firmware" / "Model" / "st_ai_output_tilemap"
RESULTS_DIR = ROOT / "tilemap" / "results"
WORK_DIR = ELF.parent / "inject"  # next to the ELF: gdb runs there and the file names must not contain spaces
LOGIT_STEP = 16.0 / 255.0
CHUNK = 100  # views per debugger session


def simulate(pictures):
    """int8 tile maps [pictures, grid, grid, classes] of the compiled graph, computed on the PC."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(next(COMPILED_DIR.glob("*_OE_*.onnx"))), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: picture[np.newaxis]})[0] for picture in pictures])


def run_on_board(pictures, grid, input_address, output_address):
    """int8 tile maps of the same pictures, computed by the NPU."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    commands = []
    for index, picture in enumerate(pictures):
        (WORK_DIR / f"in_{index:03d}.bin").write_bytes(picture.tobytes())
        (WORK_DIR / f"out_{index:03d}.bin").unlink(missing_ok=True)
        commands += [
            "tbreak stai_network_run",
            "continue",
            f"restore inject/in_{index:03d}.bin binary {input_address:#x}",
            "finish",
            f"dump binary memory inject/out_{index:03d}.bin {output_address:#x} {output_address + grid * grid * 9:#x}",
        ]
    log = run_commands(ELF, commands, timeout=120 + 5 * len(pictures))
    maps = []
    for index in range(len(pictures)):
        output = WORK_DIR / f"out_{index:03d}.bin"
        if not output.exists():
            print(log[-3000:])
            sys.exit(f"no output for picture {index}: the debugger sequence failed")
        maps.append(np.frombuffer(output.read_bytes(), dtype=np.int8).reshape(grid, grid, 9))
        output.unlink()
        (WORK_DIR / f"in_{index:03d}.bin").unlink()
    return np.stack(maps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--zoom", type=int, default=2)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--tag", default=None, help="name of the result file (default: board_<split>_zoom<zoom>)")
    arguments = parser.parse_args()

    views = EvaluationViews(arguments.split, zoom=arguments.zoom)
    count = len(views) if arguments.count == 0 else min(arguments.count, len(views))
    chosen = [int(position) for position in np.linspace(0, len(views) - 1, count).round()]
    grid = views.size // 16
    thresholds = np.asarray(json.loads((RESULTS_DIR / "installed_thresholds.json").read_text())["thresholds"], dtype=np.float32)

    # Addresses of the network input and output, read from the running application
    answer = run_commands(ELF, ["print/x (unsigned long) network_input", "print/x (unsigned long) network_output"])
    addresses = [int(value, 16) for value in re.findall(r"\$\d+ = (0x[0-9a-f]+)", answer)]
    if len(addresses) != 2:
        print(answer[-2000:])
        sys.exit("could not read the network buffer addresses: is the application running?")
    print(f"{count} views of the {arguments.split} split at zoom {arguments.zoom}; network input at {addresses[0]:#x}, "
          f"output at {addresses[1]:#x}", flush=True)

    board_maps, pc_maps, boxes = [], [], []
    started = time.time()
    for start in range(0, count, CHUNK):
        items = chosen[start:start + CHUNK]
        # RGB, height x width x channel: the layout the camera pipe writes into the network input
        pictures = [np.ascontiguousarray(views.picture(item)[:, :, ::-1]) for item in items]
        board_maps.append(run_on_board(pictures, grid, *addresses))
        pc_maps.append(simulate(pictures))
        boxes += [views.view_boxes(item) for item in items]
        print(f"  {min(start + CHUNK, count)}/{count} views, {time.time() - started:.0f} s", flush=True)
    board_maps = np.concatenate(board_maps)
    pc_maps = np.concatenate(pc_maps)

    difference = board_maps.astype(np.int32) - pc_maps.astype(np.int32)
    agreement = {
        "identical": float(np.mean(difference == 0)),
        "within_1_step": float(np.mean(np.abs(difference) <= 1)),
        "within_4_steps": float(np.mean(np.abs(difference) <= 4)),
        "largest_difference_steps": int(np.abs(difference).max()),
        "mean_difference_logit": float(np.mean(difference) * LOGIT_STEP),
    }
    print(
        f"int8 logits, board against PC: {agreement['identical'] * 100:.1f} % identical, "
        f"{agreement['within_1_step'] * 100:.1f} % within 1 step, {agreement['within_4_steps'] * 100:.1f} % within 4 steps, "
        f"largest difference {agreement['largest_difference_steps']} steps (1 step = 1/16 logit)"
    )

    index = DefectIndex(boxes, views.size)
    results = {"split": arguments.split, "zoom": arguments.zoom, "views": count, "agreement": agreement,
               "thresholds": thresholds.tolist()}
    for name, maps in (("board", board_maps), ("pc", pc_maps)):
        logits = maps.astype(np.float32).transpose(0, 3, 1, 2) * LOGIT_STEP
        summary = index.summary(logits, thresholds)
        results[name] = summary
        print(f"\n{'ON THE BOARD (NPU)' if name == 'board' else 'ON THE PC (compiled graph, onnxruntime)'}")
        print(format_summary(summary, CLASS_NAMES))

    tag = arguments.tag or f"board_{arguments.split}_zoom{arguments.zoom}"
    output = RESULTS_DIR / f"{tag}.json"
    output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / f"{tag}_maps.npz", board=board_maps, pc=pc_maps, items=np.asarray(chosen))
    print("\nWROTE", output)


if __name__ == "__main__":
    main()

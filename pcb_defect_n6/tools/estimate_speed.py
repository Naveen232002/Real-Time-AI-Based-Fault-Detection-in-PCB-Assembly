"""Rough NPU inference time of compiled candidate networks, before anything runs on the board.

ST Edge AI writes an estimated cycle count per epoch block into network.c. The counts are not times,
but they can be scaled with networks that ST has measured on the STM32N6 (stm32ai-modelzoo, YOLOv8n
on the STM32N6570-DK with STEdgeAI Core 4.0.0). Software epochs (attention, softmax, reshuffling)
are counted as zero by the compiler, so networks with more of them are under-estimated: the number
of software blocks is printed next to the estimate. Only a measurement on the board is final.

Usage: python estimate_speed.py [prefix of the trial folders, default spd_]
       (folders are firmware/Model/trials/<prefix><model>_<size>, written by compile_trial.ps1)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "firmware" / "Model" / "trials"
ST_MEASURED_MS = {("yolov8n", 320): 29.93, ("yolov8n", 416): 54.67}


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "spd_"
    rows = []
    for folder in sorted(TRIALS.glob(prefix + "*")):
        name, size = folder.name[len(prefix):].rsplit("_", 1)
        text = (folder / "st_ai_output" / "network.c").read_text(errors="replace")
        blocks = re.findall(r"\.flags = ([^,]+),", text)
        hardware_cycles = sum(int(value) for value in re.findall(r"\.estimated_npu_cycles = (\d+)", text))
        total_cycles = sum(int(value) for value in re.findall(r"\.estimated_tot_cycles = (\d+)", text))
        software_blocks = sum("pure_sw" in flags for flags in blocks)
        hybrid_blocks = sum("hybrid" in flags for flags in blocks)
        rows.append((name, int(size), hardware_cycles / 1e6, total_cycles / 1e6, len(blocks), hybrid_blocks, software_blocks))

    factors = [ST_MEASURED_MS[(name, size)] / total for name, size, _, total, *_ in rows if (name, size) in ST_MEASURED_MS]
    if not factors:
        raise SystemExit("no trial of a network measured by ST (yolov8n at 320 or 416) to scale with")
    factor = sum(factors) / len(factors)
    print("ms per million estimated cycles, from ST's measurements:", [round(value, 3) for value in factors])
    print(f"{'model':9s} {'size':>4s} {'NPU Mcycles':>11s} {'all Mcycles':>11s} {'blocks':>6s} {'hybrid':>6s} {'software':>8s} {'estimate ms':>11s} {'ST ms':>6s}")
    for name, size, hardware, total, count, hybrid, software in rows:
        measured = ST_MEASURED_MS.get((name, size))
        print(f"{name:9s} {size:4d} {hardware:11.1f} {total:11.1f} {count:6d} {hybrid:6d} {software:8d} {total * factor:11.1f} "
              f"{'' if measured is None else format(measured, '6.2f')}")


if __name__ == "__main__":
    main()

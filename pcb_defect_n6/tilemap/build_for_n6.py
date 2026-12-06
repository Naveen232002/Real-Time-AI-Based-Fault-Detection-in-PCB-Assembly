"""Compile a quantised tile-map network for the STM32N6 Neural-ART and install it in the firmware tree.

Usage (from pcb_defect_n6\\tilemap, with the project's Python):
    python build_for_n6.py --model onnx\\pcb_tilemap_p4_384_int8.onnx [--profile tilemap] [--no-install]
    python build_for_n6.py --header-only [--profile tilemap]     write tilemap_weights.h again

What it does:
  1. runs `stedgeai generate` with the memory layout of the FreeRTOS application
     (firmware\\Model\\my_mpools\\stm32n6-app2_NUCLEO-N657X0-Q_tilemap.mpool);
  2. reports memory use and how many steps ("epochs") run on the NPU. A SiLU that ST Edge AI could
     not map to the NPU is reported with the name of its tensor in the quantised model, so that
     export_quantize.py can be run again with --widen for that tensor;
  3. copies network.c, the stai_* files and the epoch-controller blobs to
     firmware\\Model\\NUCLEO-N657X0-Q-TileMap, and writes the weights as network_data.hex at the
     address of the flash pool (0x70380000);
  4. writes tilemap_weights.h with address, size and CRC-32 of the weights: the application checks
     at start-up that the weights it finds in the flash are those of the network it was built with.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

from common import ROOT

STEDGEAI = Path(r"C:\Naveen\Programs\ST Edge AI Core\4.0\Utilities\windows\stedgeai.exe")
OBJCOPY = Path(
    r"C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins"
    r"\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740"
    r"\tools\bin\arm-none-eabi-objcopy.exe"
)
MODEL_DIR = ROOT / "firmware" / "Model"
INSTALL_DIR = MODEL_DIR / "NUCLEO-N657X0-Q-TileMap"
PROFILES = "user_neuralart_NUCLEO-N657X0-Q.json"
INSTALLED_FILES = ("network.c", "network_ecblobs.h", "stai_network.c", "stai_network.h")


def weights_address(profile):
    """Start of the weights pool of a profile, read from its memory pool description."""
    profiles = json.loads((MODEL_DIR / PROFILES).read_text())
    pool_path = MODEL_DIR / profiles["Profiles"][profile]["memory_pool"]
    for pool in json.loads(pool_path.read_text())["memory"]["mempools"]:
        if pool["prop"]["rights"] == "ACC_READ":
            return pool["fname"], int(pool["offset"]["value"], 16)
    raise SystemExit(f"no read-only pool in {pool_path}")


def generate(model_path, profile, output_dir, workspace_dir):
    command = [
        str(STEDGEAI), "generate",
        "--model", str(model_path),
        "--target", "stm32n6",
        "--st-neural-art", f"{profile}@{PROFILES}",
        "--input-data-type", "uint8",
        "--output-data-type", "int8",
        "--inputs-ch-position", "chlast",
        "--outputs-ch-position", "chlast",
        "--output", str(output_dir),
        "--workspace", str(workspace_dir),
    ]
    result = subprocess.run(command, cwd=MODEL_DIR, capture_output=True, text=True)
    log = result.stdout + result.stderr
    (output_dir.parent / f"{output_dir.name}.log").write_text(log, encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join(line for line in log.splitlines() if "PASS" not in line and line.strip())[-3000:]
        raise SystemExit(f"stedgeai failed ({result.returncode}):\n{tail}")
    return log


def report(output_dir):
    """Print the memory and epoch summary of the generation report; returns the float SiLU node names."""
    text = (output_dir / "network_generate_report.txt").read_text(encoding="utf-8", errors="replace")
    wanted = re.compile(
        r"input 1/1|output 1/1|weights \(ro\)|activations \(rw\)|Total number of epochs|>> pure|>> hybrid|"
        r"\| epoch|npuRAM|octoFlash|weightsRAM|macc"
    )
    for line in text.splitlines():
        if wanted.search(line) and "Compiler arguments" not in line:
            print("   ", line.strip()[:170])
    network_c = (output_dir / "network.c").read_text(encoding="utf-8", errors="replace")
    return re.findall(r"Node (\S+) mapped on EmbedNets \(FLOAT\) as Swish", network_c)


def float_silu_tensors(model_path, output_dir, node_names):
    """Names, in the quantised model, of the SiLU outputs that ST Edge AI left in float."""
    import onnx
    from onnx import numpy_helper

    from export_quantize import silu_ranges

    compiled = onnx.load(str(next(output_dir.glob("*_OE_*.onnx"))))
    initialisers = {item.name: numpy_helper.to_array(item) for item in compiled.graph.initializer}
    consumers = {}
    for node in compiled.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    scales = {}
    for node in compiled.graph.node:
        if node.name in node_names:
            for user in consumers.get(node.output[0], []):
                if user.op_type == "QuantizeLinear":
                    scales[node.name] = float(initialisers[user.input[1]])
    candidates = silu_ranges(onnx.load(str(model_path)))
    found = []
    for node_name, scale in scales.items():
        for tensor, _, output_scale, _ in candidates:
            if abs(output_scale - scale) <= 1e-6 * scale:
                found.append((node_name, tensor))
    return found


def write_weights_header(profile):
    """Address, size and CRC-32 of the installed weights, for the start-up check of the application."""
    _, address = weights_address(profile)
    weights = (INSTALL_DIR / "network_data.bin").read_bytes()
    header = INSTALL_DIR / "tilemap_weights.h"
    header.write_text(
        "/*\n"
        " * Where the weights of the installed network are expected, and what they must be.\n"
        " * Generated by pcb_defect_n6\\tilemap\\build_for_n6.py together with network_data.bin; do not\n"
        " * edit by hand (python build_for_n6.py --header-only writes it again).\n"
        " *\n"
        " * The NPU reads the weights in place. The application compares their CRC-32 at start-up, so\n"
        " * that weights of another network in the flash are noticed instead of giving wrong results.\n"
        " */\n"
        "\n"
        "#ifndef TILEMAP_WEIGHTS_H\n"
        "#define TILEMAP_WEIGHTS_H\n"
        "\n"
        f"#define TILEMAP_WEIGHTS_ADDRESS 0x{address:08X}UL\n"
        f"#define TILEMAP_WEIGHTS_BYTES   {len(weights)}UL\n"
        f"#define TILEMAP_WEIGHTS_CRC32   0x{zlib.crc32(weights):08X}UL\n"
        "\n"
        "#endif /* TILEMAP_WEIGHTS_H */\n",
        encoding="utf-8",
    )
    print(f"weights: {len(weights)} bytes for address {hex(address)}, CRC-32 0x{zlib.crc32(weights):08X} -> {header.name}")


def install(output_dir, profile):
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    for name in INSTALLED_FILES:
        shutil.copyfile(output_dir / name, INSTALL_DIR / name)
    pool_name, address = weights_address(profile)
    raw = output_dir / f"network_atonbuf.{pool_name}.raw"
    weights_bin = INSTALL_DIR / "network_data.bin"
    weights_hex = INSTALL_DIR / "network_data.hex"
    shutil.copyfile(raw, weights_bin)
    subprocess.run(
        [str(OBJCOPY), "-I", "binary", str(weights_bin), "--change-addresses", hex(address), "-O", "ihex", str(weights_hex)],
        check=True,
    )
    write_weights_header(profile)
    print(f"installed in {INSTALL_DIR}:")
    for path in sorted(INSTALL_DIR.iterdir()):
        print(f"    {path.stat().st_size:9d}  {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="quantised ONNX model written by export_quantize.py")
    parser.add_argument("--profile", default="tilemap")
    parser.add_argument("--no-install", action="store_true", help="only compile and report")
    parser.add_argument("--header-only", action="store_true",
                        help="only write tilemap_weights.h for the weights that are installed (same --profile as at installation)")
    arguments = parser.parse_args()

    if arguments.header_only:
        write_weights_header(arguments.profile)
        return
    if not arguments.model:
        parser.error("--model is required")
    model_path = Path(arguments.model).resolve()
    output_dir = MODEL_DIR / "st_ai_output_tilemap"
    workspace_dir = MODEL_DIR / "st_ai_ws_tilemap"
    for folder in (output_dir, workspace_dir):
        shutil.rmtree(folder, ignore_errors=True)
    output_dir.mkdir(parents=True)

    print(f"compiling {model_path.name} with profile {arguments.profile} ...", flush=True)
    generate(model_path, arguments.profile, output_dir, workspace_dir)
    float_nodes = report(output_dir)
    if float_nodes:
        print("SiLU layers left in float on the CPU (slow):")
        for node_name, tensor in float_silu_tensors(model_path, output_dir, float_nodes):
            print(f"    {node_name}: {tensor}   -> export_quantize.py ... --widen \"{tensor}=1.06\"")
        if not arguments.no_install:
            print("not installed; widen the listed tensors and compile again (or use --no-install to inspect)")
            sys.exit(2)
    if not arguments.no_install:
        install(output_dir, arguments.profile)


if __name__ == "__main__":
    main()

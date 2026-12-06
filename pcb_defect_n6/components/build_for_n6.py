"""Compile the quantised component detector for the STM32N6 Neural-ART and install it in the firmware tree.

Usage (from pcb_defect_n6\\components, with the project's Python):
    python build_for_n6.py --model onnx\\components_v8n_384_int8.onnx [--no-install]
    python build_for_n6.py --header-only            write components_weights.h again

The network is generated with the name "components", so that it can live in one application next to the
tile-map network (which keeps the default name "network"): components.c, stai_components.c/.h and the
epoch-controller blobs go to firmware\\Model\\NUCLEO-N657X0-Q-Components, the weights as components_data.bin
and .hex for the address of the flash pool, and components_weights.h carries address, size and CRC-32 for
the start-up check of the application.

Memory layout: firmware\\Model\\my_mpools\\stm32n6-app2_NUCLEO-N657X0-Q_components.mpool. The activations use
the same RAM as those of the tile-map network (the two networks never run at the same time); the weights
have their own place in the flash, behind those of the tile map.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

from common import PROJECT

STEDGEAI = Path(r"C:\Naveen\Programs\ST Edge AI Core\4.0\Utilities\windows\stedgeai.exe")
OBJCOPY = Path(
    r"C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins"
    r"\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740"
    r"\tools\bin\arm-none-eabi-objcopy.exe"
)
NAME = "components"
MODEL_DIR = PROJECT / "firmware" / "Model"
INSTALL_DIR = MODEL_DIR / "NUCLEO-N657X0-Q-Components"
PROFILES = "user_neuralart_components.json"
PROFILE = "components"
INSTALLED_FILES = (f"{NAME}.c", f"{NAME}_ecblobs.h", f"stai_{NAME}.c", f"stai_{NAME}.h")


def weights_address():
    profiles = json.loads((MODEL_DIR / PROFILES).read_text())
    pool_path = MODEL_DIR / profiles["Profiles"][PROFILE]["memory_pool"]
    for pool in json.loads(pool_path.read_text())["memory"]["mempools"]:
        if pool["prop"]["rights"] == "ACC_READ":
            return pool["fname"], int(pool["offset"]["value"], 16)
    raise SystemExit(f"no read-only pool in {pool_path}")


def generate(model_path, output_dir, workspace_dir):
    command = [
        str(STEDGEAI), "generate",
        "--model", str(model_path),
        "--target", "stm32n6",
        "--name", NAME,
        "--st-neural-art", f"{PROFILE}@{PROFILES}",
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
    """Print the memory and epoch summary; returns the names of SiLU nodes left in float."""
    text = (output_dir / f"{NAME}_generate_report.txt").read_text(encoding="utf-8", errors="replace")
    wanted = re.compile(
        r"input 1/1|output \d/\d|weights \(ro\)|activations \(rw\)|Total number of epochs|>> pure|>> hybrid|"
        r"npuRAM|octoFlash|weightsRAM|macc"
    )
    for line in text.splitlines():
        if wanted.search(line) and "Compiler arguments" not in line:
            print("   ", line.strip()[:170])
    network_c = (output_dir / f"{NAME}.c").read_text(encoding="utf-8", errors="replace")
    software = re.findall(r"Node (\S+) mapped on EmbedNets \((\w+)\) as (\w+)", network_c)
    if software:
        kinds = {}
        for _, number_type, operation in software:
            kinds[(operation, number_type)] = kinds.get((operation, number_type), 0) + 1
        print("    steps computed by the processor:", kinds)
    return [node for node, number_type, operation in software if operation == "Swish" and number_type == "FLOAT"]


def float_silu_tensors(model_path, output_dir, node_names):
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


def write_weights_header():
    _, address = weights_address()
    weights = (INSTALL_DIR / f"{NAME}_data.bin").read_bytes()
    header = INSTALL_DIR / f"{NAME}_weights.h"
    header.write_text(
        "/*\n"
        " * Where the weights of the installed component detector are expected, and what they must be.\n"
        " * Generated by pcb_defect_n6\\components\\build_for_n6.py together with components_data.bin; do not\n"
        " * edit by hand (python build_for_n6.py --header-only writes it again).\n"
        " */\n"
        "\n"
        "#ifndef COMPONENTS_WEIGHTS_H\n"
        "#define COMPONENTS_WEIGHTS_H\n"
        "\n"
        f"#define COMPONENTS_WEIGHTS_ADDRESS 0x{address:08X}UL\n"
        f"#define COMPONENTS_WEIGHTS_BYTES   {len(weights)}UL\n"
        f"#define COMPONENTS_WEIGHTS_CRC32   0x{zlib.crc32(weights):08X}UL\n"
        "\n"
        "#endif /* COMPONENTS_WEIGHTS_H */\n",
        encoding="utf-8",
    )
    print(f"weights: {len(weights)} bytes for address {hex(address)}, CRC-32 0x{zlib.crc32(weights):08X} -> {header.name}")


def install(output_dir):
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    for name in INSTALLED_FILES:
        shutil.copyfile(output_dir / name, INSTALL_DIR / name)
    pool_name, address = weights_address()
    raw = output_dir / f"{NAME}_atonbuf.{pool_name}.raw"
    weights_bin = INSTALL_DIR / f"{NAME}_data.bin"
    weights_hex = INSTALL_DIR / f"{NAME}_data.hex"
    shutil.copyfile(raw, weights_bin)
    subprocess.run(
        [str(OBJCOPY), "-I", "binary", str(weights_bin), "--change-addresses", hex(address), "-O", "ihex", str(weights_hex)],
        check=True,
    )
    write_weights_header()
    print(f"installed in {INSTALL_DIR}:")
    for path in sorted(INSTALL_DIR.iterdir()):
        print(f"    {path.stat().st_size:9d}  {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="quantised ONNX model written by export_quantize.py")
    parser.add_argument("--no-install", action="store_true", help="only compile and report")
    parser.add_argument("--header-only", action="store_true")
    arguments = parser.parse_args()

    if arguments.header_only:
        write_weights_header()
        return
    if not arguments.model:
        parser.error("--model is required")
    model_path = Path(arguments.model).resolve()
    output_dir = MODEL_DIR / "st_ai_output_components"
    workspace_dir = MODEL_DIR / "st_ai_ws_components"
    for folder in (output_dir, workspace_dir):
        shutil.rmtree(folder, ignore_errors=True)
    output_dir.mkdir(parents=True)

    print(f"compiling {model_path.name} ...", flush=True)
    generate(model_path, output_dir, workspace_dir)
    float_nodes = report(output_dir)
    if float_nodes:
        print("SiLU layers left in float on the CPU (slow):")
        for node_name, tensor in float_silu_tensors(model_path, output_dir, float_nodes):
            print(f"    {node_name}: {tensor}   -> export_quantize.py ... --widen \"{tensor}=1.06\"")
        if not arguments.no_install:
            print("not installed; widen the listed tensors and compile again (or use --no-install to inspect)")
            sys.exit(2)
    if not arguments.no_install:
        install(output_dir)


if __name__ == "__main__":
    main()

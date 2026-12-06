"""Try the start from flash without moving the boot jumper.

In development boot mode (JP2 / BOOT1 on 2-3) the boot ROM starts nothing and waits for the debugger. This
script does by hand what the boot ROM does in flash boot mode: it puts the boot loader (FSBL\\ai_fsbl.hex) into
the RAM at 0x34180000 and starts it. The boot loader then finds the application in the flash at 0x70100000,
copies it into the RAM at 0x34000000 and starts it, as after a power-up with JP2 on 1-2.

Before that, the place of the application in the RAM is filled with a pattern: whatever runs afterwards can
only have come out of the flash. After a few seconds the processor is halted for a moment and the RAM is
compared with the signed application file, up to where the variables of the application begin.

What this does not cover is the first step of a real start, the boot ROM reading the boot loader out of the
flash. The same boot loader file at the same address has done that for the tile-map application.

Run an application from RAM once before this (tools\\components_build_run.ps1 -Run) if the flash was programmed
since the last power cycle: the application gets the flash controller going again, the boot loader does not.

Usage: python board_boot_check.py [--signed FILE] [--seconds 8] [--com COM11] [--log FILE]
       --signed   signed application that is expected in the flash (default: release_components\\2_application_sign.bin)
"""
import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

from board_run import CUBE_PROGRAMMER_BIN, GCC_BIN, GDB_PORT, GDB_SERVER, Console, reset_pulse

PROJECT = Path(__file__).resolve().parents[1]
BOOT_LOADER_HEX = PROJECT / "firmware" / "FSBL" / "ai_fsbl.hex"
BOOT_LOADER_FLASH = 0x70000000
BOOT_LOADER_RAM = 0x34180000      # where the boot ROM puts the boot loader image, header first
APPLICATION_RAM = 0x34000000      # where the boot loader puts the application image, header first
HEADER_BYTES = 0x400
PATTERN = bytes.fromhex("DEADBEEF")
SCRATCH_DIR = PROJECT / "firmware" / "Application" / "NUCLEO-N657X0-Q-Parts" / "build" / "app" / "obj"


def read_intel_hex(path):
    """(lowest address, bytes) of an Intel hex file; gaps are filled with 0xFF."""
    memory = {}
    upper = 0
    for line in Path(path).read_text().splitlines():
        if not line.startswith(":"):
            continue
        count = int(line[1:3], 16)
        address = int(line[3:7], 16)
        record = int(line[7:9], 16)
        data = bytes.fromhex(line[9:9 + 2 * count])
        if record == 0:
            for offset, value in enumerate(data):
                memory[upper + address + offset] = value
        elif record == 4:
            upper = int.from_bytes(data, "big") << 16
    lowest = min(memory)
    image = bytearray(b"\xff" * (max(memory) - lowest + 1))
    for address, value in memory.items():
        image[address - lowest] = value
    return lowest, bytes(image)


def run_gdb(commands, timeout=180):
    """Run gdb commands against the board through the ST-LINK gdb server. Returns (ok, output)."""
    subprocess.run(["taskkill", "/F", "/IM", GDB_SERVER.name], capture_output=True)
    server = subprocess.Popen(
        [str(GDB_SERVER), "-p", str(GDB_PORT), "-l", "1", "-d", "-s", "-cp", str(CUBE_PROGRAMMER_BIN), "-m", "1", "-g"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        time.sleep(2.5)
        if server.poll() is not None:
            return False, "gdb server did not start:\n" + server.stdout.read()
        script = SCRATCH_DIR / "boot_check.gdb"
        script.write_text("\n".join(["set pagination off", "target remote :%d" % GDB_PORT, *commands, "detach"]) + "\n")
        # An ELF file tells gdb the processor architecture; its symbols are not used
        arguments = [str(GCC_BIN / "arm-none-eabi-gdb.exe"), "-q", "-batch", "-x", script.name]
        if (SCRATCH_DIR / "Project.elf").exists():
            arguments.append("Project.elf")
        gdb = subprocess.run(
            arguments, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=str(SCRATCH_DIR),
        )
        script.unlink()
        return gdb.returncode == 0, gdb.stdout + gdb.stderr
    finally:
        time.sleep(0.5)
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--signed", default=str(PROJECT / "release_components" / "2_application_sign.bin"))
    parser.add_argument("--seconds", type=float, default=8.0, help="how long to listen to the console after the start")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--log", default=None, help="file that receives the console output")
    arguments = parser.parse_args()

    signed = Path(arguments.signed).read_bytes()
    if signed[:4] != b"STM2":
        sys.exit(f"{arguments.signed} is not a signed image")
    base, boot_loader = read_intel_hex(BOOT_LOADER_HEX)
    if base != BOOT_LOADER_FLASH or boot_loader[:4] != b"STM2":
        sys.exit(f"{BOOT_LOADER_HEX} is not a boot loader image for 0x{BOOT_LOADER_FLASH:08X}")
    stack, reset_handler = struct.unpack_from("<2I", boot_loader, HEADER_BYTES)
    if not BOOT_LOADER_RAM < reset_handler < BOOT_LOADER_RAM + len(boot_loader):
        sys.exit(f"the boot loader is not linked for 0x{BOOT_LOADER_RAM:08X}: reset handler at 0x{reset_handler:08X}")
    wiped_bytes = -(-len(signed) // 0x10000) * 0x10000
    if APPLICATION_RAM + wiped_bytes > BOOT_LOADER_RAM:
        sys.exit("the application image does not fit below the boot loader")

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    pattern_file = SCRATCH_DIR / "boot_check_pattern.bin"
    loader_file = SCRATCH_DIR / "boot_check_loader.bin"
    ram_file = SCRATCH_DIR / "boot_check_ram.bin"
    pattern_file.write_bytes(PATTERN * (wiped_bytes // len(PATTERN)))
    loader_file.write_bytes(boot_loader)

    console = Console(arguments.com)
    console.start()
    try:
        reset_output = reset_pulse()
        if "Error" in reset_output:
            sys.exit("cannot reset the board through the ST-LINK. Is JP2 on 2-3?\n" + reset_output[-800:])
        started, output = run_gdb([
            "monitor reset",
            f"restore {pattern_file.name} binary 0x{APPLICATION_RAM:08X}",
            f"restore {loader_file.name} binary 0x{BOOT_LOADER_RAM:08X}",
            f"set $sp = 0x{stack:08X}",
            f"set $pc = 0x{reset_handler & ~1:08X}",
        ])
        print(f"boot loader ({len(boot_loader)} bytes) written to 0x{BOOT_LOADER_RAM:08X} and started at 0x{reset_handler & ~1:08X}; "
              f"0x{APPLICATION_RAM:08X} .. 0x{APPLICATION_RAM + wiped_bytes:08X} filled with a pattern first")
        if not started:
            print(output[-2000:])
            sys.exit(1)
        time.sleep(arguments.seconds)
    finally:
        text = console.stop()
        pattern_file.unlink(missing_ok=True)
        loader_file.unlink(missing_ok=True)

    print("--- console (%s) ---" % arguments.com)
    print(text if text.strip() else "(nothing received)")
    if arguments.log:
        Path(arguments.log).write_text(text, encoding="utf-8")

    # What is in the RAM now? Halt for a moment, save it, continue.
    ram_file.unlink(missing_ok=True)
    _, output = run_gdb([f"dump binary memory {ram_file.name} 0x{APPLICATION_RAM:08X} 0x{APPLICATION_RAM + len(signed):08X}"])
    if not ram_file.exists():
        print("the RAM could not be read back:\n" + output[-1500:])
        sys.exit(1)
    ram = ram_file.read_bytes()
    ram_file.unlink()
    if ram[HEADER_BYTES:HEADER_BYTES + 64] == (PATTERN * 16):
        print("RESULT: the RAM still holds the pattern: the boot loader did not copy the application")
        sys.exit(1)
    # The application changes its variables (.data, the last part of the image) once it runs: compare up to the
    # first difference and say where that is.
    same = next((index for index in range(HEADER_BYTES, len(signed)) if ram[index] != signed[index]), len(signed))
    print(f"RAM 0x{APPLICATION_RAM + HEADER_BYTES:08X} .. 0x{APPLICATION_RAM + same:08X} is identical to the signed file "
          f"({same - HEADER_BYTES} of {len(signed) - HEADER_BYTES} bytes; the rest are variables of the running application)")
    running = "start-up complete" in text or "fps" in text
    print("RESULT: the boot loader copied the application out of the flash and " + ("it runs" if running else "nothing was printed"))
    sys.exit(0 if running else 1)


if __name__ == "__main__":
    main()

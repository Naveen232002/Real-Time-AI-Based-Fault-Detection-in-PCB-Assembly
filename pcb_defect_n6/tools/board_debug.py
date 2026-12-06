"""Load an application into RAM, run it to a breakpoint and print things there (development boot mode).

Usage: python board_debug.py <Project.elf> <breakpoint> "gdb command" ["gdb command" ...]
                             [--restore file.bin@0x34180000]

Example: python board_debug.py Project.elf __assert_func "bt 5" "print some_variable"

The application keeps running after the last command. If the breakpoint is not reached within the
time limit the processor is halted where it is and the commands run there.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from board_run import CUBE_PROGRAMMER_BIN, GCC_BIN, GDB_PORT, GDB_SERVER


def main():
    arguments = sys.argv[1:]
    restore = []
    while "--restore" in arguments:
        position = arguments.index("--restore")
        restore.append(arguments[position + 1])
        del arguments[position:position + 2]
    if len(arguments) < 3:
        sys.exit(__doc__)
    elf = Path(arguments[0]).resolve()
    breakpoint_location = arguments[1]
    commands = arguments[2:]

    subprocess.run(["taskkill", "/F", "/IM", GDB_SERVER.name], capture_output=True)
    server = subprocess.Popen(
        [str(GDB_SERVER), "-p", str(GDB_PORT), "-l", "1", "-d", "-s", "-cp", str(CUBE_PROGRAMMER_BIN), "-m", "1", "-g"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        time.sleep(2.5)
        if server.poll() is not None:
            sys.exit("gdb server did not start:\n" + server.stdout.read())
        gdb_arguments = [str(GCC_BIN / "arm-none-eabi-gdb.exe"), "-q", "-batch", "-ex", "set pagination off",
                         "-ex", "target remote :%d" % GDB_PORT, "-ex", "monitor reset", "-ex", "load"]
        for item in restore:
            file_name, _, address = item.rpartition("@")
            relative = os.path.relpath(Path(file_name).resolve(), elf.parent).replace(os.sep, "/")
            gdb_arguments += ["-ex", f"restore {relative} binary {address}"]
        gdb_arguments += ["-ex", f"break {breakpoint_location}", "-ex", "continue"]
        for command in commands:
            gdb_arguments += ["-ex", command]
        gdb_arguments += ["-ex", "delete", "-ex", "detach", str(elf)]
        try:
            gdb = subprocess.run(
                gdb_arguments, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                cwd=str(elf.parent),
            )
            output = gdb.stdout + gdb.stderr
        except subprocess.TimeoutExpired as expired:
            output = "(time limit reached)\n" + str(expired.stdout or "") + str(expired.stderr or "")
        print("\n".join(line for line in output.splitlines() if not line.startswith("Loading section")))
    finally:
        time.sleep(0.3)
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()

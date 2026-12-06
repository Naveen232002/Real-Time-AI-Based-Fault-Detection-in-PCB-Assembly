"""Attach gdb to the application that is running on the board, run a few gdb commands, let it continue.

The processor is halted while the commands run (a few hundred milliseconds) and resumes afterwards.
Nothing is loaded or reset. Useful to look at variables, memory and peripheral registers of the
RAM-loaded application.

Usage: python board_gdb.py <Project.elf> "print some_variable" "x/8xw 0x34200000" ...
"""
import subprocess
import sys
import time
from pathlib import Path

from board_run import CUBE_PROGRAMMER_BIN, GCC_BIN, GDB_PORT, GDB_SERVER


def run_commands(elf, commands, timeout=120):
    """Returns the gdb output of the commands, run against the live target."""
    subprocess.run(["taskkill", "/F", "/IM", GDB_SERVER.name], capture_output=True)
    server = subprocess.Popen(
        [str(GDB_SERVER), "-p", str(GDB_PORT), "-l", "1", "-d", "-s", "-cp", str(CUBE_PROGRAMMER_BIN), "-m", "1", "-g"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        time.sleep(2.5)
        if server.poll() is not None:
            return "gdb server did not start:\n" + server.stdout.read()
        # The commands go through a script file: a command line could not hold hundreds of them
        script = Path(elf).parent / "board_gdb_commands.gdb"
        script.write_text("\n".join(["set pagination off", "target remote :%d" % GDB_PORT, *commands, "detach"]) + "\n")
        arguments = [str(GCC_BIN / "arm-none-eabi-gdb.exe"), "-q", "-batch", "-x", script.name, str(elf)]
        gdb = subprocess.run(
            arguments, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            cwd=str(Path(elf).parent),
        )
        return gdb.stdout + gdb.stderr
    finally:
        time.sleep(0.3)
        if server.poll() is None:
            server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    elf = Path(sys.argv[1]).resolve()
    print(run_commands(elf, sys.argv[2:]))


if __name__ == "__main__":
    main()

"""Load an application into the RAM of the NUCLEO-N657X0-Q over the ST-LINK and start it.

The board must be in development boot mode (JP2 / BOOT1 moved): the boot ROM then waits for the
debugger instead of starting what is in the external flash. Nothing is written to the flash, and the
application is gone at the next reset or power cycle. This is ST's "Dev Mode" procedure (ST-LINK GDB
server + gdb "load") wrapped in one command, with the console of the board captured meanwhile.

Usage: python board_run.py <Project.elf> [--seconds 8] [--com COM11] [--log file]
                           [--restore file.bin@0x34180000 ...]

--restore writes a raw binary file into RAM after the ELF, for data the application expects to find
there (for example network weights of a build that keeps them in RAM).
"""
import argparse
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import serial

GCC_BIN = Path(
    r"C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins"
    r"\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740\tools\bin"
)
GDB_SERVER = Path(
    r"C:\Naveen\Programs\ST\STM32CubeIDE_1.14.1\STM32CubeIDE\plugins"
    r"\com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.win32_2.2.500.202604010938\tools\bin\ST-LINK_gdbserver.exe"
)
CUBE_PROGRAMMER_BIN = Path(r"C:\Naveen\Programs\Cube Programmer\bin")
GDB_PORT = 61234
RESTART_MARKER = b"restarting through Standby"
RESTART_WATCH_SECONDS = 7.0


class Console(threading.Thread):
    """Collects what the board prints on the ST-LINK virtual COM port."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.link = serial.Serial(port, 115200, timeout=0.2)
        self.link.reset_input_buffer()
        self.chunks = []
        self.first_data_time = None
        self.running = True

    def run(self):
        while self.running:
            data = self.link.read(4096)
            if data:
                if self.first_data_time is None:
                    self.first_data_time = time.time()
                self.chunks.append(data)

    def stop(self):
        self.running = False
        self.join(timeout=2)
        self.link.close()
        return b"".join(self.chunks).decode("utf-8", "replace")


def wait_for_port(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def programmer(*arguments):
    result = subprocess.run(
        [str(CUBE_PROGRAMMER_BIN / "STM32_Programmer_CLI.exe"), "-c", "port=SWD", *arguments],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    return result.stdout + result.stderr


def reset_pulse():
    """Pulse the reset pin and leave the boot ROM in its development-mode wait loop, debug port open.

    If the plain pulse is refused (chip in Standby, or the debug port left closed by an earlier
    connection under reset) a connection under reset followed by a hardware reset wakes it first.
    Returns the programmer output of the last attempt.
    """
    output = programmer("mode=HWRSTPULSE", "ap=1")
    if "Error" in output:
        programmer("mode=UR", "-hardRst")
        time.sleep(1.0)
        output = programmer("mode=HWRSTPULSE", "ap=1")
    time.sleep(0.5)
    return output


def load_and_start(elf, extra_gdb_commands=(), pulse_reset=True):
    """Reset the chip, write the ELF into RAM, start it. Returns the gdb and server output."""
    subprocess.run(["taskkill", "/F", "/IM", GDB_SERVER.name], capture_output=True)
    if pulse_reset:
        reset_output = reset_pulse()
        if "Error" in reset_output:
            return False, "", reset_output
    server = subprocess.Popen(
        [str(GDB_SERVER), "-p", str(GDB_PORT), "-l", "1", "-d", "-s", "-cp", str(CUBE_PROGRAMMER_BIN), "-m", "1", "-g"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        # The server accepts a single connection: wait by watching the process instead of probing the port
        time.sleep(2.5)
        if server.poll() is not None:
            return False, "", server.stdout.read()
        commands = ["target remote :%d" % GDB_PORT, "monitor reset", "load", *extra_gdb_commands, "detach"]
        arguments = [str(GCC_BIN / "arm-none-eabi-gdb.exe"), "-q", "-batch"]
        for command in commands:
            arguments += ["-ex", command]
        arguments.append(str(elf))
        # gdb splits the arguments of "restore" at spaces: run it next to the ELF and use relative paths
        gdb = subprocess.run(
            arguments, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            cwd=str(Path(elf).parent),
        )
        return gdb.returncode == 0, gdb.stdout + gdb.stderr, ""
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
    parser.add_argument("elf")
    parser.add_argument("--seconds", type=float, default=8.0, help="how long to listen to the console after the start")
    parser.add_argument("--com", default="COM11")
    parser.add_argument("--log", default=None, help="file that receives the console output")
    parser.add_argument("--no-reset-pulse", action="store_true", help="skip the reset pin pulse before loading")
    parser.add_argument("--restore", action="append", default=[], metavar="FILE@ADDRESS",
                        help="raw binary file to write into RAM after the ELF; may be repeated")
    arguments = parser.parse_args()

    elf = Path(arguments.elf).resolve()
    if not elf.exists():
        sys.exit(f"not found: {elf}")
    extra_commands = []
    for item in arguments.restore:
        file_name, _, address = item.rpartition("@")
        data_file = Path(file_name).resolve()
        if not data_file.exists():
            sys.exit(f"not found: {data_file}")
        relative = os.path.relpath(data_file, elf.parent).replace(os.sep, "/")
        if " " in relative:
            sys.exit(f"the path from the ELF to {data_file} must not contain spaces")
        extra_commands.append(f"restore {relative} binary {address}")
    console = Console(arguments.com)
    console.start()
    started, gdb_output, server_output = load_and_start(elf, extra_commands, not arguments.no_reset_pulse)
    start_time = time.time()
    if started:
        # An application that finds the external flash stuck (typical right after programming it)
        # power-cycles it through Standby mode and is reset by its watchdog; RAM is lost, load again.
        deadline = time.time() + RESTART_WATCH_SECONDS
        while time.time() < deadline and console.first_data_time is None:
            time.sleep(0.1)
        time.sleep(0.5)
        if RESTART_MARKER in b"".join(console.chunks):
            print("the application restarted the board through Standby (flash recovery); loading it again")
            time.sleep(1.5)
            started, gdb_output, server_output = load_and_start(elf, extra_commands, True)
            start_time = time.time()
    lines = [line for line in gdb_output.splitlines() if line.strip()]
    print("\n".join(line for line in lines if any(word in line for word in ("Loading", "Start address", "Transfer rate", "rror", "detached", "Detaching", "Restoring"))))
    if not started:
        print(gdb_output[-2000:])
        print(server_output[-2000:])
    time.sleep(max(0.0, start_time + arguments.seconds - time.time()))
    first_data_time = console.first_data_time
    text = console.stop()
    if first_data_time is not None:
        print("first console output %.1f s after the start" % (first_data_time - start_time))
    print("--- console (%s) ---" % arguments.com)
    print(text if text.strip() else "(nothing received)")
    if arguments.log:
        Path(arguments.log).write_text(text, encoding="utf-8")
    sys.exit(0 if started else 1)


if __name__ == "__main__":
    main()

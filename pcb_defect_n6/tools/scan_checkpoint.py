"""List every Python global the checkpoint's pickle refers to, without executing the pickle."""
import pickletools
import zipfile
from collections import Counter
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "hf_model" / "best.pt"


def main():
    with zipfile.ZipFile(WEIGHTS) as archive:
        pickle_names = [name for name in archive.namelist() if name.endswith(".pkl")]
        print("pickles in archive:", pickle_names)
        references = Counter()
        for pickle_name in pickle_names:
            data = archive.read(pickle_name)
            strings = []
            for opcode, argument, _position in pickletools.genops(data):
                if opcode.name == "GLOBAL":
                    module, name = argument.split(" ", 1)
                    references[(module, name)] += 1
                elif opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                    strings.append(argument)
                elif opcode.name == "STACK_GLOBAL":
                    references[(strings[-2], strings[-1])] += 1

    by_package = Counter()
    for (module, _name), count in references.items():
        by_package[module.split(".")[0]] += count
    print("top-level packages referenced:", dict(by_package))
    print("globals outside torch / ultralytics:")
    for (module, name), count in sorted(references.items()):
        if module.split(".")[0] not in ("torch", "ultralytics"):
            print(f"  {module}.{name}  x{count}")


if __name__ == "__main__":
    main()

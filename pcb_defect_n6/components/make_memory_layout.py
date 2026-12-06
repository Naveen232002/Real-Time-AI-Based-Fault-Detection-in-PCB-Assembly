"""Write the memory pool description and the compiler profile of the component detector.

Both are derived from those of the tile map, which stay as they are:
  - activations: the same RAM as the tile-map network (the two networks never run at the same time);
    --ram-start / --ram-kbytes move or enlarge that pool if the detector needs more;
  - weights: their own place in the flash (--flash), behind the weights of the tile map at 0x70380000.
"""
import argparse
import json

from common import PROJECT

MODEL_DIR = PROJECT / "firmware" / "Model"
SOURCE_POOL = MODEL_DIR / "my_mpools" / "stm32n6-app2_NUCLEO-N657X0-Q_tilemap.mpool"
TARGET_POOL = MODEL_DIR / "my_mpools" / "stm32n6-app2_NUCLEO-N657X0-Q_components.mpool"
SOURCE_PROFILES = MODEL_DIR / "user_neuralart_NUCLEO-N657X0-Q.json"
TARGET_PROFILES = MODEL_DIR / "user_neuralart_components.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flash", default="0x70600000", help="start of the weights in the flash")
    parser.add_argument("--ram-start", default="0x34200000", help="start of the activations")
    parser.add_argument("--ram-kbytes", type=int, default=1024, help="size of the activations pool")
    parser.add_argument("--ram2-start", default="0x34180000", help="start of a second activations pool in front of it")
    parser.add_argument("--ram2-kbytes", type=int, default=0, help="size of the second pool (0: not used)")
    arguments = parser.parse_args()

    layout = json.loads(SOURCE_POOL.read_text())
    for parameter in layout["params"]["param"]:
        if parameter["paramname"] == "max_onchip_sram_size":
            parameter["value"] = str(arguments.ram_kbytes + arguments.ram2_kbytes)
    for pool in layout["memory"]["mempools"]:
        if pool["name"] == "npuRAM3":
            pool["offset"]["value"] = arguments.ram_start
            pool["size"]["value"] = str(arguments.ram_kbytes)
        if pool["name"] == "cpuRAM2":
            pool["offset"]["value"] = arguments.ram2_start
            pool["size"]["value"] = str(arguments.ram2_kbytes)
        if pool["prop"]["rights"] == "ACC_READ":
            pool["offset"]["value"] = arguments.flash
    TARGET_POOL.write_text(json.dumps(layout, indent="\t") + "\n")

    options = json.loads(SOURCE_PROFILES.read_text())["Profiles"]["tilemap"]["options"]
    profiles = {
        "Globals": {},
        "Profiles": {
            "components": {
                "memory_pool": f"./my_mpools/{TARGET_POOL.name}",
                "options": options,
            }
        },
    }
    TARGET_PROFILES.write_text(json.dumps(profiles, indent=4) + "\n")
    print(f"{TARGET_POOL.name}: activations {arguments.ram_kbytes} KB at {arguments.ram_start} and {arguments.ram2_kbytes} KB at {arguments.ram2_start}, weights at {arguments.flash}")
    print(f"{TARGET_PROFILES.name}: profile 'components' with options {options}")


if __name__ == "__main__":
    main()

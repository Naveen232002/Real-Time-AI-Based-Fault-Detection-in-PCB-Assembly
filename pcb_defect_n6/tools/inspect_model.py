"""Print what the Hugging Face checkpoint actually contains (architecture, size, classes, head type)."""
from pathlib import Path

import torch
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "hf_model" / "best_clean.pt"


def main():
    model = YOLO(str(WEIGHTS))
    network = model.model
    print("task:", model.task)
    print("class names:", network.names)
    print("yaml file:", network.yaml.get("yaml_file"), "| scale:", network.yaml.get("scale"))
    train_args = getattr(network, "args", {})
    if not isinstance(train_args, dict):
        train_args = vars(train_args)
    print("train imgsz:", train_args.get("imgsz"), "| train model arg:", train_args.get("model"))

    summary = model.info(detailed=False, verbose=True, imgsz=640)
    print("model.info at 640:", summary)
    print("parameters counted directly:", f"{sum(p.numel() for p in network.parameters()):,}")

    head = network.model[-1]
    print("head type:", type(head).__name__)
    for attribute in ("nc", "nl", "reg_max", "end2end", "max_det", "stride", "legacy"):
        print(f"  head.{attribute} =", getattr(head, attribute, "n/a"))

    print("modules by type:")
    counts = {}
    for module in network.model:
        counts[type(module).__name__] = counts.get(type(module).__name__, 0) + 1
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")

    print("per-layer output shapes for a 256x256 input (CHW, bytes as int8):")
    network.eval()
    sample = torch.zeros(1, 3, 256, 256)
    saved = []
    x = sample
    peak = 0
    for index, module in enumerate(network.model):
        if module.f != -1:
            x = saved[module.f] if isinstance(module.f, int) else [x if j == -1 else saved[j] for j in module.f]
        x = module(x)
        saved.append(x if module.i in network.save else None)
        if isinstance(x, torch.Tensor):
            shape = tuple(x.shape[1:])
            size = x.numel()
            print(f"  {index:2d} {type(module).__name__:12s} {str(shape):18s} {size / 1024:8.0f} KiB")
        else:
            print(f"  {index:2d} {type(module).__name__:12s} (head output)")


if __name__ == "__main__":
    main()

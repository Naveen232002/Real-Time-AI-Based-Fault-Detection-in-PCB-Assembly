"""Re-save the Hugging Face checkpoint without its pickled Albumentations objects.

The published best.pt stores the training-time augmentation transforms, so it cannot be opened unless
albumentations is installed. Only the network is needed here: the seven transform classes are replaced
by inert placeholders while loading, removed from the training arguments, and a clean copy is written.
"""
import sys
import types
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "hf_model"
SOURCE = MODEL_DIR / "best.pt"
CLEAN = MODEL_DIR / "best_clean.pt"

PLACEHOLDER_MODULES = {
    "albumentations": (),
    "albumentations.augmentations": (),
    "albumentations.augmentations.blur": (),
    "albumentations.augmentations.blur.transforms": ("Blur", "MedianBlur", "MotionBlur"),
    "albumentations.augmentations.pixel": (),
    "albumentations.augmentations.pixel.transforms": ("CLAHE", "GaussNoise", "ImageCompression", "ToGray"),
}


def _unused_method(*args, **kwargs):
    return None


class Placeholder:
    """Stands in for an Albumentations transform; holds whatever state the pickle carries."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __getattr__(self, name):
        # the pickle also stores bound methods of the transforms (getattr(obj, "apply_to_...")):
        # hand back something harmless for any ordinary attribute
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _unused_method


def install_placeholders():
    for module_name, class_names in PLACEHOLDER_MODULES.items():
        module = types.ModuleType(module_name)
        module.__path__ = []
        for class_name in class_names:
            setattr(module, class_name, type(class_name, (Placeholder,), {"__module__": module_name}))
        sys.modules[module_name] = module


def remove_placeholders():
    for module_name in PLACEHOLDER_MODULES:
        sys.modules.pop(module_name, None)


def contains_placeholder(value):
    if isinstance(value, Placeholder):
        return True
    if isinstance(value, (list, tuple, set)):
        return any(contains_placeholder(item) for item in value)
    if isinstance(value, dict):
        return any(contains_placeholder(item) for item in value.values())
    return False


def strip(mapping, label):
    removed = [key for key, value in list(mapping.items()) if contains_placeholder(value)]
    for key in removed:
        mapping.pop(key)
    print(f"{label}: removed {removed}")


def main():
    install_placeholders()
    from ultralytics import YOLO

    model = YOLO(str(SOURCE))
    strip(model.overrides, "model.overrides")
    if isinstance(model.ckpt.get("train_args"), dict):
        strip(model.ckpt["train_args"], "ckpt['train_args']")
    network_args = getattr(model.model, "args", None)
    if isinstance(network_args, dict):
        strip(network_args, "network.args")
    elif network_args is not None:
        strip(vars(network_args), "network.args")
    for key in list(model.ckpt):
        if contains_placeholder(model.ckpt[key]):
            print("dropping checkpoint entry", key)
            model.ckpt.pop(key)

    model.save(str(CLEAN))
    remove_placeholders()
    print("clean checkpoint:", CLEAN, f"{CLEAN.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Shared paths and names of the component detector."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

SOURCE_DATASET = HERE / "dataset" / "fine"  # tiles of 1024 px as published
VIEWS_DATASET = HERE / "views"  # 384 px views cut from the tiles, what the network is trained on
RUNS = HERE / "runs"
ONNX_DIR = HERE / "onnx"
RESULTS = HERE / "results"
WEIGHTS_DIR = PROJECT / "tilemap" / "weights"  # COCO weights of YOLOv8n, already downloaded for the tile map

INPUT_SIZE = 384

CLASS_NAMES = [
    "Resistor",
    "Capacitor",
    "Electrolytic Capacitor",
    "IC",
    "Inductor",
    "Diode",
    "LED",
    "Transistor",
    "Oscillator",
    "Connector",
    "Switch/Button",
    "Other",
    "Marker",
]
NUM_CLASSES = len(CLASS_NAMES)


def read_labels(path):
    """YOLO label file -> list of (class, x centre, y centre, width, height), all relative to the picture."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((int(float(parts[0])), *[float(value) for value in parts[1:5]]))
    return rows


def board_of(tile_name):
    """Tiles are named <board>_x<left>_y<top>.jpg; the board name tells which tiles belong together."""
    stem = Path(tile_name).stem
    head, _, _ = stem.rpartition("_x")
    return head or stem

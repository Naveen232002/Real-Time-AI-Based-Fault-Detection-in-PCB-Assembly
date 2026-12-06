"""Print the accuracy tables of README_TILEMAP.md (Markdown) from the files in tilemap\\results.

Read:  board_val_zoom1.json, board_val_zoom2.json   written by tools\\board_inject.py --count 0
       evaluation_compiled.json                     written by evaluate.py --compiled (deploy.ps1)
       evaluation_<run>_float.json                  written by evaluate.py --run <run>

Usage: python accuracy_tables.py [--run fpn_384_e160]
"""
import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SHORT_NAMES = ["insufficient solder", "excess solder", "solder bridge", "solder void", "missing component",
               "shifted component", "burn", "damage", "oxidation"]
VIEW_TITLES = {1: "Whole picture", 2: "Quarters (2x closer)"}


def load(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def share(part, whole):
    return f"{part} of {whole} ({100.0 * part / whole:.0f} %)" if whole else "-"


def detection_rows(summary):
    """The four detection figures of one summary (see metrics.DefectIndex.summary)."""
    return [
        share(summary["found"], summary["boxes"]),
        f"{summary['false_groups']} in {summary['views']} views",
        share(summary["defective_views_flagged"], summary["defective_views"]),
        share(summary["clean_views_flagged"], summary["clean_views"]),
    ]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="fpn_384_e160")
    arguments = parser.parse_args()

    board = {zoom: load(f"board_val_zoom{zoom}.json") for zoom in (1, 2)}
    compiled = load("evaluation_compiled.json")
    floating = load(f"evaluation_{arguments.run}_float.json")
    zooms = [zoom for zoom in (1, 2) if board[zoom]]

    print("### Measured on the board\n")
    labels = [
        "Labelled defects found, with the right class",
        "False alarms (groups of tiles on no label of their class)",
        "Views with a defect that raise an alarm",
        "Views without a defect that raise an alarm",
    ]
    columns = [detection_rows(board[zoom]["board"]) for zoom in zooms]
    print(table([""] + [VIEW_TITLES[zoom] for zoom in zooms], [[label, *cells] for label, cells in zip(labels, zip(*columns))]))

    print("\nPer class, defects found of those labelled:\n")
    rows = []
    for class_id, name in enumerate(SHORT_NAMES):
        cells = []
        for zoom in zooms:
            entry = board[zoom]["board"]["per_class"][class_id]
            cells.append(share(entry["found"], entry["boxes"]) if entry["boxes"] else "no example")
            cells.append(entry["false_groups"])
        rows.append([name, *cells])
    header = ["Class"]
    for zoom in zooms:
        header += [VIEW_TITLES[zoom], "false alarms"]
    print(table(header, rows))

    print("\n### The same views through the other forms of the network\n")
    rows = []
    sources = [
        ("float network on the PC", lambda zoom: floating and floating.get(f"val_zoom{zoom}")),
        ("int8 graph compiled for the NPU, run on the PC", lambda zoom: compiled and compiled.get(f"val_zoom{zoom}")),
        ("**NPU on the board**", lambda zoom: board[zoom]["board"]),
    ]
    for title, getter in sources:
        cells = []
        for zoom in zooms:
            summary = getter(zoom)
            if summary is None:
                cells += ["-", "-", "-"]
                continue
            tile_map = f"{summary['tile_map']:.3f}" if "tile_map" in summary else "-"
            cells += [f"{summary['found']} ({100.0 * summary['found'] / summary['boxes']:.1f} %)", summary["false_groups"], tile_map]
        rows.append([title, *cells])
    header = ["Network"]
    for zoom in zooms:
        header += [f"{VIEW_TITLES[zoom]}: found", "false alarms", "tile mAP"]
    print(table(header, rows))

    print("\nint8 tile maps, board against PC (1 step = 1/16 logit):\n")
    rows = []
    for zoom in zooms:
        agreement = board[zoom]["agreement"]
        rows.append([
            VIEW_TITLES[zoom],
            f"{100.0 * agreement['identical']:.0f} %",
            f"{100.0 * agreement['within_1_step']:.0f} %",
            f"{100.0 * agreement['within_4_steps']:.0f} %",
            f"{agreement['largest_difference_steps']} steps",
            f"{agreement['mean_difference_logit']:+.2f} logit",
        ])
    print(table(["Views", "identical", "within 1 step", "within 4 steps", "largest difference", "mean difference"], rows))


if __name__ == "__main__":
    main()

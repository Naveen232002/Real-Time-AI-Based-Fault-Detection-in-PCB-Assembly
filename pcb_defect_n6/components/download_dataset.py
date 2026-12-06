"""Download and unpack the component dataset (ParsaVictor/pcb-component-detection, 860 MB)."""
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
DOWNLOAD = HERE / "dataset_download"
DATASET = HERE / "dataset"


def main():
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    archive = Path(
        hf_hub_download(
            "ParsaVictor/pcb-component-detection",
            "images_and_labels.zip",
            repo_type="dataset",
            local_dir=str(DOWNLOAD),
        )
    )
    print("downloaded", archive, archive.stat().st_size, "bytes", flush=True)
    DATASET.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        print(len(names), "entries; first:", names[:5], flush=True)
        bundle.extractall(DATASET)
    for split in ["train", "val", "test"]:
        images = list(DATASET.rglob(f"images/{split}/*"))
        labels = list(DATASET.rglob(f"labels/{split}/*.txt"))
        print(split, len(images), "images", len(labels), "label files", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

"""Train the component detector: YOLOv8n (COCO weights) on the 384 x 384 views of make_views.py.

The views already carry the scale range of the camera, quarter turns, mirrors, blur and noise; the trainer adds
mosaics, a little more zoom, colour changes and mirrors.

    python train.py --name v8n_384                                   first training, from the COCO weights
    python train.py --name v8n_384_camera --weights runs\\v8n_384\\weights\\last.pt
                    --data views_camera\\views.yaml --epochs 14 --lr0 0.003 --close-mosaic 4
                                                                     continued on the views of make_camera_views.py
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from common import HERE, INPUT_SIZE, RUNS, VIEWS_DATASET, WEIGHTS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v8n_384")
    parser.add_argument("--weights", default=str(WEIGHTS_DIR / "yolov8n.pt"))
    parser.add_argument("--data", default=str(VIEWS_DATASET / "views.yaml"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--close-mosaic", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()

    if arguments.resume:
        model = YOLO(str(RUNS / arguments.name / "weights" / "last.pt"))
        model.train(resume=True)
        return

    model = YOLO(arguments.weights)
    data = Path(arguments.data)
    model.train(
        data=str(data if data.is_absolute() else HERE / data),
        imgsz=INPUT_SIZE,
        epochs=arguments.epochs,
        batch=arguments.batch,
        workers=arguments.workers,
        device=0,
        project=str(RUNS),
        name=arguments.name,
        exist_ok=True,
        optimizer="SGD",
        lr0=arguments.lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=arguments.warmup,
        close_mosaic=arguments.close_mosaic,
        mosaic=1.0,
        scale=0.3,
        translate=0.1,
        degrees=0.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        erasing=0.0,
        patience=0,
        amp=True,
        cache=False,
        plots=True,
        seed=0,
        deterministic=False,
        verbose=True,
    )


if __name__ == "__main__":
    main()

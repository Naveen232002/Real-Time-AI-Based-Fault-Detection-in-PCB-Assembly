"""Train the tile-map defect classifier on the GPU.

Usage (from pcb_defect_n6\\tilemap, with the project's Python):
    python train.py --name p4_384 --arch p4 [--size 384] [--epochs 80] [--batch 32]

The averaged weights (exponential moving average) are written to runs/<name>/last.pt after every
epoch; that file is what evaluate.py and export_quantize.py read. The dataset's test split is used
to watch progress, so the val split stays untouched for the final accuracy figures.
"""
import argparse
import copy
import csv
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import CLASS_NAMES, INPUT_SIZE, RUNS_DIR
from dataset import TrainingViews, cached_views, seed_worker
from metrics import DefectIndex, predict, tile_average_precision
from model import TileMapNet

FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
EMA_DECAY = 0.999
WARMUP_EPOCHS = 3


def focal_loss(logits, targets, valid):
    """Sigmoid focal loss over the labelled tiles, divided by the number of positive tiles."""
    probability = torch.sigmoid(logits)
    cross_entropy = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    correct = probability * targets + (1.0 - probability) * (1.0 - targets)
    weight = (FOCAL_ALPHA * targets + (1.0 - FOCAL_ALPHA) * (1.0 - targets)) * (1.0 - correct) ** FOCAL_GAMMA
    return (weight * cross_entropy * valid).sum() / targets.sum().clamp(min=1.0)


def learning_rate(step, steps_per_epoch, total_steps, peak):
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    if step < warmup_steps:
        return peak * (0.01 + 0.99 * step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def update_average(average, model, step):
    decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
    for averaged, current in zip(average.state_dict().values(), model.state_dict().values()):
        if averaged.dtype.is_floating_point:
            averaged.mul_(decay).add_(current.detach(), alpha=1.0 - decay)
        else:
            averaged.copy_(current)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arch", default="p4", choices=["p4", "fpn"])
    parser.add_argument("--size", type=int, default=INPUT_SIZE)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--check-every", type=int, default=4, help="epochs between accuracy checks")
    arguments = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    run_dir = RUNS_DIR / arguments.name
    run_dir.mkdir(parents=True, exist_ok=True)

    training_views = TrainingViews(arguments.size)
    sampler = WeightedRandomSampler(
        torch.as_tensor(training_views.sampling_weights()), num_samples=len(training_views), replacement=True
    )
    loader = DataLoader(
        training_views,
        batch_size=arguments.batch,
        sampler=sampler,
        num_workers=arguments.workers,
        persistent_workers=True,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        prefetch_factor=4,
    )
    check_pictures, check_targets, check_valid, check_views = cached_views("test", arguments.size, 1)
    check_index = DefectIndex([check_views.view_boxes(item) for item in range(len(check_views))], arguments.size)
    check_targets, check_valid = check_targets.numpy(), check_valid.numpy()

    model = TileMapNet(arguments.arch, pretrained=True).to(device).to(memory_format=torch.channels_last)
    average = copy.deepcopy(model).eval()
    for parameter in average.parameters():
        parameter.requires_grad_(False)

    decayed, plain = [], []
    for name, parameter in model.named_parameters():
        (decayed if parameter.ndim > 1 else plain).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decayed, "weight_decay": arguments.weight_decay}, {"params": plain, "weight_decay": 0.0}],
        lr=arguments.lr,
    )
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = len(loader)
    total_steps = arguments.epochs * steps_per_epoch
    print(
        f"{arguments.name}: {arguments.arch} at {arguments.size} px, {len(training_views)} training pictures, "
        f"{steps_per_epoch} steps per epoch, {arguments.epochs} epochs",
        flush=True,
    )

    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as log_file:
        csv.writer(log_file).writerow(["epoch", "loss", "seconds", "tile_map", "recall_at_0", "false_groups_at_0"])

    step = 0
    for epoch in range(1, arguments.epochs + 1):
        model.train()
        started = time.perf_counter()
        loss_sum = 0.0
        for pictures, targets, valid in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, steps_per_epoch, total_steps, arguments.lr)
            pictures = pictures.to(device, non_blocking=True).float().div_(255.0).contiguous(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True).float()
            valid = valid.to(device, non_blocking=True).float()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(pictures)
            loss = focal_loss(logits.float(), targets, valid)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            update_average(average, model, step)
            loss_sum += loss.item()
        seconds = time.perf_counter() - started
        mean_loss = loss_sum / steps_per_epoch

        row = [epoch, f"{mean_loss:.5f}", f"{seconds:.1f}", "", "", ""]
        message = f"epoch {epoch:3d}/{arguments.epochs}  loss {mean_loss:.4f}  {seconds:.0f} s"
        if epoch % arguments.check_every == 0 or epoch == arguments.epochs:
            logits = predict(average, check_pictures, device)
            precision = tile_average_precision(logits, check_targets, check_valid)
            summary = check_index.summary(logits, np.zeros(len(CLASS_NAMES)))
            tile_map = float(np.nanmean(precision))
            recall = summary["found"] / max(summary["boxes"], 1)
            row[3:] = [f"{tile_map:.4f}", f"{recall:.4f}", summary["false_groups"]]
            message += (
                f"  | test split: tile mAP {tile_map:.3f}, boxes found {recall:.3f}, "
                f"false groups {summary['false_groups']}, clean views flagged "
                f"{summary['clean_views_flagged']}/{summary['clean_views']}"
            )
        print(message, flush=True)
        with open(log_path, "a", newline="") as log_file:
            csv.writer(log_file).writerow(row)
        torch.save(
            {
                "model": average.describe(),
                "state_dict": average.state_dict(),
                "size": arguments.size,
                "epoch": epoch,
                "class_names": CLASS_NAMES,
            },
            run_dir / "last.pt",
        )
    print("DONE", run_dir / "last.pt", flush=True)


if __name__ == "__main__":
    main()

"""Tile-map defect classifier built on the YOLOv8n backbone.

Two variants, both with one output map at 1/16 of the input size:

  p4    backbone layers 0..6 (the stride-16 features) and a small classification head
  fpn   layers 0..12 of YOLOv8n: the backbone to stride 32 with its pooling block, upsampled and
        merged with the stride-16 features (the first step of YOLO's feature pyramid), then the head

The convolution/normalisation/SiLU blocks are the ones the STM32N6 Neural-ART already runs for ST's
YOLOv8n; the head is one more 3 x 3 block and a 1 x 1 convolution that gives one logit per class and
tile. There is no box regression, no multi-scale output and no post-processing network tail.
"""
import math

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.modules import Conv

from common import NUM_CLASSES, WEIGHTS_DIR

PRIOR_PROBABILITY = 0.01  # initial score of every tile, so that training starts from "no defect"
ARCHITECTURES = {"p4": 7, "fpn": 13}  # number of YOLOv8n layers used


def yolo_layers(scale, pretrained, count):
    """First `count` layers of YOLOv8<scale>, with COCO weights when pretrained."""
    name = f"yolov8{scale}"
    if pretrained:
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        yolo = YOLO(str(WEIGHTS_DIR / f"{name}.pt"))
    else:
        yolo = YOLO(f"{name}.yaml")
    layers = nn.ModuleList(list(yolo.model.model[:count]))
    for parameter in layers.parameters():
        parameter.requires_grad_(True)
    return layers


class TileMapNet(nn.Module):
    def __init__(self, architecture="p4", scale="n", pretrained=True, head_channels=128, num_classes=NUM_CLASSES):
        super().__init__()
        self.architecture = architecture
        self.scale = scale
        self.head_channels = head_channels
        self.layers = yolo_layers(scale, pretrained, ARCHITECTURES[architecture])
        with torch.no_grad():
            features = self.features(torch.zeros(1, 3, 64, 64))
        self.head = nn.Sequential(
            Conv(features.shape[1], head_channels, 3),
            nn.Conv2d(head_channels, num_classes, 1),
        )
        nn.init.normal_(self.head[1].weight, std=0.01)
        nn.init.constant_(self.head[1].bias, -math.log((1 - PRIOR_PROBABILITY) / PRIOR_PROBABILITY))

    def features(self, x):
        for layer in self.layers[:7]:
            x = layer(x)
        if self.architecture == "p4":
            return x
        stride16 = x
        x = self.layers[7](x)
        x = self.layers[8](x)
        x = self.layers[9](x)
        x = self.layers[10](x)  # nearest-neighbour upsampling back to stride 16
        x = torch.cat([x, stride16], dim=1)
        return self.layers[12](x)

    def forward(self, x):
        """x: RGB pictures, values 0..1, [batch, 3, H, W]. Returns logits [batch, classes, H/16, W/16]."""
        return self.head(self.features(x))

    def describe(self):
        return {"architecture": self.architecture, "scale": self.scale, "head_channels": self.head_channels}


def load_checkpoint(path, device="cpu"):
    """Rebuild the network stored by train.py (the averaged weights) in evaluation mode."""
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    model = TileMapNet(pretrained=False, **checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint

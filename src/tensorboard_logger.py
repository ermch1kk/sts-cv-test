from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

BOX_METRICS = {
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP@0.5",
    "metrics/mAP50-95(B)": "mAP@0.5:0.95",
}


def log_metrics(writer, metrics, split, step):
    for raw_key, value in metrics.items():
        if raw_key in BOX_METRICS:
            writer.add_scalar(f"{split}/{BOX_METRICS[raw_key]}", float(value), step)
        elif raw_key.endswith("_loss"):
            prefix, name = raw_key.split("/", 1)
            writer.add_scalar(f"{prefix}/loss/{name}", float(value), step)


def epoch_logger(writer: SummaryWriter):
    last_epoch = 0

    def on_epoch(trainer):
        nonlocal last_epoch
        step = trainer.epoch + 1
        if step <= last_epoch:  # Ultralytics calls this again for final best-checkpoint evaluation.
            return
        last_epoch = step
        losses = trainer.label_loss_items(trainer.tloss, prefix="train")
        log_metrics(writer, {**losses, **trainer.metrics}, "val", step)
        writer.flush()

    return on_epoch


def log_image(writer: SummaryWriter, tag: str, path: Path, step: int):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((1280, 1024))
        writer.add_image(tag, np.array(image), step, dataformats="HWC")

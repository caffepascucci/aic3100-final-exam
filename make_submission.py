from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment import (
    DigitDataset,
    get_device,
    load_test_data,
    load_train_data,
    make_loader,
    make_optimizer,
    make_scheduler,
    predict,
    set_seed,
    train_one_epoch,
)
from model import build_model


def load_best_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as file:
        return json.load(file)


def train_on_full_data(
    config: dict[str, Any],
    train_pixels: np.ndarray,
    train_labels: np.ndarray,
    device: torch.device,
    num_workers: int,
) -> nn.Module:
    set_seed(int(config.get("seed", 42)))
    batch_size = int(config.get("batch_size", 128))
    dataset = DigitDataset(train_pixels, train_labels, augment=bool(config.get("augment", False)))
    loader = make_loader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=int(config.get("seed", 42)),
        device=device,
        num_workers=num_workers,
    )

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)

    epochs = int(config.get("epochs", 5))
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loader, criterion, optimizer, device)
        if scheduler is not None:
            scheduler.step()
        print(f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.5f}")

    return model


def make_submission(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.best_config) if args.best_config else output_dir / "best_config.json"

    config = load_best_config(config_path)
    if args.epochs is not None:
        config["epochs"] = int(args.epochs)

    device = get_device()
    num_workers = args.num_workers
    if num_workers is None:
        num_workers = 2 if device.type == "cuda" else 0

    print(f"Device: {device}")
    print(f"Using config: {config.get('name', 'best_config')}")

    train_pixels, train_labels = load_train_data(args.data_dir)
    test_pixels = load_test_data(args.data_dir)

    model = train_on_full_data(config, train_pixels, train_labels, device, int(num_workers))

    test_dataset = DigitDataset(test_pixels, labels=None, augment=False)
    test_loader = make_loader(
        test_dataset,
        batch_size=int(config.get("batch_size", 128)) * 2,
        shuffle=False,
        seed=int(config.get("seed", 42)),
        device=device,
        num_workers=int(num_workers),
    )
    predictions = predict(model, test_loader, device).astype(int)

    submission = pd.DataFrame(
        {
            "ImageId": np.arange(1, len(predictions) + 1),
            "Label": predictions,
        }
    )
    submission.to_csv(output_dir / "submission.csv", index=False)
    print(f"Saved {output_dir / 'submission.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train best config on full train.csv and create submission.csv.")
    parser.add_argument("--data-dir", default="data", help="Directory containing train.csv and test.csv.")
    parser.add_argument("--output-dir", default=".", help="Directory containing best_config.json and output submission.csv.")
    parser.add_argument("--best-config", default=None, help="Path to best_config.json. Default: output-dir/best_config.json.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for final training.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers. Default: 2 on CUDA, else 0.")
    return parser.parse_args()


if __name__ == "__main__":
    make_submission(parse_args())

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from model import build_model, count_parameters

try:
    from torchvision import transforms
except Exception:  # pragma: no cover - only used when torchvision is unavailable.
    transforms = None


PIXEL_COLUMNS = [f"pixel{i}" for i in range(784)]
DEFAULT_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "compact_cnn_no_aug",
        "seed": 42,
        "epochs": 5,
        "batch_size": 128,
        "lr": 1e-3,
        "optimizer": "adamw",
        "weight_decay": 1e-4,
        "channels": [32, 64],
        "dropout": 0.15,
        "fc_units": 128,
        "pool_size": 4,
        "augment": False,
        "scheduler": "cosine",
    },
    {
        "name": "compact_cnn_aug",
        "seed": 42,
        "epochs": 8,
        "batch_size": 128,
        "lr": 8e-4,
        "optimizer": "adamw",
        "weight_decay": 1e-4,
        "channels": [32, 64],
        "dropout": 0.25,
        "fc_units": 128,
        "pool_size": 4,
        "augment": True,
        "scheduler": "cosine",
    },
    {
        "name": "wide_cnn_aug",
        "seed": 42,
        "epochs": 8,
        "batch_size": 128,
        "lr": 7e-4,
        "optimizer": "adamw",
        "weight_decay": 2e-4,
        "channels": [48, 96],
        "dropout": 0.25,
        "fc_units": 192,
        "pool_size": 4,
        "augment": True,
        "scheduler": "cosine",
    },
    {
        "name": "deep_cnn_aug",
        "seed": 42,
        "epochs": 10,
        "batch_size": 128,
        "lr": 6e-4,
        "optimizer": "adamw",
        "weight_decay": 2e-4,
        "channels": [32, 64, 128],
        "dropout": 0.25,
        "fc_units": 256,
        "pool_size": 3,
        "augment": True,
        "scheduler": "cosine",
    },
]


class DigitDataset(Dataset):
    def __init__(self, pixels: np.ndarray, labels: np.ndarray | None = None, augment: bool = False) -> None:
        self.images = pixels.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0
        self.labels = labels.astype(np.int64) if labels is not None else None
        self.augment = augment

        if augment:
            if transforms is None:
                raise ImportError("torchvision is required when config['augment'] is True.")
            self.augment_transform = transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
                shear=5,
            )
        else:
            self.augment_transform = None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        image = torch.from_numpy(self.images[index])
        if self.augment_transform is not None:
            image = self.augment_transform(image)
        image = (image - 0.1307) / 0.3081

        if self.labels is None:
            return image
        return image, torch.tensor(self.labels[index], dtype=torch.long)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_columns(frame: pd.DataFrame, require_label: bool) -> None:
    missing_pixels = [column for column in PIXEL_COLUMNS if column not in frame.columns]
    if missing_pixels:
        preview = ", ".join(missing_pixels[:5])
        raise ValueError(f"Missing pixel columns: {preview}")
    if require_label and "label" not in frame.columns:
        raise ValueError("train.csv must contain a label column.")


def load_train_data(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    train_path = Path(data_dir) / "train.csv"
    frame = pd.read_csv(train_path)
    validate_columns(frame, require_label=True)
    pixels = frame[PIXEL_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    labels = frame["label"].to_numpy(dtype=np.int64, copy=True)
    return pixels, labels


def load_test_data(data_dir: str | Path) -> np.ndarray:
    test_path = Path(data_dir) / "test.csv"
    frame = pd.read_csv(test_path)
    validate_columns(frame, require_label=False)
    return frame[PIXEL_COLUMNS].to_numpy(dtype=np.float32, copy=True)


def make_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    optimizer_name = str(config.get("optimizer", "adamw")).lower()
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))

    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(config.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def make_scheduler(
    optimizer: torch.optim.Optimizer, config: dict[str, Any]
) -> torch.optim.lr_scheduler.LRScheduler | None:
    scheduler_name = str(config.get("scheduler", "none")).lower()
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config.get("epochs", 5)))
    if scheduler_name in {"none", ""}:
        return None
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator if shuffle else None,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    seen = 0
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        seen += batch_size

    return running_loss / max(seen, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    seen = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (predictions == labels).sum().item()
        seen += batch_size

    return {
        "val_loss": running_loss / max(seen, 1),
        "val_accuracy": correct / max(seen, 1),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    for images in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def run_single_experiment(
    config: dict[str, Any],
    train_pixels: np.ndarray,
    train_labels: np.ndarray,
    val_pixels: np.ndarray,
    val_labels: np.ndarray,
    device: torch.device,
    num_workers: int,
) -> dict[str, Any]:
    set_seed(int(config.get("seed", 42)))

    batch_size = int(config.get("batch_size", 128))
    train_dataset = DigitDataset(train_pixels, train_labels, augment=bool(config.get("augment", False)))
    val_dataset = DigitDataset(val_pixels, val_labels, augment=False)
    train_loader = make_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=int(config.get("seed", 42)),
        device=device,
        num_workers=num_workers,
    )
    val_loader = make_loader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        seed=int(config.get("seed", 42)),
        device=device,
        num_workers=num_workers,
    )

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config)

    best_metrics = {"val_loss": float("inf"), "val_accuracy": 0.0}
    last_train_loss = float("inf")
    epochs = int(config.get("epochs", 5))

    progress = tqdm(range(1, epochs + 1), desc=str(config["name"]), leave=False)
    for _epoch in progress:
        last_train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        metrics = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        if metrics["val_accuracy"] > best_metrics["val_accuracy"]:
            best_metrics = metrics
        progress.set_postfix(
            train_loss=f"{last_train_loss:.4f}",
            val_loss=f"{metrics['val_loss']:.4f}",
            val_acc=f"{metrics['val_accuracy']:.4f}",
        )

    return {
        **config,
        "train_loss": last_train_loss,
        "val_loss": best_metrics["val_loss"],
        "val_accuracy": best_metrics["val_accuracy"],
        "parameter_count": count_parameters(model),
    }


def prepare_result_row(result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, value in result.items():
        if isinstance(value, (list, tuple, dict)):
            row[key] = json.dumps(value)
        else:
            row[key] = value
    return row


def run_experiments(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    num_workers = args.num_workers
    if num_workers is None:
        num_workers = 2 if device.type == "cuda" else 0

    train_pixels, train_labels = load_train_data(args.data_dir)
    split_seed = int(args.split_seed)
    train_x, val_x, train_y, val_y = train_test_split(
        train_pixels,
        train_labels,
        test_size=float(args.validation_size),
        random_state=split_seed,
        stratify=train_labels,
    )

    configs = DEFAULT_CONFIGS
    if args.max_configs is not None:
        configs = configs[: int(args.max_configs)]

    print(f"Device: {device}")
    print(f"Train rows: {len(train_x)}, validation rows: {len(val_x)}")
    print(f"Running {len(configs)} configs")

    results: list[dict[str, Any]] = []
    for config in configs:
        print(f"\nRunning config: {config['name']}")
        result = run_single_experiment(config, train_x, train_y, val_x, val_y, device, int(num_workers))
        results.append(result)
        results_frame = pd.DataFrame(prepare_result_row(row) for row in results)
        results_frame.to_csv(output_dir / "experiment_results.csv", index=False)
        print(f"Validation accuracy: {result['val_accuracy']:.5f}")

    best_result = max(results, key=lambda row: row["val_accuracy"])
    best_config = {key: value for key, value in best_result.items() if key not in {"train_loss", "val_loss", "parameter_count"}}
    best_config["best_val_loss"] = best_result["val_loss"]

    with (output_dir / "best_config.json").open("w", encoding="utf-8") as file:
        json.dump(best_config, file, indent=2)

    print("\nSaved experiment_results.csv")
    print(f"Best config: {best_config['name']} ({best_config['val_accuracy']:.5f})")
    print("Saved best_config.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CNN experiments for Kaggle digit classification.")
    parser.add_argument("--data-dir", default="data", help="Directory containing train.csv and test.csv.")
    parser.add_argument("--output-dir", default=".", help="Directory for experiment_results.csv and best_config.json.")
    parser.add_argument("--validation-size", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--split-seed", type=int, default=42, help="Random seed for train/validation split.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers. Default: 2 on CUDA, else 0.")
    parser.add_argument("--max-configs", type=int, default=None, help="Run only the first N configs for quick tests.")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args())

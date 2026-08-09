"""
Train and evaluate the Edge-Aware Dual-Path Network.

Expected dataset structure:

dataset/
├── train/
│   ├── class_0/
│   └── class_1/
└── test/
    ├── class_0/
    └── class_1/

Folder names can be changed; torchvision ImageFolder assigns labels
alphabetically. Exactly two classes are expected.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import EdgeAwareDualPathNet, FocalLoss, count_parameters


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edge-Aware Dual-Path medical image classification"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-lr", type=float, default=5e-5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("best_model.pth")
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not initialize the partial ResNet50 branch with ImageNet weights.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomResizedCrop(
                image_size, scale=(0.7, 1.0)
            ),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.2, 0.2),
                shear=15,
            ),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.2,
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)], p=0.3
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.6, scale=(0.02, 0.25)
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def make_loaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    val_ratio: float,
    num_workers: int,
    seed: int,
):
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            "Expected data/train and data/test directories."
        )

    train_transform, eval_transform = build_transforms(image_size)

    train_base = datasets.ImageFolder(train_dir)
    if len(train_base.classes) != 2:
        raise ValueError(
            f"Expected exactly 2 classes, found {train_base.classes}"
        )

    indices = np.arange(len(train_base))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_size = max(1, int(round(len(indices) * val_ratio)))
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()

    train_dataset = datasets.ImageFolder(
        train_dir, transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        train_dir, transform=eval_transform
    )
    test_dataset = datasets.ImageFolder(
        test_dir, transform=eval_transform
    )

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError(
            "Train and test class folders do not match."
        )

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes,
    )


def warmup_lr(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    max_lr: float,
    epoch: int,
    batch_idx: int,
    num_batches: int,
    warmup_epochs: int,
) -> float:
    if epoch >= warmup_epochs:
        return optimizer.param_groups[0]["lr"]

    progress = (
        epoch * num_batches + batch_idx + 1
    ) / max(1, warmup_epochs * num_batches)
    lr = base_lr + (max_lr - base_lr) * progress

    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()

    return total_loss / max(1, len(loader)), correct / max(1, total)


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
):
    criterion = FocalLoss(alpha=0.6, gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            warmup_lr(
                optimizer,
                args.warmup_lr,
                args.lr,
                epoch,
                batch_idx,
                len(train_loader),
                args.warmup_epochs,
            )

            logits = model(images)
            loss = criterion(logits, labels)
            (loss / args.accum_steps).backward()

            should_step = (
                (batch_idx + 1) % args.accum_steps == 0
                or (batch_idx + 1) == len(train_loader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total += labels.numel()

        val_loss, val_accuracy = validate(
            model, val_loader, criterion, device
        )
        scheduler.step(val_loss)

        train_accuracy = correct / max(1, total)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={running_loss / max(1, len(train_loader)):.4f} | "
            f"train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_accuracy:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, args.output)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    class_names: list[str],
):
    model.eval()
    labels_all = []
    probs_all = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probabilities = F.softmax(logits, dim=1)[:, 1]

            labels_all.extend(labels.numpy().tolist())
            probs_all.extend(probabilities.cpu().numpy().tolist())

    y_true = np.asarray(labels_all)
    y_prob = np.asarray(probs_all)
    y_pred = (y_prob >= threshold).astype(np.int64)

    accuracy = float((y_pred == y_true).mean())
    auc = roc_auc_score(y_true, y_prob)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred)

    print("\nTest results")
    print(f"Classes: {class_names}")
    print(f"Decision threshold: {threshold:.2f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"AUC      : {auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion matrix:")
    print(matrix)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, class_names = make_loaders(
        data_dir=args.data,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    print(f"Classes: {class_names}")

    model = EdgeAwareDualPathNet(
        num_classes=2,
        in_channels=3,
        pretrained=not args.no_pretrained,
    ).to(device)

    print(
        f"Trainable architecture parameters: "
        f"{count_parameters(model) / 1e6:.3f} M"
    )

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        args=args,
    )

    evaluate(
        model=model,
        loader=test_loader,
        device=device,
        threshold=args.threshold,
        class_names=class_names,
    )


if __name__ == "__main__":
    main()

"""Train and evaluate the FlatLab Manipulation Strategy Generator."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .dataset import PointCloudDataset
    from .evaluation import evaluate
    from .loss_functions import classification_loss, contrastive_nt_xent
    from .model import SimplePointNet
except ImportError:  # Support ``python train.py`` from this directory.
    from dataset import PointCloudDataset
    from evaluation import evaluate
    from loss_functions import classification_loss, contrastive_nt_xent
    from model import SimplePointNet

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "FlatLab" / "Data_op_PointCloud_Obj",
    )
    parser.add_argument("--train-dir", default="train")
    parser.add_argument("--test-seen-dir", default="test_seen")
    parser.add_argument("--test-unseen-dir", default="test_unseen")
    parser.add_argument(
        "--classes", nargs="+", default=["Strategy_A", "Strategy_B", "Strategy_C"]
    )
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--contrast-temp", type=float, default=0.3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "manipulation_strategy_generator",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def write_misclassified(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for filename, truth, prediction in records:
            stream.write(f"{filename}\ttrue={truth}\tpred={prediction}\n")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_set = PointCloudDataset(
        str(args.data_root / args.train_dir), args.classes, args.num_points, True
    )
    test_seen_set = PointCloudDataset(
        str(args.data_root / args.test_seen_dir), args.classes, args.num_points, False
    )
    test_unseen_set = PointCloudDataset(
        str(args.data_root / args.test_unseen_dir), args.classes, args.num_points, False
    )
    if min(len(train_set), len(test_seen_set), len(test_unseen_set)) == 0:
        raise RuntimeError(
            f"Expected non-empty train/test_seen/test_unseen splits under {args.data_root}"
        )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    test_seen_loader = DataLoader(
        test_seen_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_unseen_loader = DataLoader(
        test_unseen_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model = SimplePointNet(num_classes=len(args.classes)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    best_seen_accuracy = 0.0
    best_unseen_accuracy = 0.0
    log_path = args.output_dir / "log.txt"

    with log_path.open("a", encoding="utf-8") as log:
        log.write(
            f"\n--- New run: seed={args.seed}, num_points={args.num_points}, "
            f"batch_size={args.batch_size}, contrast_weight={args.contrast_weight}, "
            f"contrast_temp={args.contrast_temp} ---\n"
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = ce_total = contrastive_total = 0.0
            steps = 0
            for points, labels, _, object_ids in tqdm(
                train_loader, desc=f"Epoch {epoch}/{args.epochs}"
            ):
                points, labels = points.to(device), labels.to(device)
                optimizer.zero_grad()
                logits, features = model(points, return_feat=True)
                ce_loss = classification_loss(logits, labels)
                contrastive_loss = contrastive_nt_xent(
                    features,
                    labels,
                    [str(value) for value in object_ids],
                    temperature=args.contrast_temp,
                )
                loss = ce_loss + args.contrast_weight * contrastive_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                ce_total += ce_loss.item()
                contrastive_total += contrastive_loss.item()
                steps += 1
            scheduler.step()

            train_accuracy, _, _ = evaluate(model, train_loader, device)
            seen_accuracy, seen_per_class, seen_errors = evaluate(
                model, test_seen_loader, device
            )
            unseen_accuracy, unseen_per_class, unseen_errors = evaluate(
                model, test_unseen_loader, device
            )
            write_misclassified(
                args.output_dir / f"misclassified_test_seen_epoch{epoch}.txt",
                seen_errors,
            )
            write_misclassified(
                args.output_dir / f"misclassified_test_unseen_epoch{epoch}.txt",
                unseen_errors,
            )
            if seen_accuracy > best_seen_accuracy:
                best_seen_accuracy = seen_accuracy
                torch.save(
                    model.state_dict(), args.output_dir / "best_model_test_seen.pth"
                )
                write_misclassified(
                    args.output_dir / "best_misclassified_test_seen.txt", seen_errors
                )
            if unseen_accuracy > best_unseen_accuracy:
                best_unseen_accuracy = unseen_accuracy
                torch.save(
                    model.state_dict(), args.output_dir / "best_model_test_unseen.pth"
                )
                write_misclassified(
                    args.output_dir / "best_misclassified_test_unseen.txt",
                    unseen_errors,
                )
            line = (
                f"Epoch {epoch}: train_ce={ce_total / max(1, steps):.6f} | "
                f"train_contrastive={contrastive_total / max(1, steps):.6f} | "
                f"train_total={total_loss / max(1, steps):.6f} | "
                f"train_acc={train_accuracy:.4f} | test_seen_acc={seen_accuracy:.4f} | "
                f"test_unseen_acc={unseen_accuracy:.4f} | "
                f"best_seen_acc={best_seen_accuracy:.4f} | "
                f"best_unseen_acc={best_unseen_accuracy:.4f}\n"
            )
            print(line.strip())
            log.write(line)
            log.write(f"  test_seen_per_class: {seen_per_class}\n")
            log.write(f"  test_unseen_per_class: {unseen_per_class}\n")
            log.flush()


if __name__ == "__main__":
    main()

"""Train and visualize the FlatLab Robot Action Execution Module."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .models import PointNet2Reg
    from .utils import (
        PoseDataset,
        denormalize_position,
        normalize_quat_tensor,
        quaternion_geodesic_distance,
    )
    from .utils.vis_utils import save_pred_txt, save_prediction_ply
except ImportError:  # Support ``python train.py`` from this directory.
    from models import PointNet2Reg
    from utils import (
        PoseDataset,
        denormalize_position,
        normalize_quat_tensor,
        quaternion_geodesic_distance,
    )
    from utils.vis_utils import save_pred_txt, save_prediction_ply

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "Data" / "StrategyA_V2",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--position-weight", type=float, default=10.0)
    parser.add_argument("--rotation-weight", type=float, default=0.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "robot_action_execution_module",
    )
    parser.add_argument(
        "--skip-prediction-export",
        action="store_true",
        help="Skip the original post-training PLY/TXT prediction export.",
    )
    return parser.parse_args()


def pose_loss(prediction, target, position_weight, rotation_weight):
    position_pred, position_gt, quaternion_pred, quaternion_gt = [], [], [], []
    for base in (0, 7, 14, 21):
        position_pred.append(prediction[:, base : base + 3])
        position_gt.append(target[:, base : base + 3])
        quaternion_pred.append(prediction[:, base + 3 : base + 7])
        quaternion_gt.append(target[:, base + 3 : base + 7])
    position = torch.mean((torch.cat(position_pred) - torch.cat(position_gt)) ** 2)
    quaternion_pred = normalize_quat_tensor(torch.cat(quaternion_pred))
    quaternion_gt = normalize_quat_tensor(torch.cat(quaternion_gt))
    rotation = torch.mean(
        quaternion_geodesic_distance(quaternion_pred, quaternion_gt) ** 2
    )
    return position_weight * position + rotation_weight * rotation, position, rotation


def export_predictions(model, loader, device, split_name: str) -> None:
    print(f"\n==== Predicting {split_name} ====")
    model.eval()
    with torch.no_grad():
        for points, _, point_paths, transform in loader:
            prediction = model(points.to(device))[0].cpu().numpy()
            transform0 = {
                "center": transform["center"][0].cpu().numpy(),
                "scale": transform["scale"][0].cpu().numpy(),
            }
            for base in (0, 7, 14, 21):
                prediction[base : base + 3] = denormalize_position(
                    prediction[base : base + 3], transform0
                )
            record_dir = os.path.dirname(point_paths[0])
            save_prediction_ply(
                prediction,
                os.path.join(record_dir, "pos_predict.ply"),
                point_paths[0],
            )
            save_pred_txt(prediction, record_dir)
    print(f"Done: {split_name}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_set = PoseDataset(str(args.data_root), "train", args.num_points)
    test_seen_set = PoseDataset(str(args.data_root), "test_seen", args.num_points)
    test_unseen_set = PoseDataset(str(args.data_root), "test_unseen", args.num_points)
    if min(len(train_set), len(test_seen_set), len(test_unseen_set)) == 0:
        raise RuntimeError(
            f"Expected non-empty train/test_seen/test_unseen splits under {args.data_root}"
        )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    test_seen_loader = DataLoader(test_seen_set, batch_size=1, shuffle=False)
    test_unseen_loader = DataLoader(test_unseen_set, batch_size=1, shuffle=False)
    device = torch.device(
        args.device
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    model = PointNet2Reg().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for points, target, _, _ in tqdm(
            train_loader, desc=f"Epoch {epoch}/{args.epochs}"
        ):
            prediction = model(points.to(device))
            loss, position_loss, rotation_loss = pose_loss(
                prediction,
                target.to(device),
                args.position_weight,
                args.rotation_weight,
            )
            optimizer.zero_grad()
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        if steps == 0:
            raise RuntimeError("No valid training batch was processed")
        print(
            f"[Epoch {epoch}] Train Loss = {total_loss / steps:.6f} "
            f"(pos_loss={position_loss.item():.6f}, "
            f"rot_loss={rotation_loss.item():.6f})"
        )

    checkpoint = args.output_dir / f"{args.data_root.name}.pth"
    torch.save(model.state_dict(), checkpoint)
    print(f"Model saved to {checkpoint}")

    if not args.skip_prediction_export:
        export_predictions(
            model, DataLoader(train_set, batch_size=1, shuffle=False), device, "train"
        )
        export_predictions(model, test_seen_loader, device, "test_seen")
        export_predictions(model, test_unseen_loader, device, "test_unseen")


if __name__ == "__main__":
    main()

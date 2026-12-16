"""Dataset utilities for point-cloud-to-pose regression."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from plyfile import PlyData
from torch.utils.data import Dataset

from .geom_utils import canonicalize


def load_pose_json(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    left = np.asarray(data["ee_pose_L"], dtype=np.float32)
    right = np.asarray(data["ee_pose_R"], dtype=np.float32)
    return np.concatenate([left, right])


def load_ply_xyz(path: str, num_points: int = 8192) -> np.ndarray:
    """Load and randomly sample the original XYZRGB representation."""
    vertex = PlyData.read(path)["vertex"]
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32)
    if {"red", "green", "blue"}.issubset(vertex.data.dtype.names):
        rgb = (
            np.column_stack((vertex["red"], vertex["green"], vertex["blue"])).astype(
                np.float32
            )
            / 255.0
        )
    else:
        rgb = np.zeros_like(xyz)
    points = np.concatenate((xyz, rgb), axis=1)
    if len(points) == 0:
        raise ValueError(f"Empty point cloud: {path}")
    indices = np.random.choice(
        len(points), num_points, replace=len(points) < num_points
    )
    return points[indices]


class PoseDataset(Dataset):
    """Faithful modularization of the original staged-pose dataset."""

    def __init__(self, root: str, split: str = "train", num_points: int = 8192):
        self.num_points = num_points
        self.samples: list[tuple[str, str, str]] = []
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            return
        for object_name in sorted(os.listdir(split_dir)):
            object_dir = os.path.join(split_dir, object_name)
            if not os.path.isdir(object_dir):
                continue
            for record_name in sorted(os.listdir(object_dir)):
                record_dir = os.path.join(object_dir, record_name)
                if not os.path.isdir(record_dir):
                    continue
                sample = (
                    os.path.join(record_dir, "initial_env.ply"),
                    os.path.join(record_dir, "start_pos.txt"),
                    os.path.join(record_dir, "end_pos.txt"),
                )
                if all(os.path.isfile(path) for path in sample):
                    self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        point_path, start_path, end_path = self.samples[index]
        points = load_ply_xyz(point_path, self.num_points)
        normalized, transform = canonicalize(points[:, :3])
        points[:, :3] = normalized
        target = np.concatenate(
            [load_pose_json(start_path), load_pose_json(end_path)]
        ).astype(np.float32)
        for base in (0, 7, 14, 21):
            target[base : base + 3] = (
                target[base : base + 3] - transform["center"]
            ) / transform["scale"]
        return (
            torch.from_numpy(points.astype(np.float32)),
            torch.from_numpy(target),
            point_path,
            transform,
        )

"""Point-cloud dataset used by the Manipulation Strategy Generator."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .utils import (
        augment_point_cloud,
        extract_object_id,
        pad_points_deterministic,
        read_ply_xyz,
        sample_or_pad_points,
    )
except ImportError:  # Support ``python train.py`` from this directory.
    from utils import (
        augment_point_cloud,
        extract_object_id,
        pad_points_deterministic,
        read_ply_xyz,
        sample_or_pad_points,
    )


class PointCloudDataset(Dataset):
    """Faithful modularization of the original point-cloud dataset."""

    def __init__(
        self,
        root: str,
        classes: list[str],
        num_points: int = 1024,
        augmentation: bool = False,
    ) -> None:
        self.root = root
        self.classes = classes
        self.num_points = num_points
        self.augmentation = augmentation
        self.samples: list[tuple[str, int]] = []
        for label, class_name in enumerate(classes):
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                continue
            self.samples.extend(
                (path, label) for path in glob.glob(os.path.join(class_dir, "*.ply"))
            )
        self.samples.sort()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        points = read_ply_xyz(path)
        points = points - np.mean(points, axis=0, keepdims=True)
        if self.augmentation:
            points = augment_point_cloud(points)
            points = sample_or_pad_points(points, self.num_points)
        else:
            points = pad_points_deterministic(points, self.num_points)
        points = points.T.astype(np.float32)
        object_id = extract_object_id(path)
        if object_id is None:
            object_id = f"__UNKNOWN__{index}"
        return torch.from_numpy(points), int(label), path, object_id

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplePointNet(nn.Module):
    """
    Simplified PointNet for point cloud classification
    Input: (B, 3, N) - Batch x Channel x Number of Points
    Output: (B, num_classes) - Classification logits
    Optional output: Global feature embedding (B, 256)
    """

    def __init__(self, num_classes: int = 3):
        super(SimplePointNet, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=3, out_channels=64, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=1)
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc1 = nn.Linear(256, 128)
        self.bnfc1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, num_classes)

        # Activation function
        self.relu = nn.ReLU()

    def forward(
        self, x: torch.Tensor, return_feat: bool = False
    ) -> torch.Tensor | tuple:

        # Extract local point features
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))

        global_feat = torch.max(x, dim=2)[0]

        # Classification head
        x = self.relu(self.bnfc1(self.fc1(global_feat)))
        logits = self.fc2(x)

        # Return logits only or logits + global feature
        if return_feat:
            return logits, global_feat
        return logits

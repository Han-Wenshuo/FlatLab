#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss functions for point cloud classification with contrastive learning
- NT-Xent contrastive loss (for inter-object contrast)
- CrossEntropyLoss (for classification)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def contrastive_nt_xent(
    feats: torch.Tensor,
    labels: torch.Tensor,
    obj_ids: list,
    temperature: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:

    device = feats.device
    batch_size = feats.shape[0]

    if batch_size <= 1:
        return torch.tensor(0.0, device=device)

    feats_norm = F.normalize(feats, p=2, dim=1)

    sim_matrix = torch.matmul(feats_norm, feats_norm.t()) / temperature

    # Reshape labels for easy comparison
    labels = labels.view(-1)

    pos_mask = torch.zeros((batch_size, batch_size), dtype=torch.bool, device=device)
    for i in range(batch_size):
        for j in range(batch_size):
            if i == j:
                continue
            same_class = labels[i].item() == labels[j].item()
            different_obj = obj_ids[i] != obj_ids[j]
            if same_class and different_obj:
                pos_mask[i, j] = True

    total_loss = torch.tensor(0.0, device=device)
    valid_count = 0

    for i in range(batch_size):
        pos_indices = pos_mask[i]
        # Skip if no positive pairs for current sample
        if pos_indices.sum() == 0:
            continue
        valid_count += 1

        # Get similarity scores for current sample, mask out self
        self_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        self_mask[i] = False
        sim_i = sim_matrix[i][self_mask]
        pos_sim_i = sim_matrix[i][pos_indices]

        # Compute exponential of similarity scores
        exp_sim = torch.exp(sim_i)
        exp_pos_sim = torch.exp(pos_sim_i).sum()

        # NT-Xent loss for single sample
        sample_loss = -torch.log((exp_pos_sim + eps) / (exp_sim.sum() + eps))
        total_loss += sample_loss

    if valid_count == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / valid_count


classification_loss = nn.CrossEntropyLoss()

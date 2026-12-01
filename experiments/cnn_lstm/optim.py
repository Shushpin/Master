from __future__ import annotations

from typing import Any

import torch


def build_optimizer(model, training_config: dict[str, Any]):
    """Create AdamW groups for trainable backbone parameters and the LSTM/head."""
    backbone = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith("backbone.") and parameter.requires_grad
    ]
    head = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    if not head:
        raise ValueError("the LSTM/classification head has no trainable parameters")

    common_decay = float(training_config["weight_decay"])
    head_lr = float(training_config["learning_rate"])
    groups = []
    if backbone:
        backbone_lr = float(training_config["backbone_learning_rate"])
        groups.append({
            "params": backbone,
            "lr": backbone_lr,
            "weight_decay": common_decay,
            "group_name": "backbone",
        })
    else:
        backbone_lr = None
    groups.append({
        "params": head,
        "lr": head_lr,
        "weight_decay": common_decay,
        "group_name": "lstm_head",
    })
    optimizer = torch.optim.AdamW(groups)
    metadata = [
        {
            "name": group["group_name"],
            "learning_rate": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            "trainable_parameter_count": sum(parameter.numel() for parameter in group["params"]),
            "parameter_tensor_count": len(group["params"]),
        }
        for group in optimizer.param_groups
    ]
    return optimizer, metadata

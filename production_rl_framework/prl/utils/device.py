from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/utils/device.py`."""

import torch


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)

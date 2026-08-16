from __future__ import annotations

from typing import Any
from torch.utils.data import RandomSampler, Sampler


def build_sampler(dataset, config: dict[str, Any] | None = None) -> Sampler:
    """Build a default data sampler."""
    return RandomSampler(dataset)

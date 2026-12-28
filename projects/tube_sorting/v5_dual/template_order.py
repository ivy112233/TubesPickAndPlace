"""Reproduce the training runtime's short float64 argsort including equal scores."""
from __future__ import annotations

import numpy as np


def template_order(values: np.ndarray) -> np.ndarray:
    """Bitonic merges for the six fixed template banks (12 to 24 elements).

    Weights saturate at one. The NumPy 1.x quicksort and the training
    NumPy 2.x SIMD sort choose different subsets of these ties for the
    seven-point median. Exchange only on strict inequality, lane by lane.
    """
    n = len(values)
    size = 1 << (n - 1).bit_length()
    keys = values.tolist() + [float("inf")] * (size - n)
    indices = list(range(size))
    for power in range(1, size.bit_length()):
        for level in range(power - 1, -1, -1):
            mask = (1 << power) - 1 if level == power - 1 else 1 << level
            for i in range(size):
                j = i ^ mask
                if i < j and keys[indices[j]] < keys[indices[i]]:
                    indices[i], indices[j] = indices[j], indices[i]
    return np.array(indices[:n])

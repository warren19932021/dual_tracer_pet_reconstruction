"""VOI-based quantitative evaluation utilities."""

from __future__ import annotations

import numpy as np
from config import CFG


def trimmed_mean_in_mask(image: np.ndarray, mask: np.ndarray, low: float = 1.0, high: float = 99.0) -> float:
    """Compute a 1--99 percentile trimmed mean within a VOI mask.

    This follows the idea used in the paper: because reconstructed images can
    contain noisy outlier voxels, the lowest 1% and highest 1% of voxel values
    inside the VOI are removed before calculating the mean intensity.
    """
    values = np.asarray(image[mask], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    p_low, p_high = np.percentile(values, [low, high])
    trimmed = values[(values >= p_low) & (values <= p_high)]
    if trimmed.size == 0:
        return float(values.mean())
    return float(trimmed.mean())


def collect_voi_means(image_dict: dict, mask: np.ndarray, low: float = 1.0, high: float = 99.0) -> dict:
    """Compute trimmed VOI means for a dictionary of iteration images."""
    return {it: trimmed_mean_in_mask(img, mask, low=low, high=high) for it, img in image_dict.items()}


def residual_percentage(beta_dt_dict: dict, gamma_reference_image: np.ndarray, gamma_only_mask: np.ndarray) -> dict:
    """Compute residual beta intensity in a gamma-only region as a percentage.

    The numerator is the reconstructed beta image intensity inside a region
    that should contain only 44Sc. The denominator is the reference 44Sc
    intensity in that same region.
    """
    denom = trimmed_mean_in_mask(gamma_reference_image, gamma_only_mask)
    denom = max(denom, CFG.eps)
    return {
        it: 100.0 * trimmed_mean_in_mask(img, gamma_only_mask) / denom
        for it, img in beta_dt_dict.items()
    }

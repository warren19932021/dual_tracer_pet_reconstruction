"""Geometry and true activity maps for the 2D scenario-1-like phantom."""

from __future__ import annotations

import numpy as np
from config import CFG


def make_grid(cfg=CFG):
    """Create a square 2D reconstruction grid.

    Returns
    -------
    X, Y : np.ndarray
        Meshgrid arrays of shape (N, N).
    """
    axis = np.linspace(cfg.x_min, cfg.x_max, cfg.N)
    X, Y = np.meshgrid(axis, axis, indexing="xy")
    return X, Y


def make_masks(cfg=CFG):
    """Create object and source masks.

    The masks mimic scenario 1 in the paper:
    - a large water-equivalent ellipsoidal object;
    - a 44Sc source disk;
    - an inner disk containing both 18F and 44Sc;
    - an outer ring containing only 44Sc.
    """
    X, Y = make_grid(cfg)
    rho_obj = np.sqrt((X / cfg.a_obj) ** 2 + (Y / cfg.b_obj) ** 2)
    r = np.sqrt(X**2 + Y**2)

    object_mask = rho_obj <= 1.0
    gamma_mask = r <= cfg.R_gamma
    inner_mask = r <= cfg.R_inner
    gamma_only_mask = gamma_mask & (~inner_mask)

    return {
        "X": X,
        "Y": Y,
        "rho_obj": rho_obj,
        "r": r,
        "object_mask": object_mask,
        "gamma_mask": gamma_mask,
        "inner_mask": inner_mask,
        "gamma_only_mask": gamma_only_mask,
    }


def make_true_activity(cfg=CFG):
    """Create true 18F-like and 44Sc-like activity images.

    In this toy model, the reported MBq values are treated as region-wise
    image-intensity scales. This preserves the 10^6 intensity scale seen in
    the paper's figures.
    """
    masks = make_masks(cfg)
    lambda_beta_true = cfg.A_beta * masks["inner_mask"].astype(float)
    lambda_gamma_true = cfg.A_gamma * masks["gamma_mask"].astype(float)
    return lambda_beta_true, lambda_gamma_true, masks

"""FOV response and attenuation-corrected ratio maps."""

from __future__ import annotations

import numpy as np
from config import CFG
from geometry import make_masks


def make_ratio_maps(cfg=CFG):
    """Create eta, alpha_gamma, eta_tilde, and eta/eta_tilde maps.

    eta is the FOV-only triple-to-double response map. It is defined on the
    full reconstruction grid as a conditional response: if a 44Sc-like source
    were located at voxel j, eta_j would be its triple-to-double ratio.

    alpha_gamma models the prompt-gamma attenuation factor. It follows the
    water phantom boundary: inside the object it increases from 0.62 at the
    center to 0.90 near the boundary; outside air it is set to 1.
    """
    masks = make_masks(cfg)
    X, Y = masks["X"], masks["Y"]
    rho_obj = masks["rho_obj"]

    # Normalized radius relative to the square FOV corners.
    r = np.sqrt(X**2 + Y**2)
    r_max = np.sqrt(2.0)
    r_fov = np.clip(r / r_max, 0.0, 1.0)

    # FOV-only ratio: center-low, border-high.
    eta = cfg.eta_min + (cfg.eta_max - cfg.eta_min) * (r_fov**2)

    # Prompt-gamma attenuation factor. Outside the object, air attenuation is
    # ignored and the factor is set to 1.
    alpha_gamma = np.ones_like(eta)
    inside = rho_obj <= 1.0
    alpha_gamma[inside] = cfg.alpha_gamma_min + (
        cfg.alpha_gamma_max - cfg.alpha_gamma_min
    ) * rho_obj[inside]

    eta_tilde = eta * alpha_gamma
    correction = eta / eta_tilde

    return eta, alpha_gamma, eta_tilde, correction

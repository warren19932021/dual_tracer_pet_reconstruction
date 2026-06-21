"""Configuration for a simplified 2D dual-tracer PET reconstruction prototype.

The model uses:
- a scenario-1-like activity phantom;
- smooth synthetic triple-to-double ratio maps;
- a PET-ring LOR geometry;
- a Siddon-style sparse system matrix;
- mask-based ML-EM updates on non-zero-sensitivity pixels.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------
    # Image grid
    # ------------------------------------------------------------------
    # The paper reconstructs 128 x 128 x 50 voxels. Here we use one 2D
    # middle-slice-like image with 128 x 128 pixels.
    N: int = 128
    x_min: float = -1.0
    x_max: float = 1.0

    # ------------------------------------------------------------------
    # Scenario-1-like geometry
    # ------------------------------------------------------------------
    # The paper uses an ellipsoidal water cylinder with axes 8 cm and 6 cm.
    # We preserve the 4:3 semi-axis ratio in normalized coordinates.
    a_obj: float = 0.80
    b_obj: float = 0.60

    # The source cylinder radius is 3 cm, and the inner cylinder radius is
    # 2 cm in the paper. We preserve R_inner / R_gamma = 2 / 3.
    R_gamma: float = 0.45
    R_inner: float = 0.30

    # ------------------------------------------------------------------
    # Activity intensity scales
    # ------------------------------------------------------------------
    # The paper reports 2.5 MBq 18F in the inner cylinder and 1.75 MBq 44Sc
    # in the inner/outer source regions. In this 2D model, these values are
    # used as region-wise image-intensity scales rather than strict physical
    # total activity normalized by volume.
    A_beta: float = 2.5e6
    A_gamma: float = 1.75e6

    # ------------------------------------------------------------------
    # FOV-only triple-to-double ratio eta
    # ------------------------------------------------------------------
    # The paper's Figure 6 uses a ratio roughly in the range 0.07--0.12.
    eta_min: float = 0.07
    eta_max: float = 0.12

    # ------------------------------------------------------------------
    # Prompt-gamma attenuation factor alpha_gamma for scenario 1
    # ------------------------------------------------------------------
    # The paper reports that object attenuation multiplies the FOV-only
    # ratio by factors between about 0.62 and 0.90 for scenario 1.
    alpha_gamma_min: float = 0.62
    alpha_gamma_max: float = 0.90

    # ------------------------------------------------------------------
    # PET-ring LOR geometry and Siddon sparse system matrix
    # ------------------------------------------------------------------
    # Detector points are placed on a 2D ring. LORs connect nearly opposite
    # detector points, producing a PET-like coincidence geometry.
    n_detectors: int = 180
    detector_radius: float = 1.35
    max_detector_offset: int = 35

    # Keep only LORs whose detector pair separation is close to 180 degrees.
    # The number of generated LORs is roughly (n_detectors/2) *
    # (2*max_detector_offset + 1).
    # With the default values this is about 6390 LORs, which is lightweight
    # enough for a laptop but still much closer to a PET geometry than a
    # parallel-beam Radon toy projector.

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    n_iterations: int = 500
    save_iterations: tuple = (1, 10, 50, 100, 500)

    # ------------------------------------------------------------------
    # Initialization and sequential reconstruction control
    # ------------------------------------------------------------------
    # MLEM is multiplicative and requires strictly positive initialization.
    # These are uniform initial images; they do not encode source shape or
    # source position.
    reference_initial_value: float = 1.0e5
    gamma_dt_initial_value: float = 1.0e5
    beta_dt_initial_value: float = 1.0e5

    # Sequential reconstruction: first reconstruct the beta-gamma emitter
    # from triple data, then use one selected gamma image as a fixed component
    # in the total-double forward model for reconstructing the pure beta image.
    gamma_fixed_iteration: int = 500

    # Default setting: no Poisson noise. The measured data are exactly equal to
    # their forward-projected expectations.
    add_poisson_noise: bool = False
    random_seed: int = 7

    # Numerical tolerance for sanity checks only.
    # The ML-EM update itself is performed on valid LORs and non-zero-sensitivity
    # pixels, so this is not used as an artificial denominator term.
    numerical_tolerance: float = 1e-12

    # Optional Gaussian smoothing only for visualization. Quantitative VOI
    # values are computed from unsmoothed images.
    smooth_sigma_for_display: float = 1.0


CFG = Config()

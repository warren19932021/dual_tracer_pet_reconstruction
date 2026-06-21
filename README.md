# Dual-Tracer PET Reconstruction Prototype

This repository contains a simplified 2D computational prototype for studying
image reconstruction in simultaneous dual-tracer PET imaging.

The prototype focuses on the reconstruction stage. It assumes that double and
triple coincidence data have already been separated at detector/event level.

## Main idea

The workflow follows the reconstruction logic of dual-tracer PET with a
pure beta-plus emitter and a beta-plus-gamma emitter:

1. Build a scenario-1-like 2D activity phantom.
2. Construct synthetic triple-to-double ratio maps.
3. Build a PET-ring line-of-response geometry.
4. Use a Siddon-style ray-tracing method to form a sparse system matrix.
5. Generate synthetic double and triple projection data.
6. Reconstruct the beta-plus-gamma emitter from triple data.
7. Use the reconstructed beta-plus-gamma image as a fixed contribution.
8. Reconstruct the pure beta-plus image from total double data.

## How to run

```bash
pip install -r requirements.txt
python run_toy_dual_tracer.py
```

The script creates an `outputs/` folder containing generated figures and
diagnostics.

## Main output figures

- `figure4_like_geometry.png`
- `true_activity_maps.png`
- `figure6_like_ratio_maps.png`
- `figure9_like_reconstruction.png`
- `figure10_like_voi_bars.png`
- `figure11_like_convergence.png`

## Reconstruction support

The system matrix is checked before reconstruction:

- LOR rows with zero total response are removed.
- Pixels with zero system sensitivity are fixed to zero.
- ML-EM updates are performed only on pixels with non-zero sensitivity.

This keeps the update equations well-defined on the reconstruction support
without introducing an artificial small denominator into the algorithm.

## Notes

This is a lightweight 2D prototype. It is not a full 3D PET scanner simulation.
It does not model detector crystals, scatter, randoms, full attenuation
correction, or detector-level event classification.

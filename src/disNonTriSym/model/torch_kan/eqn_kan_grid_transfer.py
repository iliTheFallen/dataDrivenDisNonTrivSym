"""
@file eqn_kan_grid_transfer.py
@brief Equation/benchmark-specific baseline definitions for KANDict grid
       transfer.

Future authors may add a new subclass here when a differential-equation
benchmark has a validated fixed-grid baseline.  The generic affine-transfer
calculation belongs to kan_grid_transfer.py; this module contains only the
experiment-specific constants required to instantiate that calculation.

At present, the only registered baseline is the successful intrinsic-symmetry
experiment for the two-dimensional wave equation.  No claim is made that this
baseline is transferable across unrelated differential equations.  Cross-
equation dictionary selection remains a separate future research question.
"""

from __future__ import annotations

from disNonTriSym.model.torch_kan.kan_grid_transfer import KANDictGridTransfer


class WaveEqn2DKANDictGridTransfer(KANDictGridTransfer):
    """
    Affine-equivalent grid transfer for the validated 2D-wave benchmark.

    The baseline uses the KANDict inputs (x, y, t).  The dependent coordinate u
    is intentionally absent because the current linear-PDE affine-in-u symmetry
    representation evaluates its KANDict coefficient functions only on the
    independent variables.

    Successful baseline:
        domain:
            x, y in [-0.04, 0.02]
            t    in [ 0.300, 0.306]

        fixed KANDict core grid:
            [-1.0, 1.0] for every input coordinate

        structured sampling:
            101 x 101 x 11 points, giving delta_i = 6.0e-4 in all three
            coordinates.

        dictionary:
            gridSize=8, splineOrder=3

    @notes These constants describe a benchmark calibration, not a universal
        KANDict prescription for the two-dimensional wave equation.
    """

    BASE_DOMAIN_RANGE = (
        (-0.04, 0.02),
        (-0.04, 0.02),
        (0.300, 0.306)
    )

    BASE_GRID_RANGE = (
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0)
    )

    BASE_SAMPLE_SPACING = (
        6.0e-4,
        6.0e-4,
        6.0e-4
    )

    BASE_GRID_SIZE    = 8
    BASE_SPLINE_ORDER = 3


KAN_GRID_TRANSFER_PRESETS = {
    "waveEqn2D_validated_v1": WaveEqn2DKANDictGridTransfer
}

def getKANDictGridTransferPreset(name: str):
    """
    @brief Select an existing immutable calibration baseline without constructing it.
    @param name Registered calibration preset name.
    @return The grid-transfer class for the selected baseline.
    @throws ValueError If the preset name is not registered.
    @note Selection performs no tensor construction or RNG operations.
    """
    try:
        return KAN_GRID_TRANSFER_PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown KANDict calibration preset: {name}") from exc

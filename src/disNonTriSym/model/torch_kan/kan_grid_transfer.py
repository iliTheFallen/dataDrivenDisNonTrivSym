"""
@file kan_grid_transfer.py
@brief Utilities for transferring a fixed KANDict knot lattice from a known
       baseline domain to a new axis-aligned domain.

A fixed tensor-product B-spline dictionary is sensitive not only to the size of
its grid range, but also to the position of the sampled domain relative to the
knot lattice.  Therefore, when a successful baseline experiment is moved to a
new domain, merely reusing the old grid range or preserving only its total
length is not sufficient.

This module implements the affine-equivalent transfer rule.  For each input
coordinate i, the baseline domain interval

    [a_i, b_i]

is mapped to the new domain interval

    [a'_i, b'_i]

by the unique orientation-preserving affine map

    z'_i = s_i z_i + q_i,

where

    s_i = (b'_i - a'_i) / (b_i - a_i),
    q_i = a'_i - s_i a_i.

The same map is applied to the complete core grid range.  Consequently, the
following dimensionless geometric quantities are preserved exactly:

    rho_i
        Width of the sampled domain measured in knot intervals.

    phi_i
        Phase of the lower domain boundary relative to the knot lattice.

    lambdaLeft_i / lambdaRight_i
        Number of knot intervals between the domain and the left/right ends of
        the finite core grid.

The default gridSize and splineOrder retain the successful baseline values.
Explicit model settings enter the same metadata and transfer calculation.
A new sampling spacing is accepted so that the sampling resolution relative to the transferred knot spacing can be diagnosed.
It is not presently used to redesign the dictionary or silently change the
number of knots.  Such a redesign is a separate model-selection problem.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple


Range     = Tuple[float, float]
RangeList = Tuple[Range, ...]


class KANDictGridTransfer(object):
    """
    Transfer one known fixed KANDict grid geometry to a new domain.

    Equation-specific subclasses must define the class-wide baseline fields:

        BASE_DOMAIN_RANGE
            Physical input-domain interval for each KANDict input coordinate.

        BASE_GRID_RANGE
            Successful KANDict core-grid interval for each input coordinate.

        BASE_SAMPLE_SPACING
            Baseline sampling spacing delta_i for each input coordinate.

        BASE_GRID_SIZE
            Number of uniform core-grid intervals used by FixedBSplineBasis.
            Notice that this is the existing KANDict "gridSize" convention; the
            number of core knots is BASE_GRID_SIZE + 1.

        BASE_SPLINE_ORDER
            B-spline order used by the successful baseline experiment.

    Args:
        domainRange:
            New physical input-domain intervals.  There must be one pair per
            KANDict input coordinate.

        sampleSpacing:
            New sampling spacings delta_i.  They are used only to compare the
            number of sampling intervals per knot interval against the baseline.

    @notes The transfer is axis aligned and orientation preserving.  Rotations,
        shears, and general coordinate mixing require an explicit coordinate
        transformation layer and are intentionally outside this implementation.
    """

    BASE_DOMAIN_RANGE: RangeList           = tuple()
    BASE_GRID_RANGE: RangeList             = tuple()
    BASE_SAMPLE_SPACING: Tuple[float, ...] = tuple()
    BASE_GRID_SIZE: int                    = -1
    BASE_SPLINE_ORDER: int                 = -1

    # Sampling compatibility is only a diagnostic.  Tight tolerances are useful
    # here because the spacings normally come directly from deterministic domain
    # endpoints and sample counts.
    _SAMPLING_REL_TOL = 1.0e-10
    _SAMPLING_ABS_TOL = 1.0e-12

    def __init__(
        self,
        domainRange: Sequence[Sequence[float]],
        sampleSpacing: Sequence[float],
        gridSize: int=None,
        splineOrder: int=None
    ):
        """
        @brief Canonicalize immutable metadata and calculate the affine transfer.
        @param domainRange Target domain intervals in the baseline coordinate order.
        @param sampleSpacing Target spacing used only for compatibility diagnostics.
        @param gridSize Core interval count; None retains the baseline reference.
        @param splineOrder Spline order; None retains the baseline reference.
        @note Uses Python float arithmetic without sampling or RNG operations.
        """
        super().__init__()

        self._baseDomainRange = KANDictGridTransfer._canonicalizeRangeList(
            self.BASE_DOMAIN_RANGE,
            "BASE_DOMAIN_RANGE"
        )
        self._baseGridRange = KANDictGridTransfer._canonicalizeRangeList(
            self.BASE_GRID_RANGE,
            "BASE_GRID_RANGE"
        )
        self._baseSampleSpacing = KANDictGridTransfer._canonicalizeSpacing(
            self.BASE_SAMPLE_SPACING,
            "BASE_SAMPLE_SPACING"
        )

        self._domainRange = KANDictGridTransfer._canonicalizeRangeList(
            domainRange,
            "domainRange"
        )
        self._sampleSpacing = KANDictGridTransfer._canonicalizeSpacing(
            sampleSpacing,
            "sampleSpacing"
        )

        self._gridSize    = int(self.BASE_GRID_SIZE if gridSize is None else gridSize)
        self._splineOrder = int(self.BASE_SPLINE_ORDER if splineOrder is None else splineOrder)

        self._validateDimensions()
        self._validateKANDictConfiguration()
        self._calculateTransfer()

    # ###################################################################### #
    # ######################## Input Canonicalization ###################### #
    # ###################################################################### #
    @staticmethod
    def _canonicalizeRangeList(
        ranges: Sequence[Sequence[float]],
        name: str
    ) -> RangeList:
        """
        Convert a nested interval specification to an immutable tuple format.
        """
        try:
            canonical = tuple(
                (float(interval[0]), float(interval[1]))
                for interval in ranges
            )
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                f"'{name}' must contain one finite pair (left, right) per "
                "KANDict input coordinate."
            ) from exc

        if len(canonical) < 1:
            raise ValueError(f"'{name}' cannot be empty.")

        for idx, (left, right) in enumerate(canonical):
            if not (math.isfinite(left) and math.isfinite(right)):
                raise ValueError(
                    f"'{name}[{idx}]' must contain finite values; "
                    f"got {(left, right)}."
                )
            if not left < right:
                raise ValueError(
                    f"'{name}[{idx}]' must satisfy left < right; "
                    f"got {(left, right)}."
                )

        return canonical

    @staticmethod
    def _canonicalizeSpacing(
        spacing: Sequence[float],
        name: str
    ) -> Tuple[float, ...]:
        """
        Convert sampling spacings to a validated immutable tuple.
        """
        try:
            canonical = tuple(float(value) for value in spacing)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"'{name}' must contain one positive finite value per "
                "KANDict input coordinate."
            ) from exc

        if len(canonical) < 1:
            raise ValueError(f"'{name}' cannot be empty.")

        for idx, value in enumerate(canonical):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"'{name}[{idx}]' must be positive and finite; got {value}."
                )

        return canonical

    def _validateDimensions(self):
        """
        Ensure that baseline and target descriptions use the same coordinates.
        """
        numDim = len(self._baseDomainRange)

        namedLengths = {
            "BASE_GRID_RANGE": len(self._baseGridRange),
            "BASE_SAMPLE_SPACING": len(self._baseSampleSpacing),
            "domainRange": len(self._domainRange),
            "sampleSpacing": len(self._sampleSpacing),
        }

        mismatch = {
            name: length
            for name, length in namedLengths.items()
            if length != numDim
        }
        if mismatch:
            raise ValueError(
                "All KANDict grid-transfer descriptions must use the same "
                f"number of coordinates ({numDim}); mismatches: {mismatch}."
            )

    def _validateKANDictConfiguration(self):
        """
        Validate baseline KANDict settings shared by the transferred model.
        """
        if self._gridSize <= 0:
            raise ValueError("'BASE_GRID_SIZE' must be positive.")
        if self._splineOrder < 0:
            raise ValueError("'BASE_SPLINE_ORDER' cannot be negative.")

    # ###################################################################### #
    # ######################### Transfer Calculation ###################### #
    # ###################################################################### #
    def _calculateTransfer(self):
        """
        Apply the domain-induced affine map to every baseline grid interval.

        The calculation is kept in ordinary Python floating-point arithmetic
        because this object stores immutable model-construction metadata; it is
        not part of a differentiable PyTorch computation.
        """
        scaleList            = []
        translationList      = []
        gridRangeList        = []
        baseKnotSpacingList  = []
        knotSpacingList      = []
        baseRhoList          = []
        rhoList              = []
        basePhaseList        = []
        phaseList            = []
        baseLeftMarginList   = []
        leftMarginList       = []
        baseRightMarginList  = []
        rightMarginList      = []
        baseSamplesKnotList  = []
        samplesKnotList      = []
        samplingCompatList   = []

        for dimIdx, (
            baseDomain,
            baseGrid,
            baseDelta,
            domain,
            delta
        ) in enumerate(zip(
            self._baseDomainRange,
            self._baseGridRange,
            self._baseSampleSpacing,
            self._domainRange,
            self._sampleSpacing
        )):
            baseDomainWidth = baseDomain[1] - baseDomain[0]
            domainWidth     = domain[1] - domain[0]

            # Unique orientation-preserving affine map taking the complete
            # baseline domain interval to the requested domain interval.
            scale       = domainWidth / baseDomainWidth
            translation = domain[0] - scale * baseDomain[0]

            gridLeft  = scale * baseGrid[0] + translation
            gridRight = scale * baseGrid[1] + translation

            baseKnotSpacing = (baseGrid[1] - baseGrid[0]) / self._gridSize
            knotSpacing     = (gridRight - gridLeft) / self._gridSize

            # Domain widths measured in knot intervals.  The baseline and new
            # values should agree up to floating-point roundoff by construction.
            baseRho = baseDomainWidth / baseKnotSpacing
            rho     = domainWidth / knotSpacing

            # Position of the lower domain endpoint in knot coordinates.  The
            # fractional part is the knot phase phi_i.
            baseLeftCoord = (baseDomain[0] - baseGrid[0]) / baseKnotSpacing
            leftCoord     = (domain[0] - gridLeft) / knotSpacing

            basePhase = baseLeftCoord % 1.0
            phase     = leftCoord % 1.0

            # Full finite-grid margins measured in knot intervals.  Preserving
            # these removes the integer ambiguity that would remain if only the
            # fractional knot phase were recorded.
            baseLeftMargin  = baseLeftCoord
            leftMargin      = leftCoord
            baseRightMargin = (baseGrid[1] - baseDomain[1]) / baseKnotSpacing
            rightMargin     = (gridRight - domain[1]) / knotSpacing

            # Number of structured sampling intervals per knot interval.  This
            # quantity is diagnostic only; changing it does not automatically
            # alter the KANDict basis in the current affine-equivalent policy.
            baseSamplesPerKnot = baseKnotSpacing / baseDelta
            samplesPerKnot     = knotSpacing / delta
            isSamplingCompat   = math.isclose(
                baseSamplesPerKnot,
                samplesPerKnot,
                rel_tol=self._SAMPLING_REL_TOL,
                abs_tol=self._SAMPLING_ABS_TOL
            )

            if not all(math.isfinite(value) for value in (
                scale,
                translation,
                gridLeft,
                gridRight,
                knotSpacing,
                rho,
                phase,
                leftMargin,
                rightMargin,
                samplesPerKnot
            )):
                raise RuntimeError(
                    "A non-finite quantity was produced while transferring the "
                    f"KANDict grid for coordinate #{dimIdx}."
                )

            scaleList.append(scale)
            translationList.append(translation)
            gridRangeList.append((gridLeft, gridRight))
            baseKnotSpacingList.append(baseKnotSpacing)
            knotSpacingList.append(knotSpacing)
            baseRhoList.append(baseRho)
            rhoList.append(rho)
            basePhaseList.append(basePhase)
            phaseList.append(phase)
            baseLeftMarginList.append(baseLeftMargin)
            leftMarginList.append(leftMargin)
            baseRightMarginList.append(baseRightMargin)
            rightMarginList.append(rightMargin)
            baseSamplesKnotList.append(baseSamplesPerKnot)
            samplesKnotList.append(samplesPerKnot)
            samplingCompatList.append(isSamplingCompat)

        self._scale                  = tuple(scaleList)
        self._translation            = tuple(translationList)
        self._gridRange              = tuple(gridRangeList)
        self._baseKnotSpacing        = tuple(baseKnotSpacingList)
        self._knotSpacing            = tuple(knotSpacingList)
        self._baseRho                = tuple(baseRhoList)
        self._rho                    = tuple(rhoList)
        self._basePhase              = tuple(basePhaseList)
        self._phase                  = tuple(phaseList)
        self._baseLeftMargin         = tuple(baseLeftMarginList)
        self._leftMargin             = tuple(leftMarginList)
        self._baseRightMargin        = tuple(baseRightMarginList)
        self._rightMargin            = tuple(rightMarginList)
        self._baseSamplesPerKnot     = tuple(baseSamplesKnotList)
        self._samplesPerKnot         = tuple(samplesKnotList)
        self._samplingCompatibility  = tuple(samplingCompatList)

    # ###################################################################### #
    # ########################### Public Properties ######################## #
    # ###################################################################### #
    @property
    def domainRange(self) -> RangeList:
        return self._domainRange

    @property
    def sampleSpacing(self) -> Tuple[float, ...]:
        return self._sampleSpacing

    @property
    def gridRange(self) -> RangeList:
        """Transferred per-coordinate KANDict core-grid ranges."""
        return self._gridRange

    @property
    def gridSize(self) -> int:
        """Number of uniform core-grid intervals, not the number of knots."""
        return self._gridSize

    @property
    def splineOrder(self) -> int:
        return self._splineOrder

    @property
    def numCoreKnots(self) -> int:
        """Number of knots spanning the configured core grid range."""
        return self._gridSize + 1

    @property
    def numStoredKnots(self) -> int:
        """
        Number of grid entries stored by FixedBSplineBasis after exterior
        spline-order extensions are included on both sides.
        """
        return self._gridSize + 2 * self._splineOrder + 1

    @property
    def scale(self) -> Tuple[float, ...]:
        return self._scale

    @property
    def translation(self) -> Tuple[float, ...]:
        return self._translation

    @property
    def knotSpacing(self) -> Tuple[float, ...]:
        return self._knotSpacing

    @property
    def rho(self) -> Tuple[float, ...]:
        return self._rho

    @property
    def phase(self) -> Tuple[float, ...]:
        return self._phase

    @property
    def leftMargin(self) -> Tuple[float, ...]:
        return self._leftMargin

    @property
    def rightMargin(self) -> Tuple[float, ...]:
        return self._rightMargin

    @property
    def samplesPerKnot(self) -> Tuple[float, ...]:
        return self._samplesPerKnot

    @property
    def samplingCompatibility(self) -> Tuple[bool, ...]:
        return self._samplingCompatibility

    @property
    def isSamplingCompatible(self) -> bool:
        return all(self._samplingCompatibility)

    def diagnostics(self) -> dict:
        """
        Return immutable transfer metadata suitable for logging/bookkeeping.
        """
        return {
            "baseDomainRange": self._baseDomainRange,
            "domainRange": self._domainRange,
            "baseGridRange": self._baseGridRange,
            "gridRange": self._gridRange,
            "gridSize": self._gridSize,
            "numCoreKnots": self.numCoreKnots,
            "numStoredKnots": self.numStoredKnots,
            "splineOrder": self._splineOrder,
            "scale": self._scale,
            "translation": self._translation,
            "baseKnotSpacing": self._baseKnotSpacing,
            "knotSpacing": self._knotSpacing,
            "baseRho": self._baseRho,
            "rho": self._rho,
            "basePhase": self._basePhase,
            "phase": self._phase,
            "baseLeftMargin": self._baseLeftMargin,
            "leftMargin": self._leftMargin,
            "baseRightMargin": self._baseRightMargin,
            "rightMargin": self._rightMargin,
            "baseSamplesPerKnot": self._baseSamplesPerKnot,
            "samplesPerKnot": self._samplesPerKnot,
            "samplingCompatibility": self._samplingCompatibility,
            "isSamplingCompatible": self.isSamplingCompatible
        }

    def __repr__(self) -> str:
        return (
            f"  +KAN grid transfer for {type(self).__name__}:\n"
            f"\t-gridRange={self._gridRange}\n"
            f"\t-gridSize={self._gridSize}\n"
            f"\t-splineOrder={self._splineOrder}\n"
            f"\t-isSamplingCompatible={self.isSamplingCompatible}"
        )

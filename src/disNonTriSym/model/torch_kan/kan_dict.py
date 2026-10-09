"""
KAN-style fixed nonlinear dictionary with linear coefficients.

This module is intentionally different from the trainable KAN implementation.
The feature map is frozen and all discoverable degrees of freedom are collected
in one coefficient tensor.  Therefore, for fixed input data x,

    forward(x; a) = Psi(x) @ a^T

is exactly linear in the flattened coefficient vector a.

The class is intended to support the finite-basis symmetry-discovery route:

    a -> v_a -> pr^(k) v_a -> A pr^(k) v_a,

where the first arrow is linear in a.  Since prolongation is linear in the
vector field, the sampled prolonged response is also linear in a, which lets us
build matrices such as B_E, B_F and A_F B_F explicitly.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


GridRangeLike = Union[
    Sequence[float],
    Sequence[Sequence[float]],
]


class FixedBSplineBasis(nn.Module):
    """
    Fixed univariate B-spline basis used by KANDict.

    This class only evaluates basis functions.  It has no trainable parameters,
    no grid update, and no coordinate transform.  The grid is stored as a buffer
    so it follows the module device/dtype conversions, but it is never optimized.

    "gridRange" may be either one shared pair "(left, right)" or one pair per
    input coordinate with shape "(inFeatures, 2)".  This lets the fixed spline
    support be placed relative to a chosen physical training domain without
    changing the linear-in-coefficients representation.
    """

    def __init__(
        self,
        inFeatures: int,
        gridSize: int=8,
        splineOrder: int=3,
        gridRange: GridRangeLike=(-1.0, 1.0)
    ):
        super().__init__()

        if inFeatures <= 0:
            raise ValueError("'inFeatures' must be positive.")
        if gridSize <= 0:
            raise ValueError("'gridSize' must be positive.")
        if splineOrder < 0:
            raise ValueError("'splineOrder' cannot be negative.")

        self._inFeatures  = int(inFeatures)
        self._gridSize    = int(gridSize)
        self._splineOrder = int(splineOrder)

        gridRanges = self._canonicalizeGridRanges(gridRange)

        # Build one uniform fixed grid per input coordinate.  A shared pair
        # (left, right) is broadcast to all coordinates; otherwise gridRange
        # must contain exactly one pair per input coordinate.
        left = gridRanges[:, 0]
        h    = (gridRanges[:, 1] - left) / self._gridSize

        offsets = torch.arange(
            -self._splineOrder,
            self._gridSize + self._splineOrder + 1,
            dtype=gridRanges.dtype
        )

        grid = left[:, None] + h[:, None] * offsets[None, :]

        # Buffer name is deliberately private-style to match the rest of the
        # project convention.  It is not a trainable parameter.  The physical
        # grid range is intentionally derived from this buffer by the public
        # properties below, so checkpoint loading cannot leave stale metadata.
        self.register_buffer("_grid", grid.contiguous())

    def _canonicalizeGridRanges(self, gridRange: GridRangeLike) -> torch.Tensor:
        """
        Convert a shared or feature-specific range specification to shape
        (inFeatures, 2).

        Accepted forms:
            (left, right)

        or:
            ((left_0, right_0), ..., (left_{D-1}, right_{D-1}))
        """
        try:
            ranges = torch.as_tensor(gridRange, dtype=torch.get_default_dtype())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "'gridRange' must be either a pair (left, right) or a "
                "rectangular sequence with shape (inFeatures, 2)."
            ) from exc

        if ranges.ndim == 1:
            if ranges.numel() != 2:
                raise ValueError(
                    "A shared 'gridRange' must contain exactly two entries: "
                    "(left, right)."
                )
            ranges = ranges.reshape(1, 2).expand(self._inFeatures, 2).clone()

        elif ranges.ndim == 2:
            expectedShape = (self._inFeatures, 2)
            if tuple(ranges.shape) != expectedShape:
                raise ValueError(
                    "Feature-specific 'gridRange' must have shape "
                    f"{expectedShape}; got {tuple(ranges.shape)}."
                )
            ranges = ranges.clone()

        else:
            raise ValueError(
                "'gridRange' must be either a pair (left, right) or have "
                "shape (inFeatures, 2)."
            )

        if not torch.isfinite(ranges).all():
            raise ValueError("'gridRange' entries must all be finite.")

        if not torch.all(ranges[:, 0] < ranges[:, 1]):
            raise ValueError(
                "Every grid range must satisfy left < right."
            )

        return ranges.contiguous()

    @property
    def inFeatures(self) -> int:
        return self._inFeatures

    @property
    def gridSize(self) -> int:
        return self._gridSize

    @property
    def splineOrder(self) -> int:
        return self._splineOrder

    @property
    def gridRanges(self) -> Tuple[Tuple[float, float], ...]:
        """
        Return one physical core-grid range per input coordinate.

        The values are derived from the checkpointed grid buffer rather than
        separately stored metadata.  Thus, after state_dict loading, these
        ranges always describe the grid that is actually evaluated.
        """
        leftIdx  = self._splineOrder
        rightIdx = self._splineOrder + self._gridSize

        coreEnds = self._grid[:, (leftIdx, rightIdx)].detach().cpu()
        return tuple(
            (float(row[0].item()), float(row[1].item()))
            for row in coreEnds
        )

    @property
    def gridRange(
        self,
    ) -> Union[
        Tuple[float, float],
        Tuple[Tuple[float, float], ...]
    ]:
        """
        Backward-compatible grid-range view.

        If every input coordinate uses the same range, return the historical
        pair (left, right).  Otherwise, return all per-coordinate pairs.
        """
        ranges = self.gridRanges
        first  = ranges[0]

        if all(rng == first for rng in ranges[1:]):
            return first

        return ranges

    @property
    def numBasisPerDim(self) -> int:
        return self._gridSize + self._splineOrder

    @property
    def grid(self) -> torch.Tensor:
        return self._grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bSplines(x)

    def bSplines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate fixed B-spline basis functions.

        Args:
            x: Tensor with shape (batchSize, inFeatures).

        Returns:
            Tensor with shape (batchSize, inFeatures, gridSize + splineOrder).
        """
        if x.dim() != 2 or x.size(1) != self._inFeatures:
            raise ValueError(
                "'x' must have shape (batchSize, inFeatures); "
                f"got {tuple(x.shape)} with inFeatures={self._inFeatures}."
            )

        grid = self._grid.to(device=x.device, dtype=x.dtype)
        xExt = x.unsqueeze(-1)

        # Order-0 box functions.  We use the same convention as the original
        # efficient_kan implementation: left-closed/right-open intervals.
        bases = ((xExt >= grid[:, :-1]) & (xExt < grid[:, 1:])).to(x.dtype)

        # Cox-de Boor recursion.  Denominators are fixed positive grid widths
        # for a valid grid; no trainable quantity is hidden here.
        for k in range(1, self._splineOrder + 1):
            leftDen  = grid[:, k:-1] - grid[:, : -(k + 1)]
            rightDen = grid[:, k + 1 :] - grid[:, 1:(-k)]

            bases = (
                (xExt - grid[:, : -(k + 1)]) / leftDen * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - xExt) / rightDen * bases[:, :, 1:]
            )

        expectedShape = (x.size(0), self._inFeatures, self.numBasisPerDim)
        if bases.size() != expectedShape:
            raise RuntimeError(
                "Internal B-spline shape mismatch: "
                f"expected {expectedShape}, got {tuple(bases.size())}."
            )
        return bases.contiguous()


class KANDict(nn.Module):
    """
    KAN-style fixed dictionary, linear in its coefficients.

    The dictionary evaluates a frozen feature map Psi(x), then combines it with
    a coefficient matrix:

        y = Psi(x) @ coeff.T.

    If coeff is flattened into a vector a, then y.reshape(-1) = B(x) @ a for a
    response matrix B(x) constructed by responseMatrix(...).  This exact identity
    is the main reason this class exists.

    Feature orders:
        featureOrder = 1 -> univariate B-spline features.
        featureOrder = 2 -> additionally pairwise products of univariate spline
                            features B_{i,k}(x_i) B_{j,l}(x_j).

    Explicit constant and raw-linear feature families are intentionally "omitted".
    For splineOrder >= 1, the fixed B-spline space already reproduces constants
    and linear functions on the core spline interval, so adding [1, x_i] would
    only introduce redundant directions into this linear dictionary.

    Higher interaction orders are intentionally not implemented in this revision.
    This keeps memory growth predictable while covering the
    [B_{i,k}, B_{i,k}B_{j,l}] design.
    """

    def __init__(
        self,
        inFeatures: int,
        outFeatures: int,
        gridSize: int = 8,
        splineOrder: int = 3,
        gridRange: GridRangeLike = (-1.0, 1.0),
        featureOrder: int = 2,
        coeff: Optional[torch.Tensor] = None
    ):
        super().__init__()

        if inFeatures <= 0:
            raise ValueError("'inFeatures' must be positive.")
        if outFeatures <= 0:
            raise ValueError("'outFeatures' must be positive.")
        if featureOrder not in (1, 2):
            raise NotImplementedError(
                "Only featureOrder in {1, 2} is implemented."
            )
        if splineOrder < 1:
            raise ValueError(
                "KANDict requires splineOrder >= 1 because explicit constant and "
                "linear feature families are omitted and are instead represented "
                "by the B-spline space."
            )

        self._inFeatures   = int(inFeatures)
        self._outFeatures  = int(outFeatures)
        self._featureOrder = int(featureOrder)

        self._splineBasis = FixedBSplineBasis(
            inFeatures=self._inFeatures,
            gridSize=gridSize,
            splineOrder=splineOrder,
            gridRange=gridRange
        )

        # Pair blocks are stored as input-dimension pairs.  The actual spline
        # basis indices are vectorized in features(...).
        self._pairIdxList: List[Tuple[int, int]] = []
        if self._featureOrder >= 2:
            self._pairIdxList = list(combinations(range(self._inFeatures), 2))

        self._numBasis = self._countNumBasis()

        if coeff is None:
            coeffInit = torch.zeros(
                self._outFeatures,
                self._numBasis,
                dtype=torch.get_default_dtype()
            )
        else:
            coeffInit = coeff.detach().clone()
            if coeffInit.size() != (self._outFeatures, self._numBasis):
                raise ValueError(
                    "'coeff' must have shape (outFeatures, numBasis); "
                    f"expected {(self._outFeatures, self._numBasis)}, "
                    f"got {tuple(coeffInit.size())}."
                )

        # The coefficient tensor is an ordinary nn.Parameter.  Whether it is
        # trainable is controlled by the parent module via requires_grad_(...),
        # e.g. through SymmetryGenerator.putInMode(...).
        self._coeff = nn.Parameter(coeffInit)

    def _countNumBasis(self) -> int:
        # The univariate B-spline blocks already span constants and linear
        # functions on the core spline interval for splineOrder >= 1, so no
        # separate [1, x_i] feature families are counted here.
        numBasis = self._inFeatures * self._splineBasis.numBasisPerDim

        if self._featureOrder >= 2:
            # For each input pair (i,j), include all products
            # B_{i,k}(x_i) B_{j,l}(x_j).
            nPerDim  = self._splineBasis.numBasisPerDim
            numBasis += len(self._pairIdxList) * nPerDim * nPerDim

        return numBasis

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the frozen feature map Psi(x).

        Args:
            x: Tensor with shape (batchSize, inFeatures).

        Returns:
            Feature tensor with shape (batchSize, numBasis).
        """
        if x.dim() != 2 or x.size(1) != self._inFeatures:
            raise ValueError(
                "'x' must have shape (batchSize, inFeatures); "
                f"got {tuple(x.shape)} with inFeatures={self._inFeatures}."
            )

        # No explicit constant or raw-linear blocks are added.  For
        # splineOrder >= 1 they are already contained in the span of each
        # univariate B-spline block on the core spline interval.
        spl = self._splineBasis.bSplines(x)  # (B, D, K)
        featList: List[torch.Tensor] = [spl.reshape(x.size(0), -1)]

        if self._featureOrder >= 2 and len(self._pairIdxList) > 0:
            pairFeatList = []
            for i, j in self._pairIdxList:
                # Outer product over spline basis indices for the pair.
                # Shape: (B, K, K) -> (B, K*K)
                pairFeat = spl[:, i, :, None] * spl[:, j, None, :]
                pairFeatList.append(pairFeat.reshape(x.size(0), -1))
            featList.append(torch.cat(pairFeatList, dim=1))

        feat = torch.cat(featList, dim=1).contiguous()
        if feat.size(1) != self._numBasis:
            raise RuntimeError(
                "Internal feature-count mismatch: "
                f"expected {self._numBasis}, got {feat.size(1)}."
            )
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate y = Psi(x) @ coeff.T.

        The returned tensor has shape (batchSize, outFeatures).  For fixed x,
        this map is exactly linear in coeff.
        """
        feat = self.features(x)
        return feat @ self._coeff.to(device=x.device, dtype=x.dtype).T

    def flatCoeff(self) -> torch.Tensor:
        """Return coefficients flattened as (outFeatures * numBasis,)."""
        return self._coeff.reshape(-1)

    @torch.no_grad()
    def setCoeff(self, coeff: torch.Tensor):
        """Set the coefficient matrix without changing trainableCoeff."""
        if coeff.size() != (self._outFeatures, self._numBasis):
            raise ValueError(
                "'coeff' must have shape (outFeatures, numBasis); "
                f"expected {(self._outFeatures, self._numBasis)}, got {tuple(coeff.size())}."
            )
        with torch.no_grad():
            self._coeff.copy_(coeff.to(device=self._coeff.device, dtype=self._coeff.dtype))

    @torch.no_grad()
    def setFlatCoeff(self, flatCoeff: torch.Tensor):
        """Set coefficients from a flattened vector."""
        if flatCoeff.numel() != self.numParams:
            raise ValueError(
                f"'flatCoeff' must contain {self.numParams} entries; got {flatCoeff.numel()}."
            )
        self.setCoeff(flatCoeff.reshape(self._outFeatures, self._numBasis))

    def responseMatrix(self, x: torch.Tensor) -> torch.Tensor:
        """
        Build the explicit dense matrix B(x) satisfying

            forward(x).reshape(-1) == B(x) @ flatCoeff().

        The flattening convention is row-major over output features:

            flatCoeff = coeff.reshape(-1)

        where coeff has shape (outFeatures, numBasis), and output is flattened as
        y.reshape(-1) from shape (batchSize, outFeatures).

        For one sample x_b with feature row Psi_b, the block is

            I_outFeatures (kron) Psi_b.

        This routine constructs all sample blocks at once with tensor indexing.
        It intentionally returns a dense matrix because the next linear-algebra
        stages expect explicit B_E/B_F style operators.  For very large anchor
        sets, this matrix can be large; in that case, the same indexing pattern
        can later be converted to a sparse COO construction.

        Returns:
            Tensor with shape (batchSize*outFeatures, outFeatures*numBasis).
        """
        feat      = self.features(x)  # (batchSize, numBasis)
        batchSize = feat.size(0)
        numBasis  = feat.size(1)

        # Dense response matrix.  Its nonzero pattern is block diagonal in the
        # output-feature index.  Row (b,o) sees only the coefficient row coeff[o].
        respMat = torch.zeros(
            batchSize * self._outFeatures,
            self._outFeatures * numBasis,
            device=x.device,
            dtype=x.dtype,
        )

        # Rows: r(b,o,m) = b*outFeatures + o.
        rowIdx = torch.arange(
            batchSize * self._outFeatures,
            device=x.device,
        ).reshape(batchSize, self._outFeatures, 1)
        rowIdx = rowIdx.expand(batchSize, self._outFeatures, numBasis)

        # Columns: c(b,o,m) = o*numBasis + m.  This matches coeff.reshape(-1).
        outIdx = torch.arange(self._outFeatures, device=x.device).reshape(1, self._outFeatures, 1)
        basIdx = torch.arange(numBasis, device=x.device).reshape(1, 1, numBasis)
        colIdx = outIdx * numBasis + basIdx
        colIdx = colIdx.expand(batchSize, self._outFeatures, numBasis)

        # Values: Psi_m(x_b), repeated for every output component o.
        val = feat.reshape(batchSize, 1, numBasis).expand(batchSize, self._outFeatures, numBasis)

        respMat[rowIdx.reshape(-1), colIdx.reshape(-1)] = val.reshape(-1)
        return respMat.contiguous()

    def extra_repr(self) -> str:
        return (
            f"inFeatures={self._inFeatures}, outFeatures={self._outFeatures}, "
            f"numBasis={self._numBasis}, featureOrder={self._featureOrder}, "
            f"gridRanges={self.gridRanges}"
        )

    @property
    def inFeatures(self) -> int:
        return self._inFeatures

    @property
    def outFeatures(self) -> int:
        return self._outFeatures

    @property
    def featureOrder(self) -> int:
        return self._featureOrder

    @featureOrder.setter
    def featureOrder(self, value: int):
        raise AttributeError(
            "'featureOrder' is fixed after construction because it changes the coefficient shape."
        )

    @property
    def splineBasis(self) -> FixedBSplineBasis:
        return self._splineBasis

    @property
    def gridRanges(self) -> Tuple[Tuple[float, float], ...]:
        """Return one physical core-grid range per input coordinate."""
        return self._splineBasis.gridRanges

    @property
    def gridRange(
        self,
    ) -> Union[
        Tuple[float, float],
        Tuple[Tuple[float, float], ...]
    ]:
        """Return the backward-compatible shared/per-coordinate range view."""
        return self._splineBasis.gridRange

    @property
    def numBasis(self) -> int:
        return self._numBasis

    @property
    def numParams(self) -> int:
        return self._outFeatures * self._numBasis

    @property
    def coeff(self) -> torch.Tensor:
        return self._coeff

    @coeff.setter
    def coeff(self, value: torch.Tensor):
        self.setCoeff(value)

    @property
    def pairIdxList(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(self._pairIdxList)


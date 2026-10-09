"""
@file cust_symGen.py
@brief Constant-coefficient span model for testing a foreknown VectorField
       against already-discovered generators.

This module intentionally does NOT introduce a new NN/KANDict model.  The
already-discovered Generators object supplies the frozen basis vector fields;
this class only owns a global coefficient vector c and represents

    X_c = sum_{g=1}^G c_g X_g.

That is the model needed for the framework-level question:
"Does the target generator lie in the constant-coefficient span of the
already-discovered generators?"
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from disNonTriSym.config import model_conf as mc
from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.cached_vecField import CacheArg
from disNonTriSym.model.trainable_vecField import TrainableVecField
from disNonTriSym.model.generators import Generators
from disNonTriSym.model import model_utils as mu


class _ConstantCoeffModule(nn.Module):
    """
    Minimal module used only so that the coefficient vector is registered as the
    trainable parameter of CustSymGenerator.
    """

    def __init__(
        self,
        numBasis: int,
        initCoeffs: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()

        if initCoeffs is None:
            coeffs = torch.zeros(numBasis, device=device, dtype=dtype)
        else:
            coeffs = torch.as_tensor(initCoeffs, device=device, dtype=dtype).reshape(-1)
            if coeffs.numel() != numBasis:
                raise ValueError(
                    "initCoeffs must contain one coefficient per discovered generator: "
                    f"expected {numBasis}, got {coeffs.numel()}."
                )
            coeffs = coeffs.clone()

        self._coeffs = nn.Parameter(coeffs)

    def forward(self) -> torch.Tensor:
        return self._coeffs

    @property
    def coeffs(self):
        return self._coeffs


class CustSymGenerator(TrainableVecField):
    """
    Constant-coefficient span of an already-discovered generator collection.

    Given an already-discovered generator container {X_g}_{g=1}^G, this model is

        X_c = sum_g c_g X_g,

    where the c_g are global constants.  The discovered generators are always
    treated as a frozen/testing-mode basis.  Therefore, this model's only
    trainable parameter is the coefficient vector.

    Notes:
        - The passed Generators object is intentionally stored by reference but
          not registered as a child module.  Hence parameters(), state_dict(),
          optimizer state, and checkpoints for this model contain only c.
        - The basis is always evaluated with isUnitNorm=False.  Pointwise
          unit-normalization would change the mathematical question from a
          constant-coefficient span test into a sample-dependent rescaling test.
        - There is no generator-subset option here by design.  The first clean
          test should ask whether the target lies in the full discovered span.
    """

    def __init__(
        self,
        name: str,
        jetSpace: JetSpace,
        generators: Generators,
        initCoeffs: Optional[torch.Tensor] = None,
        rescaleParam: Optional[torch.Tensor] = None
    ):
        """
        Args:
            name: Human-readable model name.
            jetSpace: Jet space on which the span vector field lives.
            generators: Already-discovered Generators object.  It should already
                be constructed and loaded from checkpoint before being passed.
            initCoeffs: Optional initial coefficient vector of shape (G,).
            rescaleParam: Optional output-rescaling vector forwarded to the
                VectorField/TrainableVecField base class.
        """
        if not isinstance(generators, Generators):
            raise TypeError(
                "generators must be an instance of "
                "disNonTriSym.model.generators.Generators; "
                f"got {type(generators).__name__}."
            )
        if len(generators) < 1:
            raise ValueError("CustSymGenerator requires at least one discovered generator.")

        self._checkCompatibleJetSpaces(jetSpace, generators.jetSpace)

        # These fields must exist before TrainableVecField.__init__(...), because
        # VectorField.__init__(...) calls _createComponentFunctions().
        # object.__setattr__ avoids registering `generators` as a child module. 
        # Note that, '_discoveredGenerators' will not be saved as part of this module in a 
        # '.pth' file.
        object.__setattr__(self, "_discoveredGenerators", generators)
        object.__setattr__(self, "_G", len(generators))
        object.__setattr__(self, "_initCoeffs", initCoeffs)

        # widths=[] because there is no NN hidden layer.  We still inherit from
        # TrainableVecField to remain compatible with the existing
        # model-optimizer-trainer architecture.
        super().__init__(
            name=name,
            jetSpace=jetSpace,
            widths=[],
            nonLins="identity",
            hasBias=False,
            outHasBias=False,
            epsNrm=1.0e-8,
            rescaleParam=rescaleParam,
        )

        self._freezeBasis()

    # ################################################################## #
    # ######################## Internal utilities ###################### #
    # ################################################################## #
    @staticmethod
    def _jetSignature(jetSpace: JetSpace) -> Tuple[int, int, int, Tuple[int, ...]]:
        return (
            int(jetSpace.numInd),
            int(jetSpace.numDep),
            int(jetSpace.order),
            tuple(int(v) for v in jetSpace.numCoords),
        )

    @classmethod
    def _checkCompatibleJetSpaces(cls, modelJS: JetSpace, basisJS: JetSpace):
        modelSig = cls._jetSignature(modelJS)
        basisSig = cls._jetSignature(basisJS)
        if modelSig != basisSig:
            raise ValueError(
                "CustSymGenerator and discovered Generators must use compatible jet spaces.\n"
                f"  model signature : {modelSig}\n"
                f"  basis signature : {basisSig}"
            )

    def _inferCoeffDeviceDtype(self) -> Tuple[torch.device, torch.dtype]:
        if self._initCoeffs is not None:
            t = torch.as_tensor(self._initCoeffs)
            return t.device, t.dtype if t.is_floating_point() else torch.get_default_dtype()

        for p in self._discoveredGenerators.parameters():
            if p.is_floating_point():
                return p.device, p.dtype
        for b in self._discoveredGenerators.buffers():
            if b.is_floating_point():
                return b.device, b.dtype
        return torch.device("cpu"), torch.get_default_dtype()

    def _freezeBasis(self):
        """
        Put the already-discovered generators into testing/eval mode and freeze
        their parameters.  This is unconditional by design.
        """
        if hasattr(self._discoveredGenerators, "modelMode"):
            self._discoveredGenerators.modelMode = mc.ModelMode.TESTING
        else:
            mu.putInMode(self._discoveredGenerators, mc.ModelMode.TESTING)

    # ################################################################## #
    # ###################### TrainableVecField hooks ################### #
    # ################################################################## #
    def _createComponentFunctions(self):
        device, dtype   = self._inferCoeffDeviceDtype()
        self._neuralNet = _ConstantCoeffModule(
            self._G,
            initCoeffs=self._initCoeffs,
            device=device,
            dtype=dtype
        )
        return self._cmpEval

    @torch.no_grad()
    def applyInit(
        self,
        isFinalizeCmpMod: bool = True,
        basisDict=None,
        paramToName=None,
        initScale: float = 0.0
    ):
        """
        Initialize only the coefficient vector.

        Args:
            initScale: If 0, coefficients are reset to zero.  If positive,
                coefficients are sampled from N(0, initScale^2).
        """
        if initScale is None or float(initScale) == 0.0:
            self.coeffs.zero_()
        else:
            nn.init.normal_(self.coeffs, mean=0.0, std=float(initScale))

    def _cmpEval(
        self,
        points: torch.Tensor,
        cacheArg: Optional[CacheArg] = None,
        basisIsLassoGated: bool = True,
        basisIsSymbolic: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """
        Evaluate the base vector field sum_g c_g X_g on the base/fiber block.

        VectorField._prolong(...) will prolong this base vector field when
        evalOrder > 0.  Since prolongation is linear, this equals the same
        constant combination of the prolonged discovered generators, provided
        the coefficients are global constants.
        """
        coeffs = self.coeffs.to(device=points.device, dtype=points.dtype)

        # Do not forward any outer isUnitNorm flag to the basis.  The basis must
        # remain unnormalized for a legitimate constant-coefficient span test.
        kwargs.pop("isUnitNorm", None)
        kwargs.pop("genSubset", None)

        basis = self._discoveredGenerators(
            points,
            evalOrder=0,
            cacheArg=cacheArg,
            isUnitNorm=False,
            isLassoGated=bool(basisIsLassoGated),
            isSymbolic=bool(basisIsSymbolic),
            **kwargs
        )  # (G, B, BSD)

        if basis.size(0) != coeffs.numel():
            raise RuntimeError(
                "Basis/coefficients mismatch in CustSymGenerator: "
                f"basis has {basis.size(0)} generators, coeffs has {coeffs.numel()} entries."
            )

        return torch.einsum("gbd,g->bd", basis, coeffs)

    def compile(self):
        # Nothing useful to compile here; the discovered generators are external.
        return self

    # ################################################################## #
    # ########################### Public API ########################### #
    # ################################################################## #
    def forward(
        self,
        points: torch.Tensor,
        evalOrder: int = -1,
        isEnforceGen: bool = False,
        isComputePrCndNum: bool = False,
        isUnnormalized: bool = False,
        cacheArg: Optional[CacheArg] = None,
        isUnitNorm: bool = False,
        basisIsLassoGated: bool = True,
        basisIsSymbolic: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """
        Evaluate the fitted span vector field.

        The outer isUnitNorm flag is still accepted because this class inherits
        from NrmVecField/TrainableVecField.  It normalizes only the final
        combination, not the discovered basis fields.

        @notes If effective evaluation order is > 0 and the cache argument "cacheArg" is 
        provided, then "cacheArg" is nullified to properly prolong "CustSymGen" instance. 
        Please see: 
            1-) 'CustSymGen._cmpEval' and 
            2-) 'VectorField._prolong'
        routine for more information.
        """
        effectiveEvalOrder = self.jetSpace.order if evalOrder < 0 else evalOrder
        if effectiveEvalOrder > 0 and cacheArg is not None:
            cacheArg = None

        return super().forward(
            points,
            evalOrder=evalOrder,
            isEnforceGen=isEnforceGen,
            isComputePrCndNum=isComputePrCndNum,
            isUnnormalized=isUnnormalized,
            cacheArg=cacheArg,
            isUnitNorm=isUnitNorm,
            basisIsLassoGated=basisIsLassoGated,
            basisIsSymbolic=basisIsSymbolic,
            **kwargs
        )

    def basisResponse(
        self,
        points: torch.Tensor,
        evalOrder: int = -1, 
        isEnforceGen=False, 
        cacheArg: Optional[CacheArg] = None,
        basisIsLassoGated: bool = True,
        basisIsSymbolic: bool = False,
        isUnnormalized: bool = False,
        isDetach: bool = False,
        **kwargs
    ) -> torch.Tensor:
        """
        Evaluate the discovered basis generators directly.

        Returns:
            Tensor of shape (G, B, D_eval).

        This helper is intended for the optimizer/diagnostics layer, where the
        least-squares matrix A is built from the frozen discovered responses.
        """
        kwargs.pop("isUnitNorm", None)
        kwargs.pop("genSubset", None)

        basis = self._discoveredGenerators(
            points,
            evalOrder=evalOrder,
            isEnforceGen=isEnforceGen, 
            cacheArg=cacheArg,
            isUnitNorm=False,
            isLassoGated=bool(basisIsLassoGated),
            isSymbolic=bool(basisIsSymbolic),
            isUnnormalized=isUnnormalized,
            **kwargs
        )
        return basis.detach() if isDetach else basis

    def spanMatrix(
        self,
        points: torch.Tensor,
        evalOrder: int=-1,
        cacheArg: Optional[CacheArg]=None,
        isDetach: bool=False,
        **kwargs
    ) -> torch.Tensor:
        """
        Return the dense least-squares design matrix A for the full basis.

        If basisResponse has shape (G, B, D), then A has shape (B*D, G) and
        satisfies

            vec(sum_g c_g X_g(points)) = A @ c.
        """
        basis = self.basisResponse(
            points,
            evalOrder=evalOrder,
            cacheArg=cacheArg,
            isDetach=isDetach,
            **kwargs
        )  # (G, B, D)
        mat = basis.permute(1, 2, 0).contiguous().view(-1, basis.size(0))
        return mat.detach() if isDetach else mat # (B*D, G)

    def flatCoeff(self) -> torch.Tensor:
        return self.coeffs.reshape(-1)

    @torch.no_grad()
    def setFlatCoeff(self, flatCoeff: torch.Tensor):
        flatCoeff = torch.as_tensor(
            flatCoeff,
            device=self.coeffs.device,
            dtype=self.coeffs.dtype
        ).reshape(-1)
        if flatCoeff.numel() != self._G:
            raise ValueError(f"flatCoeff must have length {self._G}; got {flatCoeff.numel()}.")
        self.coeffs.copy_(flatCoeff)
        self.invalidateLastEval()

    @property
    def coeffs(self) -> torch.nn.Parameter:
        return self._neuralNet.coeffs

    @property
    def generators(self) -> Generators:
        return self._discoveredGenerators

    @property
    def numBasisGenerators(self) -> int:
        return self._G

    @TrainableVecField.modelMode.setter
    def modelMode(self, modelMode: mc.ModelMode):
        TrainableVecField.modelMode.fset(self, modelMode)    
        self._freezeBasis()

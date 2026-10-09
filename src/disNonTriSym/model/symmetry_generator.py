import torch
import torch.nn as nn
from typing import List, Sequence

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.trainable_vecField import TrainableVecField
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.torch_kan.kan_dict import KANDict, GridRangeLike


SYMGEN_MODE_FORBID = 'forbid'
SYMGEN_MODE_FREE   = 'free'


def _evalModule(module: nn.Module, x: torch.Tensor, **kwargs):
    """
    Evaluate one component-function module.

    KANDict deliberately has the minimal linear-coefficient interface

        forward(x)

    and ignores KAN-specific runtime arguments such as updateGrid/update_grid.
    Older FCN/KAN-style modules may accept additional kwargs.  This helper keeps
    the affine-in-u wrappers compatible with both styles without reintroducing
    trainable feature maps.
    """
    if isinstance(module, KANDict):
        return module(x)
    return module(x, **kwargs)

def _moduleFlatCoeff(module: nn.Module) -> torch.Tensor:
    """
    Return the flattened coefficient vector of a linear-coefficient module.

    KANDict provides flatCoeff().  This helper gives a clear error for modules
    whose parameterization is not known to be coefficient-linear.
    """
    if not hasattr(module, "flatCoeff"):
        raise RuntimeError(
            f"Module {type(module).__name__} does not expose flatCoeff(...)."
        )
    return module.flatCoeff()

def _moduleSetFlatCoeff(module: nn.Module, flatCoeff: torch.Tensor):
    """
    Set the flattened coefficient vector of a linear-coefficient module.
    """
    if not hasattr(module, "setFlatCoeff"):
        raise RuntimeError(
            f"Module {type(module).__name__} does not expose setFlatCoeff(...)."
        )
    module.setFlatCoeff(flatCoeff)


class _AffineInUModule(nn.Module):
    """
    Affine-in-u ansatz used for linear PDEs.

    For trunkNet=None, scalingNet/intercepNet are evaluated directly on x.
    For order > 1, an intercepNet output of size BSD represents

        xi(x),  phi(x,u) = A(x)u + b(x),

    so pure additive vertical fields remain representable.  The older
    P-dimensional intercept convention is retained for backward compatibility,
    but new models created below use the full BSD-dimensional affine branch.
    """

    def __init__(
        self,
        isFirstOrderDE: bool,
        jetSpace: JetSpace,
        trunkNet: nn.Module,
        scalingNet: nn.Module,
        intercepNet: nn.Module
    ):
        super().__init__()
        self._isFirstOrderDE = isFirstOrderDE
        self._jetSpace       = jetSpace
        self._trunkNet       = trunkNet
        self._scalingNet     = scalingNet
        self._intercepNet    = intercepNet

    def forward(self, bndPnts: torch.Tensor, **kwargs):
        P   = self._jetSpace.numInd
        Q   = self._jetSpace.numDep
        BSD = self._jetSpace.BSD

        x = bndPnts[:, :P]    # (B, P)
        u = bndPnts[:, P:BSD] # (B, Q)

        # For the KANDict branch, trunkNet is None and the coefficient functions
        # are evaluated directly on x.  The old FCN branch can still use a trunk.
        z = x if self._trunkNet is None else _evalModule(self._trunkNet, x, **kwargs)

        outScaling = _evalModule(self._scalingNet, z, **kwargs)
        if self._intercepNet is None:
            outIntercept = None
        else:
            outIntercept = _evalModule(self._intercepNet, z, **kwargs)

        if self._isFirstOrderDE:
            if outIntercept is None:
                raise RuntimeError("First-order affine-in-u branch requires an intercept module.")
            outScaling = outScaling.reshape(-1, BSD, Q)
            netOut     = (
                torch.bmm(outScaling, u.unsqueeze(-1)).squeeze(-1) + # (B, BSD)
                outIntercept                                             # (B, BSD)
            )
            return netOut

        # order > 1 linear PDE branch.
        outScaling = outScaling.reshape(-1, Q, Q)
        verOut     = torch.bmm(outScaling, u.unsqueeze(-1)).squeeze(-1) # (B, Q)

        if outIntercept is None:
            xi = torch.zeros(x.size(0), P, device=x.device, dtype=x.dtype)
        elif outIntercept.size(-1) == P:
            # Backward-compatible homogeneous-in-u branch.
            xi = outIntercept
        elif outIntercept.size(-1) == BSD:
            # Backward-compatible affine branch.
            xi     = outIntercept[:, :P]
            verOut = verOut + outIntercept[:, P:BSD]
        else:
            raise RuntimeError(
                "Unexpected intercept output dimension in _AffineInUModule: "
                f"got {outIntercept.size(-1)}, expected {P} or {BSD}."
            )

        return torch.cat([xi, verOut], dim=-1) # (B, BSD)

    def flatCoeff(self) -> torch.Tensor:
        """
        Return the coefficient vector in the same column ordering used by
        responseMatrix(...).

        In the KANDict branch trunkNet is None, so the parameter order is simply
        scaling coefficients followed by intercept/xi coefficients.  This also
        matches nn.Module parameter traversal order because scalingNet is
        registered before intercepNet.
        """
        if not (self._trunkNet is None):
            raise RuntimeError(
                "_AffineInUModule.flatCoeff() is only defined for the direct "
                "linear-coefficient branch with trunkNet=None."
            )

        coeffs = [_moduleFlatCoeff(self._scalingNet)]
        if not (self._intercepNet is None):
            coeffs.append(_moduleFlatCoeff(self._intercepNet))
        return torch.cat(coeffs, dim=0)

    def setFlatCoeff(self, flatCoeff: torch.Tensor):
        """
        Set scaling/intercept coefficients from one flattened vector.
        """
        if not (self._trunkNet is None):
            raise RuntimeError(
                "_AffineInUModule.setFlatCoeff(...) is only defined for the direct "
                "linear-coefficient branch with trunkNet=None."
            )

        offset = 0
        nScal  = _moduleFlatCoeff(self._scalingNet).numel()
        _moduleSetFlatCoeff(self._scalingNet, flatCoeff[offset:offset+nScal])
        offset += nScal

        if not (self._intercepNet is None):
            nInt = _moduleFlatCoeff(self._intercepNet).numel()
            _moduleSetFlatCoeff(self._intercepNet, flatCoeff[offset:offset+nInt])
            offset += nInt

        if offset != flatCoeff.numel():
            raise ValueError(
                "Unexpected flatCoeff length in _AffineInUModule.setFlatCoeff: "
                f"consumed {offset}, got {flatCoeff.numel()}."
            )


class _PolynomialAffineInUModule(nn.Module):
    """
    Polynomial version of the linear-DE ansatz.

    For order > 1 linear PDEs:
        xi(x)      = polynomial degree degXi
        phi(x,u)   = A(x)u + b(x)
        A(x), b(x) = polynomial degree degA

    For first-order linear PDEs:
        all components may be affine in u.

    This class is kept because it is still a useful analytic/debug baseline.
    Additive vertical fields are retained and can be classified or excluded later
    by the optimizer-level operator construction.
    """
    def __init__(
        self,
        isFirstOrderDE: bool,
        jetSpace: JetSpace,
        scalingNet: mu.PolynomialLinear,
        xiNet: mu.PolynomialLinear=None,
        interceptNet: mu.PolynomialLinear=None
    ):
        super().__init__()
        self._isFirstOrderDE = isFirstOrderDE
        self._jetSpace       = jetSpace
        self._xiNet          = xiNet
        self._scalingNet     = scalingNet
        self._interceptNet   = interceptNet

    @torch.no_grad()
    def initLinearLayers(self):
        if not (self._xiNet is None):
            self._xiNet.initLinearLayer()
        if not (self._interceptNet is None):
            self._interceptNet.initLinearLayer()
        self._scalingNet.initLinearLayer()

    def forward(self, bndPnts: torch.Tensor, **kwargs):
        P   = self._jetSpace.numInd
        Q   = self._jetSpace.numDep
        BSD = self._jetSpace.BSD

        x = bndPnts[:, :P]
        u = bndPnts[:, P:BSD]

        if self._isFirstOrderDE:
            # Optional/general branch.
            outScaling   = self._scalingNet(x, **kwargs).reshape(-1, BSD, Q)
            outIntercept = self._interceptNet(x, **kwargs)
            return torch.bmm(outScaling, u.unsqueeze(-1)).squeeze(-1) + outIntercept

        # order > 1 linear PDE branch
        xi = self._xiNet(x, **kwargs)  # (B, P)

        A   = self._scalingNet(x, **kwargs).reshape(-1, Q, Q)
        phi = torch.bmm(A, u.unsqueeze(-1)).squeeze(-1)  # (B, Q)
        if not (self._interceptNet is None):
            phi = phi + self._interceptNet(x, **kwargs)

        return torch.cat([xi, phi], dim=-1)  # (B, BSD)


class SymmetryGenerator(TrainableVecField):

    def __init__(
        self,
        name: str,
        jetSpace: JetSpace,
        widths: List[int],
        nonLins='tanh',
        hasBias=True,
        outHasBias=False,
        epsNrm: float=1e-8,
        isLinearDE: bool=False,
        isFirstOrderDE: bool=False, 
        isUsePolynomial: bool=False, 
        polyDegXi: int=2, 
        polyDegA: int=1, 
        kanGridSize: int=8, 
        kanSplineOrder: int=3, 
        kanGridRange: GridRangeLike=(-1.0, 1.0), 
        kanFeatureOrder: int=2,
        rescaleParam: torch.Tensor=None
    ):
        """
        Symmetry generator backed by either the retained polynomial affine-in-u
        module or by the new fixed-feature KANDict module.

        The previous regular-FCN creation path is intentionally removed from
        _createComponentFunctions.  For non-polynomial component functions we now
        use KANDict, whose frozen nonlinear feature map gives nonlinear
        representation power while keeping the base response linear in its
        coefficient tensor.

        Args:
            name: name used to differentiate this symmetry from others.
            jetSpace: jet space in which the vector field is defined.
            widths/nonLins/hasBias/outHasBias/epsNrm: kept in the constructor for
                compatibility with TrainableVecField and older configs.  They no
                longer determine a regular FCN backend in this revision.
            isLinearDE: if True, use the affine-in-u ansatz appropriate for
                linear PDEs/ODEs.
            isFirstOrderDE: first-order linear equations may use the more general
                affine-in-u branch for all components.
            isUsePolynomial: if True, keep the polynomial affine-in-u baseline.
                Otherwise KANDict is used.
            polyDegXi/polyDegA: polynomial baseline degrees.
            kanGridSize/kanSplineOrder/kanGridRange/kanFeatureOrder: KANDict
                feature controls.  The default kanFeatureOrder=2 gives
                [1, x_i, B_{i,k}(x_i), B_{i,k}(x_i)B_{j,l}(x_j)].
            rescaleParam: forwarded to TrainableVecField.
        """
        self._isLinearDE      = isLinearDE
        self._isFirstOrderDE  = isFirstOrderDE
        self._isUsePolynomial = isUsePolynomial
        self._polyDegXi       = polyDegXi
        self._polyDegA        = polyDegA
        self._kanGridSize     = kanGridSize
        self._kanSplineOrder  = kanSplineOrder
        self._kanGridRange    = SymmetryGenerator._canonicalizeKANDictGridRange(kanGridRange)
        self._kanFeatureOrder = kanFeatureOrder
        super().__init__(
            name,
            jetSpace,
            widths,
            nonLins=nonLins,
            hasBias=hasBias,
            outHasBias=outHasBias,
            epsNrm=epsNrm,
            rescaleParam=rescaleParam
        )

    @staticmethod
    def _canonicalizeKANDictGridRange(gridRange: GridRangeLike):
        if len(gridRange) == 2 and all(
            isinstance(v, (int, float)) for v in gridRange
        ):
            return tuple(float(v) for v in gridRange)

        return tuple(
            tuple(float(v) for v in coordRange)
            for coordRange in gridRange
        )

    def _createKANDict(self, inpDim: int, outDim: int):
        """
        Local convenience wrapper around model_utils.createKANDict.

        Keeping this wrapper here avoids duplicating the KANDict configuration in
        every branch of _createComponentFunctions and makes future experiments
        with featureOrder/grid settings a one-place change.
        """
        return mu.createKANDict(
            inpDim=inpDim,
            outDim=outDim,
            gridSize=self._kanGridSize,
            splineOrder=self._kanSplineOrder,
            gridRange=self._kanGridRange,
            featureOrder=self._kanFeatureOrder
        )

    @torch.no_grad()
    def applyInit(self, isFinalizeCmpMod=True, basisDict=None, paramToName=None):
        if self._isUsePolynomial:
            self._neuralNet.initLinearLayers()
            if self.isCompound and isFinalizeCmpMod:
                self._neuralNet.afterInitialization()
        else:
            # KANDict coefficients are ordinary nn.Parameters.  Their
            # trainability is controlled globally by putInMode(...), and their
            # values will later be set by coefficient-space linear algebra.  We
            # therefore keep the standard TrainableVecField initialization path
            # for compatibility with CompoundModule/finalization logic.
            super().applyInit(
                isFinalizeCmpMod=isFinalizeCmpMod,
                basisDict=basisDict,
                paramToName=paramToName
            )

    def _cmpEval(self, points: torch.Tensor, **kwargs):
        # Do not alter the vertical component at u=0.  Pure additive fields must
        # remain representable; any solution-generated additive sector will be
        # identified and handled later by the optimizer-level construction.
        # symGenMode is retained only for caller/API compatibility.
        kwargs.pop("symGenMode", None)
        return super()._cmpEval(points, **kwargs)

    def _createComponentFunctions(self):
        """
        Create the component-function module used to evaluate the base vector
        field v.

        This revision removes the regular-FCN creation path.  The non-polynomial
        backend is now KANDict, so the vector-field response is linear in the
        dictionary coefficient vector.  This is the representation needed for the
        finite-basis/nullspace route:

            a -> v_a -> pr^(k)v_a -> A pr^(k)v_a.

        Polynomial affine-in-u modules are still available for the analytic
        baseline.  Additive vertical components are retained in every branch.
        """
        P   = self.jetSpace.numInd
        Q   = self.jetSpace.numDep
        BSD = self.jetSpace.BSD

        if self._isLinearDE:
            if self._isUsePolynomial:
                scalingNet = mu.createPolynomialLinear(
                    inpDim=P,
                    outDim=BSD * Q if self._isFirstOrderDE else Q * Q,
                    degree=self._polyDegA,
                    isIncludeBias=True,
                    outHasBias=False,
                    initScale=1e-2
                )
                if self._isFirstOrderDE:
                    interceptNet = mu.createPolynomialLinear(
                        inpDim=P,
                        outDim=BSD,
                        degree=self._polyDegXi,
                        isIncludeBias=True,
                        outHasBias=False,
                        initScale=1e-2
                    )
                    xiNet = None
                else:
                    xiNet = mu.createPolynomialLinear(
                        inpDim=P,
                        outDim=P,
                        degree=self._polyDegXi,
                        isIncludeBias=True,
                        outHasBias=False,
                        initScale=1e-2
                    )
                    interceptNet = mu.createPolynomialLinear(
                        inpDim=P,
                        outDim=Q,
                        degree=self._polyDegA,
                        isIncludeBias=True,
                        outHasBias=False,
                        initScale=1e-2
                    )

                self._neuralNet = _PolynomialAffineInUModule(
                    self._isFirstOrderDE,
                    self.jetSpace,
                    scalingNet,
                    xiNet=xiNet,
                    interceptNet=interceptNet
                )
            else:
                # KANDict affine-in-u branch.  Coefficient functions depend only
                # on independent variables x.  For order > 1, retain the full
                # affine vertical component phi(x,u)=A(x)u+b(x).
                if self._isFirstOrderDE:
                    scalingNet  = self._createKANDict(inpDim=P, outDim=BSD * Q)
                    intercepNet = self._createKANDict(inpDim=P, outDim=BSD)
                else:
                    scalingNet = self._createKANDict(inpDim=P, outDim=Q * Q)
                    # Full BSD output represents xi(x) followed by b(x).
                    intercepNet = self._createKANDict(inpDim=P, outDim=BSD)

                self._neuralNet = _AffineInUModule(
                    self._isFirstOrderDE,
                    self.jetSpace,
                    trunkNet=None,
                    scalingNet=scalingNet,
                    intercepNet=intercepNet
                )
        else:
            # General Lie point symmetry ansatz.  KANDict takes the base-space
            # coordinates (x,u) and returns all BSD vector-field components,
            # including any additive vertical part.
            self._neuralNet = self._createKANDict(inpDim=BSD, outDim=BSD)

        return self._cmpEval

    def _coeffParams(self):
        """
        Return the coefficient parameters defining the current linear dictionary.

        In the KANDict path, all trainable parameters are dictionary coefficients.
        In the retained polynomial baseline, the linear-layer weights are also the
        finite-basis coefficients.  Therefore, this generic parameter list is the
        correct coefficient vector for the response-matrix Jacobian.
        """
        params = [p for p in self.parameters()]
        if len(params) < 1:
            raise RuntimeError(
                f"{type(self).__name__} has no parameters from which a response matrix can be built."
            )
        return params

    def flatCoeff(self) -> torch.Tensor:
        """
        Return the combined flattened coefficient vector.

        The ordering is exactly the ordering induced by nn.Module.parameters().
        The generic responseMatrix(...) below uses the same parameter ordering, so

            self(points, evalOrder=s).reshape(-1)
                == self.responseMatrix(points, evalOrder=s) @ self.flatCoeff()

        whenever the component architecture is linear in these coefficients.
        """
        return torch.cat([
            p.reshape(-1)
            for p in self._coeffParams()
        ], dim=0)

    @torch.no_grad()
    def setFlatCoeff(self, flatCoeff: torch.Tensor):
        """
        Set the combined flattened coefficient vector.

        This is intentionally generic: the same nn.Module.parameters() ordering is
        used by flatCoeff() and responseMatrix(...).  After changing coefficients,
        the cached vector-field evaluation is invalidated.
        """
        offset = 0
        for p in self._coeffParams():
            n = p.numel()
            p.copy_(flatCoeff[offset:offset+n].view_as(p))
            offset += n

        if offset != flatCoeff.numel():
            raise ValueError(
                "Unexpected flatCoeff length in SymmetryGenerator.setFlatCoeff: "
                f"consumed {offset}, got {flatCoeff.numel()}."
            )

        self.invalidateLastEval()

    def responseMatrix(
        self,
        points: torch.Tensor,
        evalOrder: int=0,
        symGenMode: str=SYMGEN_MODE_FORBID,
        rowChunkSize: int=512,
        createGraph: bool=False,
        isDetach: bool=True,
        **kwargs
    ) -> torch.Tensor:
        """
        Dense response matrix for the current generator at any prolongation order.

        The columns follow the flattened coefficient-direction ordering exposed
        by flatCoeff().  For the fixed-dictionary architecture, each column is
        the sampled prolonged response produced by the corresponding unit
        coefficient direction.  Thus this routine constructs the response
        operator itself; it does not evaluate that operator on a particular
        coefficient vector.

        Computationally, the columns are extracted through the Jacobian of the
        sampled prolonged output with respect to those coefficient directions.
        Because the architecture is coefficient-linear, this Jacobian is fixed
        by the dictionary and the supplied points.

        This is not a training derivative.  It is only a uniform way of asking the
        existing VectorField/SymmetryGenerator machinery to construct the linear
        response operator.  Consequently, it automatically includes

            - direct KANDict modules,
            - affine-in-u wrappers,
            - retained additive vertical components,
            - and the full autograd-based prolongation for evalOrder >= 1.

        Args:
            points: samples of shape (B, >= required jet dimension).
            evalOrder: prolongation order whose response matrix is requested.
            symGenMode: retained for API compatibility.  Additive vertical
                components are no longer removed in either mode.
            rowChunkSize: number of output rows differentiated in one batched VJP
                call.  This avoids constructing a full output-by-output identity
                matrix at once.
            createGraph: whether the returned Jacobian chunks should keep higher
                derivative information.
            isDetach: detach the final matrix from autograd.  For the KANDict
                nullspace construction this should normally remain True.
        """
        if points.dim() != 2:
            raise ValueError(
                "points must be a rank-2 tensor of shape (batchSize, D); "
                f"got {tuple(points.shape)}."
            )
        if evalOrder > self.jetSpace.order:
            raise ValueError(
                f"evalOrder={evalOrder} exceeds jet-space order {self.jetSpace.order}."
            )
        if rowChunkSize is None or rowChunkSize < 1:
            raise ValueError("rowChunkSize must be a positive integer.")

        params  = self._coeffParams()
        reqStat = [p.requires_grad for p in params]

        try:
            # The response operator must be constructible even if the parent
            # Generators container temporarily put the module in evaluation mode
            # with requires_grad_(False).  We restore these flags below.
            for p in params:
                p.requires_grad_(True)

            # Force a fresh evaluation so that the returned graph is connected to
            # the current coefficient parameters and not to any stale cache.
            self.invalidateLastEval()
            y = self(
                points,
                evalOrder=evalOrder,
                isEnforceGen=True,
                symGenMode=symGenMode,
                **kwargs
            )
            yFlat   = y.reshape(-1)
            numRows = yFlat.numel()
            numCols = sum(p.numel() for p in params)

            chunks = []
            for stIdx in range(0, numRows, rowChunkSize):
                enIdx = min(stIdx + rowChunkSize, numRows)
                chSz  = enIdx - stIdx

                gradOut = yFlat.new_zeros((chSz, numRows))
                gradOut[:, stIdx:enIdx] = torch.eye(
                    chSz,
                    device=yFlat.device,
                    dtype=yFlat.dtype
                )

                grads = torch.autograd.grad(
                    outputs=yFlat,
                    inputs=params,
                    grad_outputs=gradOut,
                    create_graph=createGraph,
                    retain_graph=True,
                    allow_unused=True,
                    is_grads_batched=True,
                    materialize_grads=True
                )

                chunk = torch.cat([
                    g.reshape(chSz, -1)
                    for g in grads
                ], dim=1)

                if chunk.size(1) != numCols:
                    raise RuntimeError(
                        "Internal responseMatrix column-count mismatch: "
                        f"expected {numCols}, got {chunk.size(1)}."
                    )

                if isDetach:
                    chunk = chunk.detach()
                chunks.append(chunk)

            return torch.cat(chunks, dim=0).contiguous()

        finally:
            for p, req in zip(params, reqStat):
                p.requires_grad_(req)
            self.invalidateLastEval()

    def responseSpeedStats(
        self,
        points: torch.Tensor,
        evalOrder: int=0,
        eps: float=1e-12,
        isDetach: bool=True
    ):
        """
        Diagnostic function to detect abrupt changes within this generator:
            -rms: RMS of \Vert v^k \Vert, where k is sample index.
            -q50: First 50% quantile of sample collection \Vert v^k \Vert
            -q95: First 95% quantile of sample collection \Vert v^k \Vert
            -q99: First 99% quantile of sample collection \Vert v^k \Vert
            -max: Maximum of sample collection \Vert v^k \Vert
            -q99_over_q50: q_99 / (q50 + epsilon)
            -max_over_q50: mx / (q50 + epsilon)
            -finite_fraction: 1 / S sum_k \Vert v^k \Vert, k=1,...,S
        """
        res = self(points, evalOrder=evalOrder)

        if isDetach:
            res = res.detach()

        speed = torch.linalg.vector_norm(res, ord=2, dim=-1)

        finiteMask     = torch.isfinite(speed)
        finiteFraction = finiteMask.to(speed.dtype).mean()

        speed = speed[finiteMask]

        if speed.numel() < 1:
            nan = torch.tensor(float("nan"), device=res.device, dtype=res.dtype)
            return {
                "rms": nan,
                "q50": nan,
                "q95": nan,
                "q99": nan,
                "max": nan,
                "q99_over_q50": nan,
                "max_over_q50": nan,
                "finite_fraction": finiteFraction
            }

        q50 = speed.quantile(0.50)
        q95 = speed.quantile(0.95)
        q99 = speed.quantile(0.99)
        mx  = speed.max()
        rms = torch.sqrt(speed.pow(2).mean())

        return {
            "rms": rms,
            "q50": q50,
            "q95": q95,
            "q99": q99,
            "max": mx,
            "q99_over_q50": q99 / q50.clamp_min(eps),
            "max_over_q50": mx / q50.clamp_min(eps),
            "finite_fraction": finiteFraction
        }

    @property
    def isLinearDE(self):
        return self._isLinearDE

    @property
    def isFirstOrderDE(self):
        return self._isFirstOrderDE

    @property
    def isUsePolynomial(self):
        return self._isUsePolynomial

    @property
    def kanGridSize(self):
        return self._kanGridSize

    @property
    def kanSplineOrder(self):
        return self._kanSplineOrder

    @property
    def kanGridRange(self):
        return self._kanGridRange

    @property
    def kanFeatureOrder(self):
        return self._kanFeatureOrder

    @property
    def kanIncludeConst(self):
        return self._kanIncludeConst

    @property
    def kanIncludeLinear(self):
        return self._kanIncludeLinear

    @property
    def kanIncludeSplines(self):
        return self._kanIncludeSplines

    @property
    def isUseKANDict(self):
        return not self._isUsePolynomial

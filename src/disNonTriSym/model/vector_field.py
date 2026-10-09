from abc import ABC, abstractmethod
from typing import Callable, Union
from functools import wraps
import torch
import torch.nn as nn
from torchdiffeq import odeint
import numpy as np

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.model import model_utils as mu

class VectorField(ABC, nn.Module):
    """
    Abstract base class for a vector field. Subclasses must implement '_createComponentFunctions'.

    Attributes:
        -_lastEvalPnt (torch.Tensor): Batch of points at which the vector field is last evaluated.
        -_lastEvalReqGr (bool): Flag that indicates whether the last evaluation requires computational graph.
        -_cacheResult (torch.Tensor): Cached vector field's value to avoid unnecessary calculation.
    @note In any comment in this class, 'D' refers to the dimension of the input, while 
        'BSD' does to the dimension of the base space specified by the '_jetSpace' field.
    @note Never compute any dimension-related data. Always use '_jetSpace' field for the current 
        state to consider any 'prolongation'.
    """
    def __init__(self, name: str, jetSpace: JetSpace, rescaleParam: torch.Tensor=None):
        super().__init__()
        self._name         = name
        self._jetSpace     = jetSpace
        self._rescaleParam = rescaleParam
        self._ncCum        = np.cumsum(jetSpace.numCoords)
        assert ( 
            rescaleParam is None or 
            (rescaleParam.dim() == 1 and rescaleParam.size(0) == jetSpace.numDep)
        ), \
        (
            f"'rescaleParam' argument should be one dimensional and it should have "
            f"{jetSpace.numDep} elements, which is the number of dependent variables!"
        )
        # Internal use
        self._cmpFuncs          = self._createComponentFunctions()
        self._lastEvalPnt       = None
        self._lastEvalOrder     = -1
        self._lastEvalReqGr     = False
        self._cacheResult       = None
        self._cacheCndNum       = None
        self._isComputePrCndNum = False

    @abstractmethod
    def _createComponentFunctions(self):
        """
        Abstract method to create the callable component functions of the vector field.
        Returns:
            Callable: A function that computes the vector field at given points.
        """
        raise NotImplementedError('_createComponentFunctions should be implemented in subclasses')

    @staticmethod
    def vmapCmpEqual(x: torch.Tensor, y: torch.Tensor):
        return x.shape == y.shape and torch.all(x == y)

    def _isGenNewOutput(
        self, 
        points: torch.Tensor, 
        evalOrder: int, 
        isComputePrCndNum: bool, 
        **kwargs
    ):
        """
        Decides on whether "_prolong" is called or not
        """
        cnd = (
            self._lastEvalPnt is None or not 
            (
                VectorField.vmapCmpEqual(self._lastEvalPnt, points) and
                # torch.equal(self._lastEvalPnt, points) and 
                self._lastEvalReqGr == points.requires_grad and  
                self._lastEvalOrder >= evalOrder and 
                self._isComputePrCndNum == isComputePrCndNum
            )
        )
        return cnd

    def forward(
        self, 
        points: Union[torch.Tensor, np.ndarray], 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        **kwargs
    ):
        """
        Evaluates the vector field at the given points. Please avoid using in-place operations on 
        'points' variable to avoid any unintended result to be returned in the future calls!!!

        Args:
            points (torch.Tensor or np.ndarray): Input points of shape (B, D).
            evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, _jetSpace.order].
            isComputePrCndNum (bool): Flag indicating whether to compute the condition number of the 
                prolongation operator (if any prolongation takes place) (default: False).
        Returns:
            torch.Tensor: The vector field values at the points of shape (B, D).
        """
        if isinstance(points, np.ndarray):
            points = torch.tensor(points)
        # Validate evaluation order
        assert evalOrder <= self._jetSpace.order, \
        (
            "Order of prolongation cannot be greater than of the underlying jet-space"
        )
        evalOrder = self._jetSpace.order if evalOrder < 0 else evalOrder
        # Validate input dimension
        inpDim = self._ncCum[evalOrder+1]
        assert points.shape[-1] >= inpDim, \
        (
            f"Points to be evaluated should be of shape ({points.shape[0]}, >= {inpDim}), "
            f"but {points.shape} received!"
        )
        # Cache the result if necessary
        if isEnforceGen or self._isGenNewOutput(points, evalOrder, isComputePrCndNum, **kwargs):
            self._cacheResult = self._prolong(points, evalOrder, **kwargs)
            if isComputePrCndNum and evalOrder > 0:
                self._cacheCndNum = self._computeProlongationCN(
                    self._cacheResult[:, 0:self._jetSpace.BSD], 
                    self._cacheResult
                )
            # Update the status
            self._isComputePrCndNum = isComputePrCndNum
            self._lastEvalReqGr     = points.requires_grad
            self._lastEvalPnt       = points
            self._lastEvalOrder     = evalOrder

        # If the calculation is skipped due to being a lower order evaluation
        if self._lastEvalOrder > evalOrder:
            result = self._cacheResult[:, 0:self._ncCum[evalOrder+1]]
        else:
            result = self._cacheResult

        # Undo the "normalization w.r.t. training dataset statistics" if necessary
        if isUnnormalized:
            return result * self._genRescaleParam()
        else:
            return result

    def _genRescaleParam(self):
        assert self._rescaleParam is not None, \
        (
            f"If unnormalization is planned to use, the user should specify "
            f"rescaling parameter for the current dataset!"
        )
        rscPar = self._rescaleParam
        if self._lastEvalOrder > 0:
            rscPar = [rscPar]
            for i in range(self._lastEvalOrder):
                numCoords = self._jetSpace.numCoords[i+2]
                repCnt    = numCoords // self._jetSpace.numDep
                rscPar_o  = self._rescaleParam.repeat(repCnt, 1)
                rscPar_o  = rscPar_o.t().contiguous().view(-1)
                rscPar.append(rscPar_o)
            rscPar = torch.concatenate(rscPar)
        D_o    = np.sum(self._jetSpace.numCoords[:self._lastEvalOrder+2])
        numDep = D_o-self._jetSpace.numInd
        assert rscPar.size(0) == numDep, \
        (
            f"Rescaling parameter size does not match the number of dependent variables"
        )
        rscPar = torch.concatenate([torch.ones((self._jetSpace.numInd)), rscPar])
        return rscPar.unsqueeze(0) # (1, D_o)

    def _computeProlongationCN(self, v: torch.Tensor, prolongedV: torch.Tensor):
        """
        Args:
            v (torch.Tensor): (B, BSD)
            prolongedV (torch.Tensor): (B, D_o)
        """
        D_o   = prolongedV.size(-1)
        func  = torch.sum(prolongedV, dim=0)
        prJac = torch.autograd.grad(
            outputs=func, # (D_o) 
            inputs=v, # (B, BSD) 
            grad_outputs=torch.eye(D_o).to(v.device),
            create_graph=True, 
            retain_graph=True, 
            allow_unused=True, 
            is_grads_batched=True, # First dim of 'points' is batch
            materialize_grads=True
        )[0]  # Shape (F, B, BSD)
        prJac   = prJac.detach().permute(1, 0, 2).contiguous() # (B, F, BSD)
        _, S, _ = torch.linalg.svd(prJac)  # Batched SVD
        cndNum = S.max(dim=-1).values / (S.min(dim=-1).values + 1e-8)  # Shape (B)
        return cndNum        

    def _prolong(self, points: torch.Tensor, evalOrder: int, **kwargs):
        """
        Args: 
            points (torch.Tensor): Points to evaluate the (prolonged) vector field of 
                shape (B, D).
            evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, self._jetSpace.order].
        """
        if evalOrder < 1:
            return self._cmpFuncs(points, **kwargs) # (B, BSD)
        gradStat = points.requires_grad
        points.requires_grad_(True)
        cmpFuncs = self._cmpFuncs(points, **kwargs) # (B, BSD)
        pDs  = self._jetSpace.parRelIdx
        B    = points.size(0)
        P    = self._jetSpace.numInd
        Q    = self._jetSpace.numDep
        cRep = self._jetSpace.prSpCntRep[Q:] # Skip dependent coords, which are all 'None'
        # Initialize the algorithm for the first order component functions
        x     = list(range(P))
        xi    = cmpFuncs[:, 0:P] # (B, P)
        phi   = cmpFuncs[:, P:P+Q] # (B, Q)
        du_dx = points[:, P+Q:P+Q+P*Q] # (B, P*Q)
        du_dx = du_dx.view(-1, Q, P)
        # Observe that 'phi' and 'xi' are linked to 'points'. Although, 'du_dx' is a slice of 
        # 'points' its contribution to the 'mainTerm (charateristics)' causes a flow through 'du_dx' back 
        # to 'points'.
        mainTerm = (
            phi- # (B, Q)
            torch.matmul(
                du_dx, # (B, Q, P)
                xi.unsqueeze(-1) # (B, P, 1)
            ).squeeze(-1) # (B, Q)
        ) # (B, Q) == (B, F_0) TODO: Change its name to "characteristics"
        cRepSt      = 0
        cRepEn      = 0
        newCmpFuncs = []
        for o in range(1, evalOrder+1):
            # a-) Calculate the total derivative of the current 'mainTerm':
            # a/1-) Note that, the 'mainTerm' depends on the first order derivatives. Therefore, 
            # we should include both dependent coords 'u' and their first order derivatives, 
            # as the fiber coordinates, e.g. for o=1, leading to 1:o+2 => [1,3). Note that, 
            # 'mainTerm' is linked to 'points'. Therefore, the total derivative could only be taken 
            # w.r.t. 'points' and we send slice indices for independent coords 'x' and 
            # fiber coordinates 'fiber', rather than the actual slices themselves.
            Fi    = np.sum(self._jetSpace.numCoords[1:o+2]) # (Fi)
            fiber = list(range(P, P+Fi))
            # a/2-) Prepare the one-higher-order-derivatives (HOD). In this case, we extract 
            # slices of 'points', b/c HOD terms will be multiplied with the result of 
            # 'torch.autograd.grad' and hence, the result is still linked to 'points'.
            numHOD = self._jetSpace.numCoords[1+o] # (# of coordinates) in the current highest order
            if o == self._jetSpace.order:
                # Add superfluous fiber coordinates for the one-higher-order derivatives of the highest 
                # order, because they will eventually be eliminated, thanks to the prolongation equation.
                HOD = points[:, pDs].view(-1, Fi-numHOD, P) # (B, Fi-numHOD, P)
                spr = torch.ones(B, numHOD, P).to(points.device) # (B, numHOD, P)
                HOD = torch.concatenate([HOD, spr], dim=1) # (B, Fi, P)
            else:
                HOD = points[:, pDs[0:Fi*P]].view(-1, Fi, P) # (B, Fi, P)
            # a/3-) Calculate the total derivative
            DTerm = mu.D(mainTerm, points, x, fiber, HOD) # (B, F_{o-1}, P)
            DTerm = DTerm.view(B, Q, *([P]*o)) # (B, Q, P^o)
            # b-) Calculate newly emerging component functions at order 'o':
            # b/1-) Compute \sum_i \xi^i u_{o,i}
            xi_Uoi = torch.matmul(
                HOD[:, Fi-numHOD:, :], # (B, numHOD, P)
                xi.unsqueeze(-1) # (B, P, 1)
            ).squeeze(-1).view(B, Q, -1) # (B, Q, #J_o), #J_o=# of non-decreasing pd-idx of order 'o'
            # b/2-) We do not require all partial derivatives, b/c they commute!
            cRepEn    = cRepEn+int(numHOD/Q) # Counter-rep. just indexes 'J' into the domain variables 'x'.
            selectIdx = torch.tensor(cRep[cRepSt:cRepEn], dtype=torch.int64).t_() # (o, cRepEn-cRepSt)
            D_oOfMain = DTerm[:, :, *selectIdx].contiguous() # (B, Q, #J_o)
            # b/3-) phi_o = D_o(mainTerm)+xi_Uoi
            cmpFuncs_o = D_oOfMain + xi_Uoi # (B, Q, #J_o)
            cmpFuncs_o = cmpFuncs_o.view(B, -1) # (B, Q*#J_o)
            newCmpFuncs.append(cmpFuncs_o)
            # c-) Prepare for the next order:
            # New 'mainTerm' will include all derived functions
            mainTerm = DTerm.view(B, -1) # (B, F_o), F_o=Q*P^o
            cRepSt   = cRepEn
        # End of 'for o in range(1, order+1)'
        # Concatenate all new component functions to the one on the base manifold
        newCmpFuncs = torch.concatenate([cmpFuncs, *newCmpFuncs], dim=-1) # (B, D)
        # Restore the 'requires_grad' state
        points.requires_grad_(gradStat)
        return newCmpFuncs

    def invalidateLastEval(self):
        self._lastEvalPnt       = None
        self._lastEvalOrder     = -1
        self._lastEvalReqGr     = False
        self._cacheResult       = None
        self._cacheCndNum       = None
        self._isComputePrCndNum = False

    @property
    def lastEvalPnt(self):
        return self._lastEvalPnt

    @property
    def lastEvalOrder(self):
        return self._lastEvalOrder

    @property
    def lastEvalReqGr(self):
        return self._lastEvalReqGr

    @property
    def cacheCndNum(self):
        return self._cacheCndNum

    @property
    def name(self):
        return self._name

    @property
    def jetSpace(self):
        return self._jetSpace

    @property
    def rescaleParam(self):
        return self._rescaleParam

    # ####################################################################### #
    # ##############################API-Methods############################## #
    # ####################################################################### #
    def characteristic(
        self, 
        points: torch.Tensor=None, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        customWhitener: Callable=None, 
        **kwargs
    ):
        """
        Args:
            points (torch.Tensor): Batch of points of shape (B, D) to calculate the characteristics 
                of this vector field (default: None). 
        Returns: 
            torch.Tensor: Characteristics of this vector field at 'points'. It is of shape (B, Q).
        """
        assert self._jetSpace.order >= 1, \
        (
            f"Jet space order should be >= 1 to calculate the characteristic of a vector "
            f"field."
        )
        if points is None:
            points = self._lastEvalPnt
        P      = self._jetSpace.numInd
        Q      = self._jetSpace.numDep
        stIdx  = P + Q
        enIdx  = stIdx + Q * P
        du_dx  = points[:, stIdx:enIdx] # (B, Q*P)
        du_dx  = du_dx.view(-1, Q, P) # (B, Q, P)
        res    = self(points, evalOrder=0, isEnforceGen=isEnforceGen, isUnnormalized=isUnnormalized, **kwargs) # (B, BSD)
        if not (customWhitener is None):
            res = customWhitener(res)
        xi  = res[:, 0:P] # (B, P)
        phi = res[:, P:P+Q] # (B, Q)
        # Calculate the 'characteristics'
        characteristics = (
            phi - # (B, Q)
            torch.bmm(
                du_dx,           # (B, Q, P)
                xi.unsqueeze(-1) # (B, P, 1)
            ).squeeze(-1) # (B, Q)
        ) # (B, Q)
        return characteristics

    def norm(
        self, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        **kwargs
    ):
        """
        Args:
            points (torch.Tensor): Batch of points of shape (B, D) to measure this vector field 
                (default: None).
            evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, _jetSpace.order].
        Returns: 
            The norm of the vector field evaluated at 'self._lastEvalPnt'. The 
            default norm is ell_2. Override it to implement a different norm.
        """
        if points is None:
            points = self._lastEvalPnt
        return torch.norm(
            self(points, evalOrder=evalOrder, isEnforceGen=isEnforceGen, isUnnormalized=isUnnormalized, **kwargs), 
            dim=-1, 
            p=2
        )

    def generateIntegralCurves(
        self,
        timeInterval,
        startingPoints,
        method="dopri5",
        steps=100,
        evalOrder=0,
        isUnnormalized=False,
        isPadMissingVel=True, 
        odeintOptions=None, 
        isUnitNorm=False,
        unitNormTol=1.0e-12,
        **kwargs
    ):
        """
        Generates integral curves of the vector field.

        Args:
            timeInterval: Pair/list/tuple/tensor (eps0, eps1).
            startingPoints: Tensor/array of shape (I, D_state).
            method: torchdiffeq method.
            steps: Number of saved curve samples.
            evalOrder:
                0  -> base/fiber vector field;
                1  -> first prolongation;
                2  -> second prolongation;
                -1 -> full jet-space order.
            isUnnormalized:
                Whether to unnormalize generator outputs.
            isPadMissingVel:
                If True and the evaluated generator has fewer components than
                startingPoints, pad the missing velocity components by zero.
                This lets one pass 13-D points but integrate only the 4-D
                base/fiber part, carrying the remaining jet coordinates unchanged.
            **kwargs:
                Extra generator-specific arguments.

        Returns:
            Tensor of shape (I, steps, D_state).
        """
        if isinstance(startingPoints, np.ndarray):
            startingPoints = torch.tensor(startingPoints)

        assert startingPoints.is_floating_point(), (
            "Integral-curve starting points must be floating-point tensors."
        )

        evalOrderEff = self._jetSpace.order if evalOrder < 0 else evalOrder
        assert evalOrderEff <= self._jetSpace.order, (
            "Order of prolongation cannot be greater than that of the underlying jet-space."
        )

        y0      = startingPoints.detach().clone()
        D_state = y0.size(-1)

        D_eval = self._ncCum[evalOrderEff + 1]
        assert D_state >= D_eval, (
            f"startingPoints has dimension {D_state}, but evalOrder={evalOrder} "
            f"requires at least {D_eval} coordinates."
        )

        t = torch.linspace(
            float(timeInterval[0]),
            float(timeInterval[1]),
            int(steps),
            device=y0.device,
            dtype=y0.dtype,
        )

        def odefunc(t, y):
            stagePoints = y.detach().clone()

            try:
                if evalOrderEff > 0:
                    with torch.enable_grad():
                        v = self(
                            stagePoints,
                            evalOrder=evalOrder,
                            isEnforceGen=True,
                            isUnnormalized=isUnnormalized,
                            **kwargs
                        )
                else:
                    with torch.no_grad():
                        v = self(
                            stagePoints,
                            evalOrder=evalOrder,
                            isEnforceGen=True,
                            isUnnormalized=isUnnormalized,
                            **kwargs
                        )

                if v.size(-1) < D_state:
                    if not isPadMissingVel:
                        raise RuntimeError(
                            "Generator returned fewer velocity components than the "
                            "ODE state dimension. Either lower the state dimension "
                            "or set isPadMissingVel=True."
                        )

                    pad = torch.zeros_like(stagePoints[..., v.size(-1):])
                    v   = torch.cat([v, pad], dim=-1)

                elif v.size(-1) > D_state:
                    raise RuntimeError(
                        "Generator returned more velocity components than the ODE state. "
                        f"Got velocity dimension {v.size(-1)} for state dimension {D_state}."
                    )

                # Optional visualization-only speed control.
                # This changes the flow parameterization, not the orbit geometry,
                # wherever the rescaling factor is positive.
                vNorm = None

                if isUnitNorm:
                    vNorm    = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
                    isMoving = vNorm > unitNormTol

                    v = torch.where(
                        isMoving,
                        v / vNorm.clamp_min(unitNormTol),
                        torch.zeros_like(v)
                    )

                return v.detach()

            finally:
                self.invalidateLastEval()

        odeintOptions = {} if odeintOptions is None else dict(odeintOptions)
        curves        = odeint(
            odefunc,
            y0,
            t,
            method=method,
            options=odeintOptions
        ) # Shape (steps, I, D)

        return curves.permute(1, 0, 2).contiguous()

    def _checkInputForAction(self, **kwargs):
        points    = kwargs['points'] if 'points' in kwargs else None
        pointsVal = kwargs.pop('points', None)
        if self._lastEvalPnt is None and points is None:
            raise ValueError("Vector field requires points to be evaluated!.")
        if points is None:
            points = self._lastEvalPnt
        if not points.requires_grad:
            raise RuntimeError("Input points must have requires_grad=True for vector field .")
        #  Do further sanity checks and cache the evaluation
        self(points, **kwargs)
        kwargs['points'] = pointsVal

    @staticmethod # TODO: Do it like in '_prolong' and remove this wrapper
    def requireInputForAction(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            self._checkInputForAction(**kwargs)
            return func(self, *args, **kwargs)
        return wrapper

    @requireInputForAction
    def actOnEqn(
        self, 
        eqn: Equation, 
        points: torch.Tensor = None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        customWhitener: Callable=None, 
        **kwargs
    ):
        """
        The result of this vector field's action on the specified equation system.

        Args:
            eqn (disNonTriSym.eqn.equation.Equation): Equation system to be acted upon.
            points (torch.Tensor): Batch of points of shape (B, D) to measure the action of 
                this vector field on the specified 'eqn' (default: None).
            evalOrder (int): User's should specify 'eqn.originalJS.order', unless they require 
                any higher order for some other reason.
        Returns:
            (bool, torch.Tensor): (
                Flag that indicates whether '_lastEvalPnt' field is updated, 
                A tensor of shape (B, E) representing the action of this vector field
            )
        """
        assert eqn.originalJS.order == self._lastEvalOrder, \
        (
            f'Evaluation order should be equal to of original DE system!'
        )
        jac = eqn.jacobian(points, createGraph=True) # (B, E, D) TODO: Convert "createGraph" into an argument
        v   = self(
            points, 
            evalOrder=self._lastEvalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            **kwargs
        ) # (B, D)
        if not (customWhitener is None):
            v = customWhitener(v) # TODO: Change it into a global 'v-modifier' across all functions
        # Calculate the cost normalized by norm of the relevant coordinates
        actResult = torch.einsum("bd,bed->be", v, jac) # (B, E)
        return (False, actResult) # TODO: Handle "isRetAc"

    @requireInputForAction
    def actOn(
        self, 
        otherVecFi, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        **kwargs
    ):
        """
        Acts on one or more vector fields in a batch-based manner. If it is a tensor of shape (O, B, D_o), 
        then it is assumed to be the result of a previous action between vector fields and a further 
        application is conducted on this result by this vector field.

        Args:
            otherVecFi (list[VectorField] or VectorField or torch.Tensor): Vector field(s) to act on.
            points (torch.Tensor): Batch of points of shape (B, D) to measure the action of 
                this vector field on the specified set of vector fields (default: None).
            evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, _jetSpace.order].
        Returns:
            torch.Tensor: The result of the action of shape (O, B, D).
        """
        evalOrder = self._lastEvalOrder
        points    = self._lastEvalPnt
        B, _      = points.size()
        D_o       = np.sum(self._jetSpace.numCoords[:evalOrder+2])
        if not isinstance(otherVecFi, torch.Tensor):
            if not isinstance(otherVecFi, list):
                otherVecFi = [otherVecFi]
            O = len(otherVecFi)
            # Evaluate all vector fields in a batch
            otherCmps = torch.stack(
                [
                    vf(points, evalOrder=evalOrder, isEnforceGen=isEnforceGen, isUnnormalized=isUnnormalized, **kwargs) 
                    for vf in otherVecFi
                ], 
                dim=0
            )  # Shape (O, B, D_o)
        else:
            O = otherVecFi.size(0)
            assert otherVecFi.size(1) == B and otherVecFi.size(2) == D_o, \
            (
                f"The result of a previous action's batch size and output dimension "
                f"should match batch size and output dimension of this vector field resp. "
                f"to have it acted on this result properly"
            )
        otherCmps = torch.sum(otherVecFi, dim=1).view(-1) # (OxD_o)

        # WARNING: There is no connection loss with the computational graph, b/c we use 'self._lastEvalPnt'.
        # Compute gradients in batch
        grads = torch.autograd.grad(
            outputs=otherCmps, # (OxD_o)
            inputs=points, # (B, D)
            grad_outputs=torch.eye(O*D_o).to(points.device), 
            create_graph=True, 
            retain_graph=True, 
            allow_unused=True, 
            is_grads_batched=True, 
            materialize_grads=True
        )[0]  # Shape (OxD_o, B, D)
        grads = grads[..., :D_o] # (OxD_o, B, D_o)
        v     = self(
            points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            **kwargs
        ) # (B, D_o)
        # Action: Dot product of self(points) with grads along the emerging gradient direction
        result = torch.einsum("bd,obd->ob", v, grads)  # Shape (OxD_o, B)
        return result.view(O, D_o, B).permute(0, 2, 1).contiguous() # (O, B, D_o)

    @requireInputForAction
    def bracket(
        self, 
        otherVecFi, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        **kwargs
    ):
        """
        Computes the Lie bracket [self, otherVecFi] in a batch-based manner.

        Args:
            otherVecFi (list[VectorField] or VectorField): Vector field(s) for the Lie bracket.
            points (torch.Tensor): Batch of points of shape (B, D) to compute the Lie bracket 
                between this vector field and the specified set of vector fields (default: None).
            evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, _jetSpace.order].
        Returns:
            torch.Tensor: The Lie bracket result of shape (O, B, D).
        """
        evalOrder = self._lastEvalOrder
        points    = self._lastEvalPnt
        if not isinstance(otherVecFi, list):
            otherVecFi = [otherVecFi]
        B, _ = points.size()
        O    = len(otherVecFi)
        D_o  = np.sum(self._jetSpace.numCoords[:evalOrder+2])
        # Evaluate all vector fields
        v1 = self(
            points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            **kwargs
        )  # Shape (B, D_o)
        v2 = torch.stack(
            [
                vf(points, evalOrder=evalOrder, isEnforceGen=isEnforceGen, isUnnormalized=isUnnormalized, **kwargs) 
                for vf in otherVecFi
            ], 
            dim=0
        )  # Shape (O, B, D_o)
        # WARNING: There is no connection loss with the computational graph, b/c
        # we use 'self._lastEvalPnt'.
        # Compute gradients of v2 with respect to the point
        gradsV2 = torch.autograd.grad(
            outputs=torch.sum(v2, dim=1).view(-1), # (OxD_o) 
            inputs=points,
            grad_outputs=torch.eye(O*D_o).to(points.device),
            create_graph=True, 
            retain_graph=True, 
            allow_unused=True, 
            is_grads_batched=True, # First dim of 'points' is batch
            materialize_grads=True
        )[0]  # Shape (OxD_o, B, D)
        gradsV2 = gradsV2[..., :D_o].view(-1, D_o, B, D_o) # (O, D_o, B, D_o)
        # Compute gradients of v1 with respect to the point
        gradsV1 = torch.autograd.grad(
            outputs=torch.sum(v1, dim=0), # (D_o)
            inputs=points, 
            grad_outputs=torch.eye(D_o).to(points.device),
            create_graph=True,
            retain_graph=True,
            allow_unused=True, 
            is_grads_batched=True, # First dim of 'points' is batch
            materialize_grads=True
        )[0]  # Shape (D_o, B, D)
        gradsV1 = gradsV1[..., :D_o] # (D_o, B, D_o)
        # Compute dot-products for the Lie bracket
        v1Actv2 = torch.einsum('bd,ocbd->obc', v1, gradsV2)  # Shape (O, B, D_o)
        v2Actv1 = torch.einsum('obd,cbd->obc', v2, gradsV1)  # Shape (O, B, D_o)
        # Lie Bracket: v1Actv2 - v2Actv1
        result = v1Actv2 - v2Actv1  # Shape (O, B, D_o)
        return result


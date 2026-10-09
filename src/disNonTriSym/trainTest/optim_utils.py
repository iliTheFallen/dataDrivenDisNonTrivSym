from typing import List, Union
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch import linalg as la
import torch.nn.functional as F
import torch.optim as torch_optim
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from qpth.qp import QPFunction, QPSolvers

from disNonTriSym.data import data_utils as du
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.cached_vecField import CachedVectorField
from disNonTriSym.model.generators import Generators


def softMin(tensor: torch.Tensor, temp: float=1e-2, dim: int=-1):
    return -temp * torch.logsumexp(-tensor / temp, dim=dim)

def projectOnto(x: torch.Tensor, subSpT: torch.Tensor, isToBeNormalized: bool = True) -> torch.Tensor:
    """
    Projects 'x' onto the subspace defined by 'subSpT', using QR.

    Args:
        x: (B, D)
        subSpT: (B, S, D)

    Returns:
        (B, D)
    """
    if isToBeNormalized:
        subSpT = F.normalize(subSpT, p=2.0, dim=-1) # (B, S, D)
    # Batch QR decomposition of subSpT (B, S, D)
    Q, _ = torch.linalg.qr(subSpT.transpose(1, 2), mode='reduced')  # (B, D, S)
    # Project x: xProj = Q @ (Q^T @ x)
    xProj = torch.bmm(
        Q, 
        torch.bmm(Q.transpose(1, 2), x.unsqueeze(-1))
    ).squeeze(-1)  # (B, D)
    return xProj

def resetAdamLikeGroup(
    optimizer: torch_optim.Optimizer,
    groupIdx: int,
    *,
    resetFirstMoment: bool=True,
    resetSecondMoment: bool=False,
    resetStep: bool=False
):
    group = optimizer.param_groups[groupIdx]

    for param in group["params"]:
        state = optimizer.state.get(param, None)
        if state is None:
            continue

        # First moment: directional momentum
        if resetFirstMoment and "exp_avg" in state:
            state["exp_avg"].zero_()

        # Second moment: coordinate-wise preconditioning
        if resetSecondMoment:
            if "exp_avg_sq" in state:
                state["exp_avg_sq"].zero_()

            # AMSGrad's maximum second moment belongs to the same history.
            if "max_exp_avg_sq" in state:
                state["max_exp_avg_sq"].zero_()

        if resetStep and "step" in state:
            if torch.is_tensor(state["step"]):
                state["step"].zero_()
            else:
                state["step"] = 0

def measureConflict(cost1: torch.Tensor, cost2: torch.Tensor, model: nn.Module):
    cost1Grad = torch.autograd.grad(cost1, model.parameters(), retain_graph=True, allow_unused=True)
    cost2Grad = torch.autograd.grad(cost2, model.parameters(), retain_graph=True, allow_unused=True)

    # Filter out None gradients (if some parameters are not used in the loss)
    cost1Grad = [g.detach() for g in cost1Grad if g is not None]
    cost2Grad = [g.detach() for g in cost2Grad if g is not None]

    # Compute dot product and vector norms
    dotProd   = sum((a * b).sum() for a, b in zip(cost1Grad, cost2Grad))
    norm1     = torch.sqrt(sum((a ** 2).sum() for a in cost1Grad))
    norm2     = torch.sqrt(sum((b ** 2).sum() for b in cost2Grad))
    gradAlign = dotProd / (norm1 * norm2 + 1e-8)
    return gradAlign  # in [-1, 1]

def applyEMAOnGrads(beta: float, prevGrad, model: nn.Module):
    isInitialization = True if prevGrad is None else False
    prevGrad         = {} if isInitialization else prevGrad
    with torch.no_grad():
        for p in model.parameters():
            if isInitialization:
                prevGrad[p] = p.grad.clone() 
            else:
                prevGrad[p] = beta * prevGrad[p] + (1 - beta) * p.grad
            # Replace the current gradient with the smoothed one
            p.grad.copy_(prevGrad[p])
    return prevGrad

def populateGradField(grads, model: nn.Module):
    for param, grad in zip(model.parameters(), grads):
        if grad is not None:
            param.grad = grad.clone()

def getGrads(parameters, isIncludeBias: bool=True):
    if not isinstance(parameters, list):
        parameters = list(parameters)
    weightGrads = [
        p.grad.detach() for p in parameters 
        if p.grad is not None and (isIncludeBias or p.ndimension() > 1)
    ]
    return weightGrads

def getGradNorm(parameters, normOrder=2, isIncludeBias=False):
    if not isinstance(parameters, list):
        parameters = list(parameters)
    if len(parameters) == 0:
        return 0.0
    """Computes the total gradient norm."""
    weightGrads = getGrads(parameters, isIncludeBias=isIncludeBias)
    if not weightGrads:
        return 0.0
    totalNorm = torch.norm(torch.stack([torch.norm(g, normOrder) for g in weightGrads]), normOrder)
    return totalNorm.item()

def perturbParams(parameters, grads=None, scaleFactor: float=1e-2, threshold=1e-4):
    """
    @author ChatGPT
    Applies perturbations proportional to the gradient norm, ensuring directionality is preserved.
    """
    if not isinstance(parameters, list):
        parameters = list(parameters)
    with torch.no_grad():
        for i, p in enumerate(parameters):
            if p.requires_grad:
                grad = grads[i] if grads else p.grad
                gradNorm = torch.norm(grad)
                if gradNorm < threshold:
                    noise = scaleFactor * grad / (gradNorm + 1e-8)  # Preserve direction, avoid div by zero
                    p.add_(noise)

def addSymGenCache(
    cacheId: int, 
    generators: Union[CachedVectorField, Generators], 
    dataLoader: DataLoader, 
    D: int, 
    device: torch.device, 
    genSubset: List[int]=None
):
    # Local function to add both data loaders
    def _innerAddToCache(
        gen:CachedVectorField, 
        origDL: DataLoader, 
        pertDL: DataLoader
    ):
        gen.addCache(
            cacheId, 
            origDL, 
            isUnnormalized=False, 
            device=device
        )
        gen.addCache(
            cacheId + 1, 
            pertDL, 
            isUnnormalized=False, 
            device=device
        )  
    # Split input data into solution-section and perturbed-solution-section datasets
    allData              = dataLoader.dataset[:] # (S, 2*D+1)
    (origData, pertData) = du.splitIntoOrig_Pert(allData, D, hasIdxDim=True)
    # Prepare in-memory data loader objects
    origDL = du.createTensorDL(origData, 100, dropLast=False, shuffle=False)
    pertDL = du.createTensorDL(pertData, 100, dropLast=False, shuffle=False)
    if isinstance(generators, CachedVectorField):
        _innerAddToCache(generators, origDL, pertDL)
    else:
        if not genSubset:
            for i in range(len(generators)):
                _innerAddToCache(generators[i], origDL, pertDL)
        else:
            for i in genSubset:
                _innerAddToCache(generators[i], origDL, pertDL)

def buildCosPairIndexMap(M: int, device=None):
    # Upper triangle pairs in the same order as triu_indices
    iAll, jAll = torch.triu_indices(M, M, offset=1, device=device)  # length K=M(M-1)/2
    flatIdxMap = torch.full((M, M), -1, dtype=torch.int64, device=device)
    flatIdxMap[iAll, jAll] = torch.arange(iAll.numel(), device=device)
    return flatIdxMap, iAll, jAll

def executedCosPairPositions(isExecuted: torch.Tensor, flatIdxMap: torch.Tensor):
    # isExecuted: (M,) bool
    execIdx = torch.nonzero(isExecuted, as_tuple=False).squeeze(-1)  # (N,)
    if execIdx.numel() < 2:
        return torch.empty(0, dtype=torch.int64, device=isExecuted.device)

    # all pairs among executed objectives (order: (a<b) in execIdx order)
    a, b = torch.triu_indices(execIdx.numel(), execIdx.numel(), offset=1, device=isExecuted.device)
    i    = execIdx[a]
    j    = execIdx[b]
    pos  = flatIdxMap[i, j]  # (N*(N-1)/2,)
    return pos

def printCosPair(
    cosPairs: Union[np.ndarray, torch.Tensor], 
    flatIdxMap: torch.Tensor, 
    iAll: torch.Tensor, 
    jAll: torch.Tensor, 
    prepend: str=""
):
    if prepend is None:
        prepend = ""

    with np.printoptions(formatter={'float': '{:.4e}'.format}):
        s   = int(iAll[0].item())
        msg = prepend + f"cc#{s+1}: ["
        for j, i in enumerate(iAll):
            i = int(i.item())
            if i == s:
                msg += f" {cosPairs[flatIdxMap[i, jAll[j]]]} "
            else:
                msg += f"]\n"
                s    = i
                msg += prepend + f"cc#{s+1}: [ {cosPairs[flatIdxMap[i, jAll[j]]]} "
        msg += f"]"
    return msg

# ##################################################################
# ######################## Pareto Optimizer ########################
# ##################################################################
# TODO: Not compatible with distributed training
PARETO_COSSIM_INV_VAL = 2.0

class ParetoOptimizer(object):
    """
    Multi-Gradient Descent Algorithm (MGDA-UB variant) with QP-based
    Pareto direction solver using qpth. Automatically excludes zero
    or near-zero gradients from consideration.
    """

    def __init__(
        self, 
        model, 
        isLogging: bool=True, 
        regEps: float=1e-4, 
        eps: float=1e-12, 
        threshold: float=1e-8, 
        device: torch.device=torch.device('cpu')
    ):
        self._model         = model
        self._device        = device
        self._isLogging     = isLogging
        self._regEps        = regEps
        self._eps           = eps
        self._threshold     = threshold
        self._alphaPrevCost = None
        self._alphaPrevCnst = None
        self._muAlpha       = 0.2
        # For logging
        self._cmbGradNorm  = None
        self._gradNorms    = None
        self._alpha        = None
        self._cosSim       = None
        self._projIFRStats = None
        self._noGradCnt    = 0

    # ---------------------------------------------------------------
    def _computeGradients(self, objectives: torch.Tensor, numObj: int):
        """
        Compute gradients for each objective w.r.t. model parameters.
        Returns:
            keptParams : list of parameters actually contributing gradients
            grads      : tensor of shape (numObj, totalParamDim)
        """
        paramList = [p for p in self._model.parameters() if p.requires_grad]

        gradsTuple = torch.autograd.grad(
            objectives,
            paramList,
            grad_outputs=torch.eye(numObj, device=objectives.device),
            is_grads_batched=True,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        flatList   = []
        keptParams = []
        for p, g in zip(paramList, gradsTuple):
            if g is None:
                continue
            keptParams.append(p)
            flatList.append(g.reshape(numObj, -1))

        if len(flatList) == 0:
            grads = None
            if self._isLogging:
                self._gradNorms = torch.zeros((numObj,), device=objectives.device)
        else:
            grads = torch.cat(flatList, dim=1)  # (numObj, totalDim)
            if self._isLogging:
                self._gradNorms = grads.detach().norm(p=2, dim=1)

        return keptParams, grads

    # ---------------------------------------------------------------
    def _filterZeroGradients(
        self, 
        grads: torch.Tensor, 
        rescalingCoeffs: torch.Tensor, 
        numObjectives: int, 
        numCnst: int
    ):
        """
        Remove any objective whose gradient norm is near zero.
        This prevents a single zero-gradient objective from dominating
        (i.e. making the convex hull contain the origin).
        """
        # Filter gradients
        gradNorms       = grads.norm(p=2, dim=1)
        mask            = gradNorms > self._threshold        
        filteredGrads   = grads[mask]
        rescalingCoeffs = rescalingCoeffs[mask]
        # Determine the remaining cost and constraint gradient groups
        if numCnst > 0:
            numCost  = numObjectives - numCnst
            numRCost = mask[0:numCost].sum()
            numRCnst = mask[numCost:].sum()
        else:
            numRCost = mask.sum()
            numRCnst = 0

        if numRCost > 0:
            costGrads = filteredGrads[0:numRCost]
        else:
            costGrads = None
        if numRCnst > 0:
            cnstGrads = filteredGrads[numRCost:]
        else:
            cnstGrads = None

        # Return all findings in order
        return (
            filteredGrads, 
            mask, 
            costGrads, 
            cnstGrads, 
            rescalingCoeffs
        )

    # ---------------------------------------------------------------
    def _isBadQPWarning(self, caughtWarnings):
        """
        Returns True if qpth emitted the 'inaccurate / potentially incorrect'
        style warning.
        """
        if len(caughtWarnings) == 0:
            return False

        fullMsg = " ".join(str(w.message).lower() for w in caughtWarnings)
        badKeys = [
            "inaccurate",
            "potentially incorrect",
            "residual is large",
            "infeasible",
            "difficult"
        ]
        return any(key in fullMsg for key in badKeys)

    def _fallbackAlpha(
        self,
        numObjectives: int,
        alphaPrev: torch.Tensor,
        device,
        dtype
    ):
        """
        Safe fallback for simplex weights.
        Preference:
          1) previous alpha if valid
          2) uniform alpha
        """
        if alphaPrev is not None:
            alphaPrev = alphaPrev.to(device=device, dtype=dtype)
            if alphaPrev.numel() == numObjectives and torch.isfinite(alphaPrev).all():
                s = alphaPrev.sum()
                if s > self._eps:
                    alphaPrev = torch.clamp(alphaPrev, min=0.0)
                    s = alphaPrev.sum()
                    if s > self._eps:
                        return alphaPrev / s

        return torch.full(
            (numObjectives,),
            1.0 / numObjectives,
            device=device,
            dtype=dtype
        )

    def _isBadAlpha(self, alpha: torch.Tensor):
        if alpha is None:
            return True
        if alpha.ndim != 1:
            return True
        if not torch.isfinite(alpha).all():
            return True
        s = alpha.sum()
        if s.abs() <= self._eps:
            return True
        return False

    def _isBadLambda(self, lam: torch.Tensor, expectedSize: int):
        if lam is None:
            return True
        if lam.ndim != 1:
            return True
        if lam.numel() != expectedSize:
            return True
        if not torch.isfinite(lam).all():
            return True
        return False

    # ---------------------------------------------------------------
    def _solveQP(self, grads: torch.Tensor, alphaPrev: torch.Tensor=None, mu: float=0.0):
        """
        grads: (numObjectives, D), assumed already normalized if desired
        alphaPrev: (numObjectives,) previous alpha on the SAME active objective set
        mu: temporal regularization coefficient

        Solves:
            min_{alpha in simplex} ||sum_i alpha_i g_i||^2 + mu ||alpha - alphaPrev||^2
        """
        device        = grads.device
        dtype         = grads.dtype
        numObjectives = grads.size(0)

        Qraw = grads @ grads.T

        if alphaPrev is None or mu <= 0.0:
            Q = 2.0 * Qraw + self._regEps * torch.eye(numObjectives, device=device, dtype=dtype)
            p = torch.zeros(numObjectives, device=device, dtype=dtype)
        else:
            alphaPrev = alphaPrev.to(device=device, dtype=dtype)
            Q = 2.0 * (Qraw + mu * torch.eye(numObjectives, device=device, dtype=dtype))
            Q = Q + self._regEps * torch.eye(numObjectives, device=device, dtype=dtype)
            p = -2.0 * mu * alphaPrev

        Q = 0.5 * (Q + Q.T)

        G = -torch.eye(numObjectives, device=device, dtype=dtype)
        h = torch.zeros(numObjectives, device=device, dtype=dtype)
        A = torch.ones(1, numObjectives, device=device, dtype=dtype)
        b = torch.ones(1, device=device, dtype=dtype)

        # ---------- First attempt ----------
        alpha      = None
        badWarning = False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                alpha = QPFunction(
                    verbose=0,
                    eps=1e-10,
                    maxIter=100,
                    notImprovedLim=20,
                    solver=QPSolvers.PDIPM_BATCHED
                )(Q, p, G, h, A, b).squeeze(0)
                badWarning = self._isBadQPWarning(caught)
        except Exception: # Hard failure mode
            alpha      = None
            badWarning = True

        # ---------- Retry once with stronger diagonal regularization ----------
        if badWarning or self._isBadAlpha(alpha):
            try:
                regBoost = 100.0 * self._regEps
                Q2       = Q + regBoost * torch.eye(numObjectives, device=device, dtype=dtype)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    alpha = QPFunction(
                        verbose=0,
                        eps=1e-10,
                        maxIter=200,
                        notImprovedLim=50,
                        solver=QPSolvers.PDIPM_BATCHED
                    )(Q2, p, G, h, A, b).squeeze(0)
                    badWarning = self._isBadQPWarning(caught)
            except Exception: # Hard failure mode
                alpha      = None
                badWarning = True

        # ---------- Final fallback ----------
        if badWarning or self._isBadAlpha(alpha):
            alpha = self._fallbackAlpha(
                numObjectives=numObjectives,
                alphaPrev=alphaPrev,
                device=device,
                dtype=dtype
            )

        alpha = torch.clamp(alpha, min=0.0)
        alpha = alpha / alpha.sum().clamp_min(self._eps)
        return alpha

    # ---------------------------------------------------------------
    def _getPrevAlphaActive(
        self, 
        numObjectives: int, 
        numCnst: int, 
        mask: torch.Tensor, 
        isCostMode: bool, 
        device, dtype
    ):
        if isCostMode:
            if self._alphaPrevCost is None or self._alphaPrevCost.numel() != numObjectives:
                return None
            alphaPrevFull = self._alphaPrevCost.to(device=device, dtype=dtype)
        else:
            if self._alphaPrevCnst is None or self._alphaPrevCnst.numel() != numObjectives:
                return None
            alphaPrevFull = self._alphaPrevCnst.to(device=device, dtype=dtype)

        numCost = numObjectives - numCnst if numCnst > 0 else numObjectives

        if isCostMode:
            activeMask = mask[:numCost]
            alphaPrev  = alphaPrevFull[:numCost][activeMask]
        else:
            activeMask = mask[numCost:]
            alphaPrev  = alphaPrevFull[numCost:][activeMask]

        if alphaPrev.numel() == 0:
            return None

        s = alphaPrev.sum()
        if s <= self._eps:
            alphaPrev = torch.full_like(alphaPrev, 1.0 / alphaPrev.numel())
        else:
            alphaPrev = alphaPrev / s

        return alphaPrev

    # ---------------------------------------------------------------
    def _projIntoFeasReg(self, d_0: torch.Tensor, cnstGrads: torch.Tensor):
        """
        Project the update direction onto the feasible cone defined by constraint gradients.
        If the projection QP is unreliable, return d_0 unchanged.
        """
        if cnstGrads is None or cnstGrads.numel() == 0:
            return d_0

        device = d_0.device
        dtype  = d_0.dtype

        d0_update = -d_0  # (D,)

        Gmat = cnstGrads
        viol = Gmat @ d0_update
        if torch.all(viol <= 1e-12):
            return d_0

        cnstGrads = cnstGrads / (torch.norm(cnstGrads, dim=1, keepdim=True) + self._eps)
        Gmat      = cnstGrads
        C         = Gmat.size(0)

        GGt = Gmat @ Gmat.T
        Q   = 0.5 * (GGt + GGt.T) + self._regEps * torch.eye(C, device=device, dtype=dtype)
        p   = -(Gmat @ d0_update).to(dtype)

        G_ineq = -torch.eye(C, device=device, dtype=dtype)
        h_ineq = torch.zeros(C, device=device, dtype=dtype)
        A_eq   = torch.empty((0, C), device=device, dtype=dtype)
        b_eq   = torch.empty((0,),   device=device, dtype=dtype)

        lam        = None
        badWarning = False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lam = QPFunction(
                    verbose=0,
                    eps=1e-10,
                    maxIter=100,
                    notImprovedLim=20,
                    solver=QPSolvers.PDIPM_BATCHED,
                )(Q, p, G_ineq, h_ineq, A_eq, b_eq).squeeze(0)
                badWarning = self._isBadQPWarning(caught)
        except Exception: # Hard failure mode
            lam        = None
            badWarning = True

        # Retry once with stronger regularization
        if badWarning or self._isBadLambda(lam, C):
            try:
                regBoost = 100.0 * self._regEps
                Q2 = Q + regBoost * torch.eye(C, device=device, dtype=dtype)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    lam = QPFunction(
                        verbose=0,
                        eps=1e-10,
                        maxIter=200,
                        notImprovedLim=50,
                        solver=QPSolvers.PDIPM_BATCHED,
                    )(Q2, p, G_ineq, h_ineq, A_eq, b_eq).squeeze(0)
                    badWarning = self._isBadQPWarning(caught)
            except Exception: # Hard failure mode
                lam        = None
                badWarning = True

        # Final fallback: do not project
        if badWarning or self._isBadLambda(lam, C):
            if self._isLogging:
                before = (Gmat @ d0_update).max()
                after  = before
                corr   = torch.tensor(0.0, device=device, dtype=dtype)
                r      = torch.tensor(0.0, device=device, dtype=dtype)
                self._projIFRStats = torch.stack([before, after, corr, r])
            return d_0

        lam         = torch.clamp(lam, min=0.0)
        dStarUpdate = d0_update - (Gmat.T @ lam)
        gStar       = -dStarUpdate

        if self._isLogging:
            before = (Gmat @ d0_update).max()
            after  = (Gmat @ dStarUpdate).max()
            corr   = (Gmat.T @ lam).norm()
            r      = corr / (d0_update.norm() + self._eps)
            self._projIFRStats = torch.stack([before, after, corr, r])

        return gStar

    # ---------------------------------------------------------------
    @staticmethod
    def _cosSimToLog(Q: torch.Tensor, mask: torch.Tensor):
        # Build the cosine similarity index for number of objectives (M)
        # before the gradient-filtration took place.
        Q    = Q.detach()
        N    = Q.size(0)
        i, j = torch.triu_indices(N, N, offset=1, device=Q.device)  # offset=1 excludes diagonal
        M    = mask.shape[0]
        if M > N:
            fullSize        = M * (M-1) // 2
            cosSimIdx, _, _ = buildCosPairIndexMap(M, device=Q.device)
            pos             = executedCosPairPositions(mask, cosSimIdx)
            cosSim          = torch.full((fullSize,), PARETO_COSSIM_INV_VAL, device=Q.device)
            # Place all similarities for the filtered objectives
            cosSim[pos] = Q[i, j]  # shape: (N*(N-1)//2)
        else:
            cosSim = Q[i, j]
        return cosSim

    @staticmethod
    def _noGradUpdate(trainableParams: List[torch.Tensor]):
        for p in trainableParams:
            p.grad = torch.zeros_like(p)

    def step(
        self, objectives: torch.Tensor, 
        cnstVals: torch.Tensor=None, 
        rescalingCoeffs: torch.Tensor=None, 
        tau: float=1e-6
    ):
        """
        Perform one Pareto optimization step:
        1. Compute per-objective gradients.
        2. Filter out near-zero gradients.
        3. Solve QP for optimal combination weights.
        4. Project onto feasible region.
        5. Combine gradients.
        6. Assign to model parameters.
        """
        numObjectives = objectives.size(0)
        if cnstVals is None or cnstVals.numel() == 0:
            numCnst = 0
        else:
            numCnst = cnstVals.shape[0]

        if rescalingCoeffs is None:
            rescalingCoeffs = torch.ones(
                (numObjectives,),
                device=objectives.device,
                dtype=objectives.dtype
            )

        # Find trainable parameter set and calculate gradients w.r.t. them
        trainableParams, grads = self._computeGradients(objectives, numObjectives)
        if grads is None:
            if self._isLogging:
                self._alpha       = torch.zeros(numObjectives, device=objectives.device)
                self._cmbGradNorm = torch.tensor(0., device=objectives.device)
                self._cosSim      = None
            with warnings.catch_warnings():
                warnings.simplefilter("always") # Print every time it is executed
                warnings.warn("!!Pareto optimization step ends with no-gradient!!")
            ParetoOptimizer._noGradUpdate(trainableParams)
            return False

        # Filter out vanishing gradients
        (
            filteredGrads, 
            mask, 
            costGrads, 
            cnstGrads, 
            rescalingCoeffs
        ) = self._filterZeroGradients(grads, rescalingCoeffs, numObjectives, numCnst)
        numRObjectives = filteredGrads.size(0)
        if numRObjectives == 0:
            if self._isLogging:
                self._alpha       = torch.zeros(numObjectives, device=objectives.device)
                self._cmbGradNorm = torch.tensor(0., device=objectives.device)
                self._cosSim      = None
            self._noGradCnt += 1
            if self._noGradCnt % 10 == 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("always") # Print every time it is executed
                    warnings.warn("!!All gradient magnitudes are lower than specified threshold!!")
            ParetoOptimizer._noGradUpdate(trainableParams)
            return False

        # Measure cosine similarities between different costs/constraints.
        if self._isLogging and numRObjectives > 1:
            grads = filteredGrads.detach()
            grads = grads / (torch.norm(grads, dim=1, keepdim=True) + self._eps)
            Qraw  = grads @ grads.T
            self._cosSim = ParetoOptimizer._cosSimToLog(Qraw, mask)
        else:
            self._cosSim = None

        # ---------------------------------------------------------------
        # Select the objective group used for this update.
        #
        # In feasibility-priority mode, use only constraints that are:
        #   1) currently violated, and
        #   2) retained after zero-gradient filtering.
        # ---------------------------------------------------------------
        numCostFull = numObjectives - numCnst if numCnst > 0 else numObjectives

        costMaskFull = mask[:numCostFull]
        cnstMaskFull = mask[numCostFull:] if numCnst > 0 else None

        numRCost = int(costMaskFull.sum().item())

        # rescalingCoeffs has already been filtered by `mask`;
        # retained costs come first, followed by retained constraints.
        costRscCoeffs = rescalingCoeffs[:numRCost]
        cnstRscCoeffs = rescalingCoeffs[numRCost:]

        # `modeMask` records precisely which original objectives participate
        # in the current QP/update. It must be used for alpha bookkeeping.
        modeMask = torch.zeros_like(mask)

        hasViolatedConstraint       = False
        hasUsableViolatedConstraint = False
        stalledViolatedMask         = None
        violatedActiveMask          = None

        if numCnst > 0:
            # Assumption: cnstVals[j] > tau means constraint j is violated.
            violatedFullMask      = cnstVals > tau
            hasViolatedConstraint = bool(violatedFullMask.any().item())

            # Constraints retained after gradient-norm filtering.
            activeCnstVals = cnstVals[cnstMaskFull]

            if activeCnstVals.numel() > 0:
                violatedActiveMask = activeCnstVals > tau
                hasUsableViolatedConstraint = bool(
                    violatedActiveMask.any().item()
                )
            else:
                violatedActiveMask = torch.zeros(
                    (0,),
                    dtype=torch.bool,
                    device=objectives.device
                )

            # Violated constraints whose gradients were filtered out.
            stalledViolatedMask = violatedFullMask & (~cnstMaskFull)

        if hasViolatedConstraint:
            # -----------------------------------------------------------
            # Constraint-priority mode
            # -----------------------------------------------------------
            if not hasUsableViolatedConstraint:
                if self._isLogging:
                    self._alpha = torch.zeros(
                        numObjectives,
                        device=objectives.device,
                        dtype=objectives.dtype
                    )
                    self._cmbGradNorm = torch.tensor(
                        0.0,
                        device=objectives.device,
                        dtype=objectives.dtype
                    )

                with warnings.catch_warnings():
                    warnings.simplefilter("always")
                    warnings.warn(
                        "Violated constraints were detected, but all of "
                        "their gradients are below the Pareto threshold. "
                        "No feasible corrective update is available."
                    )

                ParetoOptimizer._noGradUpdate(trainableParams)
                return False

            isCostMode = False

            # cnstGrads and cnstRscCoeffs contain only nonzero-gradient
            # constraints; now keep only the violated subset.
            grads     = cnstGrads[violatedActiveMask]
            rscCoeffs = cnstRscCoeffs[violatedActiveMask]

            # Map the selected violated-active constraint subset back into
            # the full original objective ordering.
            selectedCnstMask               = torch.zeros_like(cnstMaskFull)
            selectedCnstMask[cnstMaskFull] = violatedActiveMask
            modeMask[numCostFull:]         = selectedCnstMask

            if (
                stalledViolatedMask is not None
                and bool(stalledViolatedMask.any().item())
            ):
                with warnings.catch_warnings():
                    warnings.simplefilter("always")
                    warnings.warn(
                        "Some violated constraints have gradients below "
                        "the Pareto threshold; updating using only the "
                        "violated constraints with usable gradients."
                    )

        elif costGrads is not None:
            # -----------------------------------------------------------
            # Cost mode: all retained cost objectives participate.
            # -----------------------------------------------------------
            isCostMode             = True
            grads                  = costGrads
            rscCoeffs              = costRscCoeffs
            modeMask[:numCostFull] = costMaskFull

        else:
            # -----------------------------------------------------------
            # No violated usable constraint and no usable cost gradient.
            # There is no update to apply.
            # -----------------------------------------------------------
            if self._isLogging:
                self._alpha = torch.zeros(
                    numObjectives,
                    device=objectives.device,
                    dtype=objectives.dtype
                )
                self._cmbGradNorm = torch.tensor(
                    0.0,
                    device=objectives.device,
                    dtype=objectives.dtype
                )

            ParetoOptimizer._noGradUpdate(trainableParams)
            return False

        self._isCostMode = isCostMode
        # Normalize gradients
        gradNorms = torch.norm(grads, dim=-1, keepdim=True) + self._eps
        grads     = grads / gradNorms
        # Run MGDA if necessary
        if grads.size(0) == 1:
            combinedGrad = grads[0] * rscCoeffs[0]        
            alpha        = torch.ones(
                (1,),
                device=grads.device,
                dtype=grads.dtype
            )
        else:
            alphaPrev = self._getPrevAlphaActive(
                numObjectives,
                numCnst,
                modeMask,
                isCostMode,
                grads.device,
                grads.dtype
            )

            alpha = self._solveQP(
                grads,
                alphaPrev=alphaPrev,
                mu=self._muAlpha
            )

            grads        = rscCoeffs.unsqueeze(-1) * grads
            combinedGrad = torch.sum(alpha[:, None] * grads, dim=0)
        # Store the previous alpha values
        alphaFull = torch.zeros(
            numObjectives,
            device=objectives.device,
            dtype=objectives.dtype
        )
        if isCostMode:
            idxs = torch.nonzero(
                modeMask[:numCostFull],
                as_tuple=False
            ).squeeze(-1)

            alphaFull[idxs]     = alpha
            self._alphaPrevCost = alphaFull.detach().clone()

        else:
            idxs = torch.nonzero(
                modeMask[numCostFull:],
                as_tuple=False
            ).squeeze(-1) + numCostFull

            alphaFull[idxs]     = alpha
            self._alphaPrevCnst = alphaFull.detach().clone()

        if self._isLogging:
            self._alpha = alphaFull.detach()
        # If it is cost mode, then we should also check for constraint violation
        if self._isLogging:
            self._projIFRStats = None
        if isCostMode and not (cnstGrads is None):
            combinedGrad = self._projIntoFeasReg(combinedGrad, cnstGrads)
        # Log magnitude of the final gradient
        if self._isLogging:
            self._cmbGradNorm = combinedGrad.detach().norm(p=2)

        # Assign combined gradient back to parameters
        idx = 0
        for p in trainableParams:
            numel  = p.numel()
            p.grad = combinedGrad[idx:idx + numel].view_as(p)
            idx   += numel

        # Pareto optimization step is run successfully
        return True

    def resetNoGradCnt(self):
        self._noGradCnt = 0

    def resetSimplexHistory(self):
        self._alphaPrevCost = None
        self._alphaPrevCnst = None

    # ---------------------------------------------------------------
    @property
    def noGradCnt(self):
        return self._noGradCnt

    @property
    def cmbGradNorm(self): 
        return self._cmbGradNorm

    @property
    def gradNorms(self): 
        return self._gradNorms

    @property
    def alpha(self): 
        return self._alpha

    @property
    def isCostMode(self):
        return self._isCostMode

    @property
    def alphaPrevCost(self):
        return self._alphaPrevCost

    @property
    def alphaPrevCnst(self):
        return self._alphaPrevCnst

    @property
    def cosSim(self): 
        return self._cosSim

    @property
    def projIFRStats(self):
        return self._projIFRStats

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "alphaPrevCost": (
                None if self._alphaPrevCost is None 
                else self._alphaPrevCost.clone()
            ), 
            "alphaPrevCnst": (
                None if self._alphaPrevCnst is None 
                else self._alphaPrevCnst.clone()
            ), 
            "noGradCnt": int(self._noGradCnt)
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        alphaPrevCost = state["alphaPrevCost"]
        alphaPrevCnst = state["alphaPrevCnst"]
        noGradCnt     = state["noGradCnt"]

        self._alphaPrevCost = (
            None if alphaPrevCost is None
            else alphaPrevCost.to(self._device)
        )

        self._alphaPrevCnst = (
            None if alphaPrevCnst is None
            else alphaPrevCnst.to(self._device)
        )

        self._noGradCnt = int(noGradCnt)


class ParetoTracker(object):
    # TODO: Move it to the optimizer utils!
    def __init__(self, paretoOptim: ParetoOptimizer, maxNumObjectives: int, device: torch.device):
        self._paretoOptim      = paretoOptim
        self._maxNumObjectives = maxNumObjectives
        self._device           = device
        # Values to be tracked
        self._parCmbGradNorm  = []
        self._parGradNorms    = []
        self._parAlpha        = []
        self._parAlphaCost    = []
        self._parAlphaCnst    = []
        self._parCosSim       = []
        self._parProjIFRStats = []
        # Cosine similarity
        (
            self._cosSimIdx, 
            self._iAll, 
            self._jAll
        )                    = buildCosPairIndexMap(maxNumObjectives, device=device)
        self._fullCosSimSize = maxNumObjectives * (maxNumObjectives-1) // 2

    def record(self, isExecuted: List[bool]):
        self._parCmbGradNorm.append(self._paretoOptim.cmbGradNorm)
        fullGradNorms = torch.zeros((self._maxNumObjectives, ), device=self._device)
        fullGradNorms[isExecuted] = self._paretoOptim.gradNorms
        self._parGradNorms.append(fullGradNorms)
        fullAlpha = torch.zeros((self._maxNumObjectives, ), device=self._device)
        fullAlpha[isExecuted] = self._paretoOptim.alpha
        self._parAlpha.append(fullAlpha)
        if self._paretoOptim.isCostMode:
            self._parAlphaCost.append(fullAlpha)
        else:
            self._parAlphaCnst.append(fullAlpha)
        # Record stats of 'projection onto feasible region'
        if not (self._paretoOptim.projIFRStats is None):
            self._parProjIFRStats.append(self._paretoOptim.projIFRStats)
        # Record cosine similarity only if # of executed objectives > 1
        lastCosSim = self._paretoOptim.cosSim
        if not (lastCosSim is None):
            isExecuted = torch.tensor(isExecuted, dtype=torch.bool, device=self._device)
            pos        = executedCosPairPositions(isExecuted, self._cosSimIdx)
            fullCosSim = torch.full(
                (self._fullCosSimSize,), 
                PARETO_COSSIM_INV_VAL, 
                device=self._device
            )
            fullCosSim[pos] = lastCosSim
            self._parCosSim.append(fullCosSim)

    def reset(self):
        self._parCmbGradNorm.clear()
        self._parGradNorms.clear()
        self._parAlpha.clear()
        self._parAlphaCost.clear()
        self._parAlphaCnst.clear()
        self._parCosSim.clear()
        self._parProjIFRStats.clear()

    @property
    def parCmbGradNorm(self):
        return self._parCmbGradNorm

    @property
    def parGradNorms(self):
        return self._parGradNorms

    @property
    def parAlpha(self):
        return self._parAlpha

    @property
    def parAlphaCost(self):
        return self._parAlphaCost

    @property
    def parAlphaCnst(self):
        return self._parAlphaCnst

    @property
    def parCosSim(self):
        return self._parCosSim

    @property
    def parProjIFRStats(self):
        return self._parProjIFRStats

    @property
    def avgParCmbGradNorm(self):
        if len(self._parCmbGradNorm) < 1:
            return torch.tensor(0., device=self._device)
        allCmbGradNorm = torch.stack(self._parCmbGradNorm)
        return allCmbGradNorm.mean()

    @property
    def avgParGradNorms(self):
        if len(self._parGradNorms) < 1:
            return torch.zeros((self._maxNumObjectives, ), device=self._device)
        allGradNorms = torch.stack(self._parGradNorms) # (S, maxObj)
        return du.maskedMean(allGradNorms, dim=0, excVal=0.) # (maxObj)

    @property
    def avgParAlpha(self):
        if len(self._parAlpha) < 1:
            return torch.zeros((self._maxNumObjectives, ), device=self._device)
        allAlpha = torch.stack(self._parAlpha) # (S, maxObj)
        return du.maskedMean(allAlpha, dim=0, excVal=0.) # (maxObj)

    @property
    def avgParAlphaCost(self):
        if len(self._parAlphaCost) < 1:
            return torch.zeros((self._maxNumObjectives, ), device=self._device)
        allAlpha = torch.stack(self._parAlphaCost) # (S, maxObj)
        return du.maskedMean(allAlpha, dim=0, excVal=0.) # (maxObj)

    @property
    def avgParAlphaCnst(self):
        if len(self._parAlphaCnst) < 1:
            return torch.zeros((self._maxNumObjectives, ), device=self._device)
        allAlpha = torch.stack(self._parAlphaCnst) # (S, maxObj)
        return du.maskedMean(allAlpha, dim=0, excVal=0.) # (maxObj)

    @property
    def avgParProjIFRStats(self):
        """
        Returns:
            [
                avgBeforePos, avgAfterPos, avgCorrWhenNeed, 
                avgR, maxR, p90R, 
                needRate, failRateGivenNeed
            ]
        """
        if len(self._parProjIFRStats) < 1:
            # device fallback
            return torch.zeros((8,), device=self._device)
        # Calculate statistics
        stats     = torch.stack(self._parProjIFRStats)  # (S, 3): before, after, corr
        S         = stats.size(0)
        tol       = 1e-5
        needed    = stats[:, 0] > tol
        failed    = stats[:, 1] > tol   # meaningful when projection ran
        totNeeded = needed.sum()
        totFailed = failed.sum()
        r         = stats[:, -1]
        # Safe means
        def safeMean(x: torch.Tensor) -> torch.Tensor:
            return x.mean() if x.numel() > 0 else torch.zeros((), device=stats.device, dtype=stats.dtype)
        # Average of before projection / after projection / correction of projection
        avgBeforePos = safeMean(stats[needed, 0])
        avgAfterPos  = safeMean(stats[needed, 1])
        avgCorrNeed  = safeMean(stats[needed, 2])
        # Definining ratio for 'projection onto feasible region'
        nedR = stats[needed, -1]
        avgR = safeMean(nedR)
        maxR = nedR.max() if nedR.numel() > 0 else torch.zeros((), device=stats.device, dtype=stats.dtype)
        p90R = nedR.quantile(0.9) if nedR.numel() > 0 else torch.zeros((), device=stats.device, dtype=stats.dtype)
        # How ofthen projection is needed and failed.
        needRate          = totNeeded.to(stats.dtype) / max(S, 1)
        failRateGivenNeed = (
            totFailed.to(stats.dtype) / (totNeeded.to(stats.dtype) + 1e-12)
        )
        return torch.stack(
            [
                avgBeforePos, avgAfterPos, avgCorrNeed, 
                avgR, maxR, p90R, 
                needRate, failRateGivenNeed
            ]
        )

    @property
    def avgParCosSim(self):
        if len(self._parCosSim) < 1:
            return torch.full((self._fullCosSimSize,), float("nan"), device=self._device)
        allCosSim = torch.stack(self._parCosSim) # (S, maxPair)
        return du.maskedMean(
            allCosSim, 
            dim=0, 
            excVal=PARETO_COSSIM_INV_VAL, 
            missingVal=float("nan")
        ) # (maxPair)

    def fmtParCosSim(self, prepend: str=""):
        cosSimPairs  = self.avgParCosSim.cpu().numpy()
        cosSimFmtMsg = printCosPair(
            cosSimPairs, 
            self._cosSimIdx, 
            self._iAll, 
            self._jAll, 
            prepend=prepend
        )
        return cosSimFmtMsg

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "parCmbGradNorm": (
                None if not self._parCmbGradNorm 
                else torch.stack(self._parCmbGradNorm, dim=0)
            ), 
            "parGradNorms": (
                None if not self._parGradNorms 
                else torch.stack(self._parGradNorms, dim=0)
            ),
            "parAlpha": (
                None if not self._parAlpha
                else torch.stack(self._parAlpha, dim=0)
            ),
            "parAlphaCost": (
                None if not self._parAlphaCost 
                else torch.stack(self._parAlphaCost, dim=0)
            ),
            "parAlphaCnst": (
                None if not self._parAlphaCnst 
                else torch.stack(self._parAlphaCnst, dim=0)
            ),
            "parCosSim": (
                None if not self._parCosSim 
                else torch.stack(self._parCosSim, dim=0)
            ),
            "parProjIFRStats": (
                None if not self._parProjIFRStats 
                else torch.stack(self._parProjIFRStats, dim=0)
            )
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        parCmbGradNorm  = state["parCmbGradNorm"]
        parGradNorms    = state["parGradNorms"]
        parAlpha        = state["parAlpha"]
        parAlphaCost    = state["parAlphaCost"]
        parAlphaCnst    = state["parAlphaCnst"]
        parCosSim       = state["parCosSim"]
        parProjIFRStats = state["parProjIFRStats"]

        def _prepTensorList(tensor:torch.Tensor, device: torch.device):
            moved   = tensor.to(device)
            split   = [t.squeeze(0) for t in torch.split(moved, 1, dim=0)]
            return split

        if not (parCmbGradNorm is None):
            self._parCmbGradNorm = _prepTensorList(parCmbGradNorm, self._device)
        if not (parGradNorms is None):
            self._parGradNorms = _prepTensorList(parGradNorms, self._device)
        if not (parAlpha is None):
            self._parAlpha = _prepTensorList(parAlpha, self._device)
        if not (parAlphaCost is None):
            self._parAlphaCost = _prepTensorList(parAlphaCost, self._device)
        if not (parAlphaCnst is None):
            self._parAlphaCnst = _prepTensorList(parAlphaCnst, self._device)
        if not (parCosSim is None):
            self._parCosSim = _prepTensorList(parCosSim, self._device)
        if not (parProjIFRStats is None):
            self._parProjIFRStats = _prepTensorList(parProjIFRStats, self._device)

# ######################################################################
# ######################## Augmented Lagrangian ########################
# ######################################################################
class AugmentedLagrangian(object):
    """
    @author ChatGPT
    Converts specified constraint to 'Augmented Lagrangian' terms. It also controls the 
    updating procedure of 'Lagrange multipliers' and 'slack variables'.
    """
    def __init__(
        self, 
        numSamples: int, 
        initMu=1.0, 
        initLambda=1.0, 
        lambdaUpdFac=1.1, 
        slackLR=1e-3, 
        device=torch.device('cpu')
    ):
        """
        Initializes the Augmented Lagrangian method.

        Args:
            numSamples (int): Used to initialize 'slack' variables.
            initMu (float): Initial Lagrange multiplier.
            initLambda (float): Initial penalty weight.
            lambdaUpdFac (float): Scaling factor for updating lambda.
            device (torch.device): Tensors, used internally, moved to this 'device'.
        """
        self._numSamples   = numSamples
        self._lambdaUpdFac = lambdaUpdFac
        self._slackLR      = slackLR
        self._slack        = torch.full((numSamples, ), 6e-4, requires_grad=True, device=device) # TODO:
        self._mu           = torch.empty((numSamples, ), device=device).fill_(initMu)
        self._lmbda        = torch.empty((numSamples, ), device=device).fill_(initLambda)
        # Active set
        self._activeSlack   = None
        self._activeMu      = None
        self._activeLmbda   = None
        self._activeIdxList = None

    def setActiveParams(self, activeIdxList: torch.Tensor):
        self._activeSlack   = self._slack[activeIdxList]
        self._activeMu      = self._mu[activeIdxList]
        self._activeLmbda   = self._lmbda[activeIdxList]
        self._activeIdxList = activeIdxList

    def compute(self, constr: torch.Tensor):
        """
        Computes the Augmented Lagrangian constraint.

        Args:
            constr (torch.Tensor): The constraint function to be minimized.

        Returns:
            torch.Tensor: The Augmented Lagrangian terms.
        """
        eqConstr  = constr - self._activeSlack.pow(2.)
        augConstr = self._activeMu * eqConstr + self._activeLmbda * eqConstr.pow(2.)
        return augConstr.mean() # Scalar

    def updateMultipliers(self, constr: torch.Tensor):
        """
        Updates the Lagrange multiplier (mu) and penalty weight (lambda) based on constraint violation.

        Args:
            constr (float): The current value of the constraint function.
        """
        with torch.no_grad():
            eqConstr = constr - self._activeSlack.pow(2.)
            # Update the Lagrange multiplier (mu)
            self._activeMu += self._activeLmbda * eqConstr
            # Adaptively update lambda if constraint is still large
            if abs(constr.mean()) > 1e-3:  # TODO: Threshold for significant constraint violation
                self._activeLmbda *= self._lambdaUpdFac

    def updateSlack(self):
        """
        Updates the slack variable using projected gradient descent to ensure s >= 0.

        Args:
            slack (torch.Tensor): The slack variable to be updated.
        """
        with torch.no_grad():
            self._slack[self._activeIdxList] -= ( 
                self._slackLR * self._slack.grad[self._activeIdxList] # Only leaf has 'grad' field populated
            )  # Gradient descent step
            self._slack[self._activeIdxList].clamp_(min=0.0)  # Project onto non-negative space
            self._slack.grad.zero_()  # Reset gradient after update

# ###################################################################
# ######################## Custom Schedulers ########################
# ###################################################################
class SwitchingLRScheduler(torch_optim.lr_scheduler.LRScheduler):
    """
    A scheduler that switches between a set of sub-schedulers
    according to a user-provided phase function.

    Args:
        schedDict  : dict(str -> _LRScheduler)
                     e.g. {"warmup" : sched0, "decay" : sched1, "cooldown" : sched2}
        phaseFn    : a function f(epoch:int) -> str specifying which scheduler
                     name to use at each epoch.
        lastEpoch : standard PyTorch argument (defaults to -1).
    """
    def __init__(self, schedDict, phaseFn, lastEpoch=-1):
        self._schedDict = schedDict
        self._phaseFn   = phaseFn
        # Perform the initial step for only the first scheduler
        self.last_epoch = lastEpoch + 1 # LRScheduler's own field
        schedName       = self._phaseFn(self.last_epoch)
        scheduler       = self._schedDict[schedName]
        scheduler._initial_step()
        self._last_lr = scheduler.get_last_lr() # LRScheduler's own field

    def step(self, epoch=None) -> None:
        """Perform a step."""
        # Determine current epoch
        if epoch is None:
            epoch = self.last_epoch
        self.last_epoch += 1 # LRScheduler's own field
        # Take a step
        schedName = self._phaseFn(epoch)
        scheduler = self._schedDict[schedName]
        # Warn if the scheduler is already "finished"
        if hasattr(scheduler, "total_steps") and scheduler.last_epoch >= (scheduler.total_steps - 1):
            warnings.warn(
                f"SwitchingLRScheduler: selected sub-scheduler '{name}' has already finished "
                f"(last_epoch={scheduler.last_epoch}  / total_steps={scheduler.total_steps}). "
                f"No LR update will be applied.",
                stacklevel=2
            )
        scheduler.step()
        self._last_lr = scheduler.get_last_lr() # LRScheduler's own field

# ##################################################################
# Helper functions for decorrelating vector field component 
# functions.
# ##################################################################
class DecorrVFHelpers(object):

    @staticmethod
    def polynomialFeatures(x: torch.Tensor, K: int):
        """
        x: (N, C)
        Returns (N, C*K) with degrees 1..K stacked
        """
        degs = [x**(k+1) for k in range(K)]
        return torch.cat(degs, dim=1)

    @staticmethod
    def centerAndCov(X: torch.Tensor, eps: float=1e-6):
        """
        X: (N, D)
        Returns mean (D,), cov (D,D)
        """
        N    = X.shape[0]
        mean = X.mean(dim=0)
        Xm   = X - mean.unsqueeze(0)
        cov  = (Xm.t() @ Xm) / (N - 1 + eps)
        return mean, cov

    def crossCovWithMeans(X, Y, meanX, meanY, eps=1e-6):
        """
        X: (N, Dx), Y: (N, Dy), means are (Dx,), (Dy,) -> (Dx, Dy)
        Uses provided means (batch or EMA) to center.
        """
        N  = X.shape[0]
        Xm = X - meanX.unsqueeze(0)
        Ym = Y - meanY.unsqueeze(0)
        return (Xm.t() @ Ym) / (N - 1 + eps)

    @staticmethod
    def corrFromCov(
        covVW: torch.Tensor, 
        covVV: torch.Tensor, 
        covWW: torch.Tensor, 
        eps: float=1e-8
    ):
        """
        covVW: (Dv, Dw)
        covVV: (Dv, Dv)
        covWW: (Dw, Dw)
        Returns correlation matrix from covariance blocks
        """
        diagV = covVV.diag().clamp(min=eps) # (Dv)
        diagW = covWW.diag().clamp(min=eps) # (Dw)
        denom = torch.sqrt(diagV.unsqueeze(1) * diagW.unsqueeze(0)) # (Dv, Dw)
        return covVW / denom

    @staticmethod
    def r0FromBatchAndEma(
        phiI: torch.Tensor, 
        phiJ: torch.Tensor, 
        meanJ_ema: torch.Tensor, 
        covJJ_ema: torch.Tensor, 
        eps: float=1e-8
    ):
        """
        Use batch stats for 'i' and EMA stats for 'j'.
        phiI: (N, Di) 
        phiJ: (N, Dj) 
        meanJ_ema: (Dj,) 
        covJJ_ema: (Dj,Dj)
        Returns mean absolute correlation.
        """
        meanI, covII = DecorrVFHelpers.centerAndCov(phiI)                      # batch mean/cov for i
        covIJ = DecorrVFHelpers.crossCovWithMeans(phiI, phiJ, meanI, meanJ_ema)  # batch-EMA cross cov
        corr  = DecorrVFHelpers.corrFromCov(covIJ, covII, covJJ_ema, eps)
        return corr.abs().mean()

class DecorrVFRunningStats:
    def __init__(self, decay=0.98):
        self._decay = decay
        self._mean  = None
        self._cov   = None

    def update(self, X):
        mean, cov = DecorrVFHelpers.centerAndCov(X)
        if self._mean is None:
            self._mean = mean.detach()
            self._cov  = cov.detach()
        else:
            self._mean = self._decay * self._mean + (1 - self._decay) * mean.detach()
            self._cov  = self._decay * self._cov  + (1 - self._decay) * cov.detach()

    def get(self):
        return self._mean, self._cov

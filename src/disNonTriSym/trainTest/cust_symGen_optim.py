"""
@file cust_symGen_optim.py
@brief Optimizer for fitting a foreknown VectorField by a constant-coefficient
       span of already-discovered generators.

This optimizer is intentionally small.  The model should be a CustSymGenerator,
whose only trainable parameter is the global coefficient vector c in

    X_c = sum_g c_g X_g.

The optimizer supports two complementary uses:

1. A normal framework-compatible objective, _spanFitCost, so the existing
   Trainer/Optimizer loop can still be used if desired.
2. A direct global least-squares solve, solveLeastSquares(...), which is the
   decisive test for whether the target VectorField lies in the constant span
   of the discovered generators on a chosen anchor dataset.
"""

from __future__ import annotations

import warnings
from io import TextIOBase
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.config import model_conf as mc
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.data import data_utils as du
from disNonTriSym.model.vector_field import VectorField
from disNonTriSym.model.cached_vecField import CacheArg
from disNonTriSym.model.cust_symGen import CustSymGenerator
from disNonTriSym.model import model_utils as mu
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode, OptimModeDict
from disNonTriSym.trainTest import optim_utils as ou


# Genuine objective used by the ordinary Optimizer/Trainer loop.
J_SPAN_FIT = "_spanFitCost"

# Step diagnostics.  These are not constraints; they are logged after the cost.
D_REL_RMS    = "_spanRelRMS"
D_COS_SIM    = "_spanCosSim"
D_ABS_RMS    = "_spanAbsRMS"
D_COEFF_NRM  = "_spanCoeffNorm"
D_TARGET_RMS = "_targetRMS"
D_APPROX_RMS = "_approxRMS"

CUST_SYMGEN_OPTIM_GRP_COST = "_custSymGenOptimGrpCost"


class CustSymGenOptimizer(Optimizer):
    """
    Fit a target VectorField by the constant span of discovered generators.

    Args:
        model: A CustSymGenerator or DDP-wrapped CustSymGenerator.  Its only
            trainable parameter should be the coefficient vector c.
        targetGenerator: Foreknown analytic/custom generator, passed only as a
            generic VectorField.  No wave/heat-specific assumptions are made.
        evalOrder: Evaluation/prolongation order used in both the fit objective
            and the global least-squares solve.  If negative, full jet-space
            order is used, matching VectorField.forward convention.
        fitOriginal: If the batch contains an original/perturbed pair, include
            the original points in the fit.
        fitPerturbed: If the batch contains an original/perturbed pair, include
            the perturbed points in the fit.  If the batch contains only one
            point block, this flag has no effect.
        basisIsSymbolic: Forwarded to CustSymGenerator basis evaluation.
        isUnnormalized: Forwarded to both model and target evaluation.
        eps: Numerical floor in relative diagnostics.
        lstsqRCond: Optional rcond forwarded to torch.linalg.lstsq.
        svdRelTol: Relative singular-value tolerance used only for rank and
            condition-number diagnostics.
        ridge: Optional Tikhonov ridge strength for solveLeastSquares.  If zero,
            an ordinary least-squares solve is used.
    """

    def __init__(
        self,
        model: nn.Module,
        targetGenerator: VectorField, 
        numEpochs: int,
        numSteps: int,
        valSteps: int = -1,
        optimMode: OptimMode = OptimMode.TRAINING,
        optimNames: List[str] = [],
        # **************************************************
        optims: List[str] = ["AdamW"],
        learningRate: List[float] = [1.0e-3],
        hasScheduler: List[bool] = [False],
        pctStart: List[float] = [0.3],
        divFactor: List[float] = [10.0],
        finalDivFactor: List[float] = [100.0],
        isScalingOn: List[bool] = [False],
        isParetoOn: List[bool] = [False],
        paretoWarmup: List[int] = [-1],
        # **************************************************
        schVerbose: bool = True,
        initT: float = 5.0,
        smoothing: float = 0.9,
        isSimpleBenchmarkOn: bool = False,
        device: torch.device = torch.device("cpu"),
        bookKeeping: BookKeeping = None,
        # **************************************************
        evalOrder: int = -1,
        fitOriginal: bool = True,
        fitPerturbed: bool = True,
        basisIsSymbolic: bool = False,
        isUnnormalized: bool = False,
        eps: float = 1.0e-12,
        lstsqRCond: Optional[float] = None,
        svdRelTol: float = 1.0e-10,
        ridge: float = 0.0,
        adamBetas: List[float] = TrainTestConf().trainTest_adamBetas,
        weightDecay: float = TrainTestConf.trainTest_weightDecay,
    ):
        """
        @brief Initialize custom fitting without changing active optimizer routes.
        @param adamBetas Adam-family betas passed to the existing base constructor.
        @param weightDecay Adam-family decay; unused by global fitting with optims=[].
        """
        module = model.module if isinstance(model, DDP) else model
        CustSymGenOptimizer._checkModelType(module)
        if not isinstance(targetGenerator, VectorField):
            raise TypeError(
                "targetGenerator must be a disNonTriSym.model.vector_field.VectorField; "
                f"got {type(targetGenerator).__name__}."
            )

        self._targetGenerator = targetGenerator
        self._evalOrder       = int(evalOrder)
        self._fitOriginal     = bool(fitOriginal)
        self._fitPerturbed    = bool(fitPerturbed)
        self._basisIsSymbolic = bool(basisIsSymbolic)
        self._isUnnormalized  = bool(isUnnormalized)
        self._eps             = float(eps)
        self._lstsqRCond      = lstsqRCond
        self._svdRelTol       = float(svdRelTol)
        self._ridge           = float(ridge)
        self._lastLSTSDiag    = None
        self._hasCache        = []
        self._jetSpace        = module.jetSpace

        self._checkTargetCompatibility(module, targetGenerator)
        self._freezeTarget()

        super().__init__(
            model,
            numEpochs,
            numSteps,
            valSteps=valSteps,
            optimMode=optimMode,
            optimNames=[CUST_SYMGEN_OPTIM_GRP_COST] + optimNames,
            optims=optims,
            learningRate=learningRate,
            hasScheduler=hasScheduler,
            pctStart=pctStart,
            divFactor=divFactor,
            finalDivFactor=finalDivFactor,
            isScalingOn=isScalingOn,
            isParetoOn=isParetoOn,
            paretoWarmup=paretoWarmup,
            schVerbose=schVerbose,
            initT=initT,
            smoothing=smoothing,
            isSimpleBenchmarkOn=isSimpleBenchmarkOn,
            device=device,
            bookKeeping=bookKeeping,
            adamBetas=adamBetas,
            weightDecay=weightDecay
        )

    # ############################################################ #
    # ##################### Cache Management ##################### #
    # ############################################################ #
    def addCache(self, optimMode: OptimMode, dataLoader: DataLoader):
        """
        Loads evaluation of 'discovered' symmetry generators.
        Args:
            optimMode (OptimMode): The optimization mode, which data loader is 
                associated with.
            dataLoader (torch.utils.data.DataLoader): Data loader used to evaluate 
                'already-trained' symmetry generators at.
        """


        if (OptimModeDict[optimMode.name] * 2) in self._hasCache:
            warnings.warn(
                f"An attempt to call 'addCache' for optimizer mode {optimMode.name} "
                "more than once"
            )
            return

        discoveredGenerators = self.module.generators

        # Add evaluated generators to the cache for the specifiec optimizer mode
        ou.addSymGenCache(
            OptimModeDict[optimMode.name] * 2, # * 2 = origDL + pertDL
            discoveredGenerators, 
            dataLoader, 
            self._jetSpace.D, 
            self.device
        )
        # Let the optimizer know what cache is available to itself
        self._hasCache.append(OptimModeDict[optimMode.name] * 2)
        self._hasCache.append(OptimModeDict[optimMode.name] * 2 + 1)

    def _prepCacheArg(self, optimMode: OptimMode, isRegular: bool, activeIdxList=None):
        if activeIdxList is None and self.activeIdxList is None:
            return None

        if isRegular:
            cacheID = OptimModeDict[optimMode.name] * 2
        else:
            cacheID = OptimModeDict[optimMode.name] * 2 + 1  # +1 for pointsBar

        if activeIdxList is None:
            activeIdxList = self.activeIdxList

        if cacheID in self._hasCache:
            cacheArg = CacheArg(cacheID, activeIdxList)
        else:
            cacheArg = None

        return cacheArg

    # ################################################################## #
    # ###################### Constructor utilities ##################### #
    # ################################################################## #
    @staticmethod
    def _checkModelType(module: nn.Module):
        if CustSymGenerator is not None and isinstance(module, CustSymGenerator):
            return

        required = [
            "spanMatrix",
            "basisResponse",
            "flatCoeff",
            "setFlatCoeff",
            "numBasisGenerators",
            "coeffs",
        ]
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            raise TypeError(
                "CustSymGenOptimizer expects a CustSymGenerator-like model. "
                f"Missing required attributes/methods: {missing}."
            )

    @staticmethod
    def _jetSignature(jetSpace) -> Tuple[int, int, int, Tuple[int, ...]]:
        return (
            int(jetSpace.numInd),
            int(jetSpace.numDep),
            int(jetSpace.order),
            tuple(int(v) for v in jetSpace.numCoords),
        )

    @classmethod
    def _checkTargetCompatibility(cls, module: nn.Module, targetGenerator: VectorField):
        modelSig  = cls._jetSignature(module.jetSpace)
        targetSig = cls._jetSignature(targetGenerator.jetSpace)
        if modelSig != targetSig:
            raise ValueError(
                "CustSymGenerator and targetGenerator must live on compatible jet spaces.\n"
                f"  model signature : {modelSig}\n"
                f"  target signature: {targetSig}"
            )

    def _freezeTarget(self):
        """The foreknown target is never optimized by this optimizer."""
        if hasattr(self._targetGenerator, "modelMode"):
            # All models subclassing 'TrainableVecField' can freeze their parameters 
            # and put itself in evaluation mode
            self._targetGenerator.modelMode = mc.ModelMode.TESTING
        else:
            mu.putInMode(self._targetGenerator, mc.ModelMode.TESTING)

    # ################################################################## #
    # ######## Methods called by the parent Optimizer constructor ###### #
    # ################################################################## #
    def _paramsToBeOptimized(self, optimName: str, learningRate: float):
        """Optimize only the constant coefficient vector of CustSymGenerator."""
        return [self.module.coeffs]

    def _generateCostFuncs(self, costFuncs: OrderedDict):
        costFuncs[J_SPAN_FIT] = self._spanFitCost

    def _generateConstraints(self, constraints: OrderedDict):
        return None

    def _generateStepDiagnostics(self, stepDiags: OrderedDict):
        stepDiags[D_REL_RMS]    = self._relRMSDiag
        stepDiags[D_COS_SIM]    = self._cosSimDiag
        stepDiags[D_ABS_RMS]    = self._absRMSDiag
        stepDiags[D_TARGET_RMS] = self._targetRMSDiag
        stepDiags[D_APPROX_RMS] = self._approxRMSDiag
        stepDiags[D_COEFF_NRM]  = self._coeffNormDiag

    def _prepareOptimGroups(self, optimGroups: OrderedDict):
        optimGroups[CUST_SYMGEN_OPTIM_GRP_COST] = [
            J_SPAN_FIT,
            D_REL_RMS,
            D_COS_SIM,
            D_ABS_RMS,
            D_TARGET_RMS,
            D_APPROX_RMS,
            D_COEFF_NRM
        ]

    # ################################################################## #
    # ####################### Batch preparation ######################## #
    # ################################################################## #
    def _prepareInputBatch(self, samples: torch.Tensor):
        """
        Accept both ordinary point batches and SymGenDataset-style orig/pert pairs.

        Optimizer._initStep has already removed the leading index column.  Hence
        samples has either shape (B, D) or shape (B, 2D), where D is the full
        jet-space dimension.
        """
        D = int(self._jetSpace.D)
        if samples.shape[-1] == D:
            return (samples, None)
        if samples.shape[-1] == 2 * D:
            return du.splitIntoOrig_Pert(samples, D, hasIdxDim=False)
        raise ValueError(
            "CustSymGenOptimizer expected a batch with either D or 2D point "
            f"coordinates after index removal; got shape {tuple(samples.shape)} "
            f"with D={D}."
        )

    def _selectedPointBlocks(
        self,
        samples: Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]
    ) -> List[torch.Tensor]:
        if isinstance(samples, (tuple, list)):
            points    = samples[0]
            pointsBar = samples[1] if len(samples) > 1 else None
        else:
            points    = samples
            pointsBar = None

        blocks    = []
        blockType = [] # on-shell = True / off-shell = False
        if self._fitOriginal:
            blocks.append(points)
            blockType.append(True)
        if self._fitPerturbed and pointsBar is not None:
            blocks.append(pointsBar)
            blockType.append(False)
        if len(blocks) < 1:
            raise RuntimeError(
                "No point block is selected for the custom span fit.  At least "
                "one of fitOriginal or fitPerturbed must be True."
            )
        return (blocks, blockType)

    def _normalizeExternalBatch(
        self,
        batch: Union[torch.Tensor, Sequence[torch.Tensor]]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Normalize a raw DataLoader batch for solveLeastSquares(...).

        The ordinary Trainer loop enters through _prepareInputBatch.  The direct
        least-squares path may receive raw DataLoader outputs, so this helper
        handles the possible leading index column itself.
        """
        if isinstance(batch, (tuple, list)):
            if len(batch) < 1:
                raise ValueError("Received an empty batch sequence.")
            batch = batch[0]

        batch = batch.to(self.device)
        D     = int(self._jetSpace.D)

        if batch.shape[-1] == D + 1 or batch.shape[-1] == 2 * D + 1:
            activeIdxList = batch[:, 0] # Identifiers for the current batch
            batch         = du.undoIdxDimension(batch)
        else:
            activeIdxList = None

        if batch.shape[-1] == D:
            return (activeIdxList, batch, None)
        if batch.shape[-1] == 2 * D:
            return (activeIdxList,) + du.splitIntoOrig_Pert(batch, D, hasIdxDim=False)

        raise ValueError(
            "Could not interpret least-squares batch shape.  Expected D, D+1, "
            f"2D, or 2D+1 columns; got {tuple(batch.shape)} with D={D}."
        )

    # ################################################################## #
    # ####################### Evaluation helpers ####################### #
    # ################################################################## #
    def _targetResponse(self, points: torch.Tensor, isDetach: bool=True) -> torch.Tensor:
        target = self._targetGenerator(
            points,
            evalOrder=self._evalOrder,
            isEnforceGen=True,
            isUnnormalized=self._isUnnormalized,
        )
        return target.detach() if isDetach else target

    def _modelResponse(
        self,
        points: torch.Tensor,
        isRegular: bool,
        activeIdxList: torch.Tensor=None,
        isDetach: bool=False
    ) -> torch.Tensor:
        """
        Evaluate the constant span directly from the discovered basis responses.

        This is deliberately not routed through CustSymGenerator.forward(...)
        when a cache is available.  The caches store already-prolonged frozen
        generator responses.  Recombining those responses is exact because the
        coefficients are global constants, whereas combining cached base values
        and asking VectorField to prolong them again would lose the derivatives
        of the detached cached basis fields.
        """
        # Prepare cache argument
        cacheArg = self._prepCacheArg(self.optimMode, isRegular, activeIdxList=activeIdxList)

        if not (cacheArg is None):
            # Evaluate custom symmetry generator instance with cache-support
            basis = self.module.basisResponse(
                points,
                evalOrder=self._evalOrder,
                isEnforceGen=True,
                cacheArg=cacheArg,
                basisIsSymbolic=self._basisIsSymbolic,
                isUnnormalized=self._isUnnormalized,
                isDetach=True
            )  # (G, B, D)

            coeff = self.module.flatCoeff().to(
                device=basis.device,
                dtype=basis.dtype
            )
            approx = torch.einsum("gbd,g->bd", basis, coeff)
        else:
            # Evaluate custom symmetry generator instance without cache-support
            approx = self.module(
                points,
                evalOrder=self._evalOrder,
                isEnforceGen=True,
                isUnitNorm=False,
                isUnnormalized=self._isUnnormalized, 
                basisIsSymbolic=self._basisIsSymbolic
            )

        return approx.detach() if isDetach else approx

    def _fitTensors(
        self,
        samples: Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]],
        *, 
        activeIdxList: torch.Tensor=None, 
        detachApprox: bool=False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        approxList = []
        targetList = []

        for points, isRegular in zip(*self._selectedPointBlocks(samples)):
            approxList.append(self._modelResponse(
                points, 
                isRegular, 
                activeIdxList=activeIdxList, 
                isDetach=detachApprox
            ))
            targetList.append(self._targetResponse(points, isDetach=True))

        approx = torch.cat([a.reshape(-1) for a in approxList], dim=0)
        target = torch.cat([b.reshape(-1) for b in targetList], dim=0)
        return approx, target

    @staticmethod
    def _finiteRows(A: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(b) & torch.isfinite(A).all(dim=1)
        return A[finite, :], b[finite]

    def _spanMatrixAndTarget(
        self, 
        points: torch.Tensor, 
        isRegular: bool, 
        activeIdxList: torch.Tensor=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Prepare cache argument
        cacheArg = self._prepCacheArg(self.optimMode, isRegular, activeIdxList=activeIdxList)

        # Evaluate custom symmetry generator instance
        A = self.module.spanMatrix(
            points,
            evalOrder=self._evalOrder, 
            cacheArg=cacheArg, 
            isDetach=True, 
            basisIsSymbolic=self._basisIsSymbolic, 
            isUnnormalized=self._isUnnormalized
        ) # (B*D, G)
        b = self._targetResponse(points, isDetach=True).reshape(-1) # (B*D,)
        return CustSymGenOptimizer._finiteRows(A.detach(), b.detach())

    # ######################################################################
    # Initialization and Finalization of a Training/Valid/Testing Step
    # ######################################################################
    def _initStep(self, samples: torch.Tensor, *args, isOnlyExec=False, **kwargs):
        """
        Evaluate model and target on current batch once, as it is required for all 
        costs and diagnostic objectives.

        @notes Optimizations through 'solveLeastSquares' and 'solveLeastSquaresOnSamples' 
        will not 'implicitly' call this method via '__call__' of 'Optimizer' object.
        """
        super()._initStep(samples, *args, isOnlyExec=isOnlyExec, **kwargs)

        # Call fitting once and use across all objectives for multiple times
        self._approx, self._target = self._fitTensors(
            self._activeSamples, 
            activeIdxList=self.activeIdxList, 
            detachApprox=False
        )
        self._residual = self._approx - self._target

    def _endStep(self):
        """
        @notes Optimizations through 'solveLeastSquares' and 'solveLeastSquaresOnSamples' 
        will not 'implicitly' call this method via '__call__' of 'Optimizer' object.
        """
        # Invalidate old evaluations.
        self._approx   = None
        self._target   = None
        self._residual = None

        super()._endStep()

    # ################################################################## #
    # ######################## Cost functions ########################## #
    # ################################################################## #
    def _spanFitCost(self, *_):
        return torch.mean((self._approx - self._target).pow(2))

    # ################################################################## #
    # ######################### Diagnostics ############################ #
    # ################################################################## #
    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.mean(x.pow(2)).clamp_min(0.0))

    def _relRMSDiag(self, *_):
        absRMS    = self._rms(self._residual.detach())
        targetRMS = self._rms(self._target.detach())
        relRMS    = absRMS / targetRMS.clamp_min(self._eps)
        return relRMS

    def _cosSimDiag(self, *_):
        cosSim = torch.dot(self._approx.detach(), self._target.detach()) / (
            self._approx.detach().norm(p=2).clamp_min(self._eps) * 
            self._target.detach().norm(p=2).clamp_min(self._eps)
        )
        return cosSim

    def _absRMSDiag(self, *_):
        absRMS = self._rms(self._residual.detach())
        return absRMS

    def _targetRMSDiag(self, *_):
        targetRMS = self._rms(self._target.detach())
        return targetRMS

    def _approxRMSDiag(self, *_):
        approxRMS = self._rms(self._approx.detach())
        return approxRMS

    def _coeffNormDiag(self, *_):
        return self.module.flatCoeff().detach().norm(p=2)

    # ################################################################## #
    # ##################### Global least-squares API ################### #
    # ################################################################## #
    def _assembleLeastSquaresSystem(
        self,
        dataLoader: DataLoader,
        maxBatches: Optional[int]=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        AList = []
        bList = []

        # Full prolongation uses autograd with respect to points, so we should
        # not wrap this block in torch.no_grad().  Frozen parameters plus detach()
        # below keep the LS system independent of training gradients.
        with torch.enable_grad():
            for i, batch in enumerate(dataLoader):
                if maxBatches is not None and i >= int(maxBatches):
                    break

                prepared      = self._normalizeExternalBatch(batch)
                activeIdxList = prepared[0]
                prepared      = prepared[1:]
                for points, isRegular in zip(*self._selectedPointBlocks(prepared)):
                    A, b = self._spanMatrixAndTarget(points, isRegular, activeIdxList=activeIdxList)
                    if A.numel() > 0:
                        AList.append(A.detach())
                        bList.append(b.detach())

        if len(AList) < 1:
            raise RuntimeError("No finite rows were collected for the least-squares system.")

        return torch.cat(AList, dim=0), torch.cat(bList, dim=0)

    def _assembleLeastSquaresSystemFromSamples(
        self,
        samples: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build the LS system from one already-materialized anchor tensor.

        This is the one-call anchor-dataset path: the caller may pass the same
        kind of tensor that the ordinary Optimizer loop receives, namely D, D+1,
        2D, or 2D+1 columns.  The leading index column, if present, is removed
        before selecting original and/or perturbed point blocks.
        """
        prepared      = self._normalizeExternalBatch(samples)
        activeIdxList = prepared[0]
        prepared      = prepared[1:]

        AList = []
        bList = []

        with torch.enable_grad():
            for points, isRegular in zip(*self._selectedPointBlocks(prepared)):
                A, b = self._spanMatrixAndTarget(points, isRegular, activeIdxList=activeIdxList)
                if A.numel() > 0:
                    AList.append(A.detach())
                    bList.append(b.detach())

        if len(AList) < 1:
            raise RuntimeError("No finite rows were collected for the least-squares system.")

        return torch.cat(AList, dim=0), torch.cat(bList, dim=0)

    def solveLeastSquaresOnSamples(
        self,
        samples: torch.Tensor, 
        *,
        setCoeff: bool=True,
        forceCPU: bool=False
    ) -> Dict[str, torch.Tensor]:
        """
        Solve the global span fit from a single anchor tensor.

        This is useful when the trainer/framework has already produced an
        anchor dataset in memory and we want the decisive constant-coefficient
        projection without constructing a DataLoader.
        """
        return self._solveLeastSquaresFromSystem(
            *self._assembleLeastSquaresSystemFromSamples(samples),
            setCoeff=setCoeff,
            forceCPU=forceCPU
        )

    def solveLeastSquares(
        self,
        dataLoader: DataLoader,
        *,
        maxBatches: Optional[int]=None,
        setCoeff: bool = True,
        forceCPU: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Solve the global constant-coefficient projection on a DataLoader.

        Returns a dictionary with the coefficient vector and span diagnostics.
        If setCoeff=True, the model coefficient vector is overwritten by the LS
        solution, so the CustSymGenerator can immediately be used for plotting
        integral curves against the target generator.
        """
        A, b = self._assembleLeastSquaresSystem(dataLoader, maxBatches=maxBatches)
        return self._solveLeastSquaresFromSystem(
            A,
            b,
            setCoeff=setCoeff,
            forceCPU=forceCPU
        )

    def _solveLeastSquaresFromSystem(
        self,
        A: torch.Tensor,
        b: torch.Tensor,
        *,
        setCoeff: bool=True,
        forceCPU: bool=False
    ) -> Dict[str, torch.Tensor]:

        self._freezeTarget()

        if forceCPU:
            A_solve = A.detach().cpu()
            b_solve = b.detach().cpu()
        else:
            A_solve = A
            b_solve = b

        if self._ridge > 0.0:
            coeff = CustSymGenOptimizer._solveRidge(A_solve, b_solve, self._ridge)
        else:
            coeff = self._solveOrdinaryLS(A_solve, b_solve)

        coeff = coeff.to(device=self.module.coeffs.device, dtype=self.module.coeffs.dtype)

        if setCoeff:
            self.module.setFlatCoeff(coeff)

        diag               = self._leastSquaresDiagnostics(A, b, coeff.to(device=A.device, dtype=A.dtype))
        self._lastLSTSDiag = diag
        return diag

    def _solveOrdinaryLS(self, A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        try:
            return torch.linalg.lstsq(A, b, rcond=self._lstsqRCond).solution
        except RuntimeError:
            if self._lstsqRCond is None:
                return torch.linalg.pinv(A) @ b
            return torch.linalg.pinv(A, rcond=self._lstsqRCond) @ b

    @staticmethod
    def _solveRidge(A: torch.Tensor, b: torch.Tensor, ridge: float) -> torch.Tensor:
        G   = A.shape[1]
        eye = torch.eye(G, device=A.device, dtype=A.dtype)
        lhs = A.T @ A + float(ridge) * eye
        rhs = A.T @ b
        return torch.linalg.solve(lhs, rhs)

    def _leastSquaresDiagnostics(
        self,
        A: torch.Tensor,
        b: torch.Tensor,
        coeff: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        approx = A @ coeff
        resid  = approx - b

        absRMS    = self._rms(resid)
        targetRMS = self._rms(b)
        approxRMS = self._rms(approx)
        relRMS    = absRMS / targetRMS.clamp_min(self._eps)
        cosSim    = torch.dot(approx, b) / (
            approx.norm(p=2).clamp_min(self._eps) * b.norm(p=2).clamp_min(self._eps)
        )

        sv = torch.linalg.svdvals(A.detach().cpu()).to(device=A.device, dtype=A.dtype)
        if sv.numel() > 0:
            svMax = sv.max()
            tol   = self._svdRelTol * svMax
            nz    = sv > tol
            rank  = nz.sum().to(torch.int64)
            if torch.any(nz):
                cond = svMax / sv[nz].min().clamp_min(self._eps)
            else:
                cond = torch.tensor(float("inf"), device=A.device, dtype=A.dtype)
        else:
            rank = torch.tensor(0, device=A.device, dtype=torch.int64)
            cond = torch.tensor(float("inf"), device=A.device, dtype=A.dtype)

        return {
            "coeff": coeff.detach().clone(),
            "absRMS": absRMS.detach(),
            "targetRMS": targetRMS.detach(),
            "approxRMS": approxRMS.detach(),
            "relRMS": relRMS.detach(),
            "cosSim": cosSim.detach(),
            "coeffNorm": coeff.detach().norm(p=2),
            "rank": rank.detach(),
            "conditionNumber": cond.detach(),
            "singularValues": sv.detach(),
            "numRows": torch.tensor(A.shape[0], device=A.device, dtype=torch.int64),
            "numCols": torch.tensor(A.shape[1], device=A.device, dtype=torch.int64),
            "ridge": torch.tensor(self._ridge, device=A.device, dtype=A.dtype),
        }

    def evaluateLeastSquares(
        self,
        dataLoader: DataLoader,
        *,
        coeff=None, 
        maxBatches: Optional[int]=None
    ) -> Dict[str, torch.Tensor]:
        A, b = self._assembleLeastSquaresSystem(
            dataLoader,
            maxBatches=maxBatches
        )

        if coeff is None:
            coeff = self.module.flatCoeff().detach().to(
                device=A.device,
                dtype=A.dtype
            )

        return self._leastSquaresDiagnostics(A, b, coeff)

    # ######################################################################
    # ############################ End-of-epoch ############################
    # ######################################################################
    def _gatherOptimModeStats(self, optimMode: OptimMode, msg: str):
        # Construct names for book keeping
        relRMSName    = Optimizer.getObjBKName(optimMode, D_REL_RMS)
        cosSimName    = Optimizer.getObjBKName(optimMode, D_COS_SIM)
        absRMSName    = Optimizer.getObjBKName(optimMode, D_ABS_RMS)
        coeffNrmName  = Optimizer.getObjBKName(optimMode, D_COEFF_NRM)
        targetRMSName = Optimizer.getObjBKName(optimMode, D_TARGET_RMS)
        approxRMSName = Optimizer.getObjBKName(optimMode, D_APPROX_RMS)

        # Gain access to stored objective values for the recently-completed epoch
        totalSamples = self.getModeNumSteps(optimMode)
        relRMS       = self._bookKeeping.getEntry(relRMSName)[-totalSamples:]
        cosSim       = self._bookKeeping.getEntry(cosSimName)[-totalSamples:]
        absRMS       = self._bookKeeping.getEntry(absRMSName)[-totalSamples:]
        coeffNrm     = self._bookKeeping.getEntry(coeffNrmName)[-totalSamples:]
        targetRMS    = self._bookKeeping.getEntry(targetRMSName)[-totalSamples:]
        approxRMS    = self._bookKeeping.getEntry(approxRMSName)[-totalSamples:]

        # Append optimMode message
        msg += f"\t-relRMS: {relRMS.mean()}\n"
        msg += f"\t-cosSim: {cosSim.mean()}\n"
        msg += f"\t-absRMS: {absRMS.mean()}\n"
        msg += f"\t-coeffNrm: {coeffNrm.mean()}\n"
        msg += f"\t-targetRMS: {targetRMS.mean()}\n"
        msg += f"\t-approxRMS: {approxRMS.mean()}"

        return msg

    @Optimizer.assertTraining
    def endEpoch(self, logFile: TextIOBase=None):
        """
        Training/Validation stats printed out are only for regular training mode.
        Otherwise; use 'lastLSTSDiagnostics' attribute to gain access to diagnostics for 
        optimizations through 'solveLeastSquares' and 'solveLeastSquaresOnSamples'.
        """

        # ############## #
        # Training stats #
        # ############## #    
        if self._trainStep > 0:
            print("=" * 50)
            print("Training Stats")
            print("=" * 50)
            msg = self._gatherOptimModeStats(OptimMode.TRAINING, "")
            print(msg)

        # ################ #
        # Validation stats #
        # ################ #
        if self._validStep > 0:
            print("=" * 50)
            print("Validation Stats")
            print("=" * 50)
            msg = self._gatherOptimModeStats(OptimMode.VALIDATION, "")
            print(msg)

        print("-" * 50, flush=True)

        # Finalize the current epoch
        super().endEpoch(logFile=logFile)

    # ################################################################## #
    # ######################## Public properties ####################### #
    # ################################################################## #
    @property
    def targetGenerator(self) -> VectorField:
        return self._targetGenerator

    @property
    def evalOrder(self) -> int:
        return self._evalOrder

    @property
    def lastLSTSDiagnostics(self) -> Dict[str, torch.Tensor]:
        return self._lastLSTSDiag

    @Optimizer.optimMode.setter
    def optimMode(self, optimMode: OptimMode):
        Optimizer.optimMode.fset(self, optimMode) # Call the super class
        self._freezeTarget()

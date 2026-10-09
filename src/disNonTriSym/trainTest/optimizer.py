import copy
import enum
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict, deque
from typing import Callable, List
from io import TextIOBase
from functools import wraps
import numpy as np
import torch
import torch.nn as nn
import torch.optim as torch_optim
from torch.nn.parallel import DistributedDataParallel as DDP

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.config import model_conf as mc
from disNonTriSym.eqn import eqn_utils as eu
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.data import data_utils as du
from disNonTriSym.utils import benchmark_utils as bu
from disNonTriSym.trainTest import optim_utils as ou


optimizers = {
    'SGD': torch_optim.SGD, 
    'Adam': torch_optim.Adam, 
    'Adamax': torch_optim.Adamax, 
    'AdamW': torch_optim.AdamW
}

class OptimMode(enum.Enum):
    TRAINING   = 'training'
    VALIDATION = 'validation'
    TESTING    = 'testing'

OptimModeDict = {
    name: index for index, name in enumerate(OptimMode._member_names_)
}

BK_SCH_STEP_SUFFIX       = '_schedulerStep'
BK_SCALING_FACTOR_SUFFIX = '_scalingFactor'
BK_RUNNING_MEANS_SUFFIX  = '_runningMeans'
BK_SCALING_COST_SUFFIX   = '_scalingCost'
BK_LOG_PENALTY_SUFFIX    = '_logPenalty' # TODO: Change it into penalty


class Optimizer(ABC):
    """
    Abstract base class for any type of optimizer.

    Attributes:
        _optimMode (OptimMode): The mode that changes the behavior of the Optimizer (default: OptimMode.TRAINING).
        _costFuncs (Dict[str, Callable]): An OrderedDict of cost functions to be 'minimized'.
        _constraints (Dict[str, Callable]): An OrderedDict of constraints.
        _optimizers (dict[str, torch.optim.Optimizer]): Pytorch optimizer instances to minimize the cost functions.
        _schedulers (dict[str, torch_optim.lr_scheduler.ReduceLROnPlateau]): Pytorch scheduler instances to control over learning rates.
        _epochCost (torch.Tensor): Total epoch cost that accumulates by every call to '__call__' function.
        _numSteps (torch.Tensor): Total number of times '__call__' is invoked.
        _device (torch.device): The device on which all tensors reside.
        _t (torch.Tensor): The curren scaling parameter 't' as mentioned in 'Log Barrier Constrained 
            CNNs' article.
        _isScalingOn (bool): Flag indicating whether scaling the cost and constraints scheme is activated.
        _runningMeans (torch.Tensor): The running means for determining the scaling factors of costs and constraints.
        _smoothing (float): Used to scale the old running means for determining the scaling factors of costs and constraints.
        _scaleFactors (torch.Tensor): Scaling factors, that adapts to evolving magnitudes costs and constraints.
    @note Finalize activation of all optimization groups before starting any epoch. In the end of every epoch, users have the right to 
        modify their activation status.
    """

    def __init__(
        self, 
        model: nn.Module, 
        numEpochs: int, 
        numSteps: int, 
        valSteps: int=-1, 
        optimMode: OptimMode=OptimMode.TRAINING, 
        optimNames: List[str]=['appOptimizer'], 
        optims: List[str]=['Adam'], 
        learningRate: List[float]=[0.001], 
        hasScheduler: List[bool]=[True], 
        pctStart: List[float]=[0.3], 
        divFactor: List[float]=[10.0], 
        finalDivFactor: List[float]=[100.0], 
        isScalingOn: List[bool]=[True], 
        isParetoOn: List[bool]=[False], 
        paretoWarmup: List[int]=[-1],
        schVerbose: bool=True, 
        initT: float=5.0, 
        smoothing: float=0.9, 
        isSimpleBenchmarkOn: bool=False, 
        device: torch.device=torch.device('cpu'), 
        bookKeeping: BookKeeping=None,
        adamBetas: List[float]=TrainTestConf().trainTest_adamBetas,
        weightDecay: float=TrainTestConf.trainTest_weightDecay
    ):
        """
        Args:
            model (torch.nn.Module): A subclass of 'torch.nn.Model' to be trained.
            numEpochs (int): Total number of 'training' epochs.
            numSteps (int): Number of total 'training' or 'testing' steps.
            valSteps (int): Number of total 'validation' steps. Only valid if 'optimMode' == OptimMode.TRAINING.
            optimMode (OptimMode): Initial mode of the optimizer. If not `OptimMode.TRAINING`, then setting it to 
                training mode through its setter method, afterwards, does not create training-related objects. It 
                could either be set to OptimMode.TRAINING or OptimMode.TESTING.
                (default: OptimMode.TRAINING).
            optimNames (List[str]): Group names of optimizer objects.
            optims (List[str]): Optimizer to minimize the (constrained) optimization problem 
                (default: ['Adam']).
            learningRate (List[float]): Learning rate used by the 'optimizer' (default: [0.001]).
            hasScheduler (List[bool]): Flag indicating whether to associate 'optimizer' with a learning rate scheduler 
                (default: [True]).
            schVerbose (bool): Flag indicating whether the learning rate scheduler prints log (default: True).
            initT (float): Initial value of the scaling parameter 't' as mentioned in 'Log Barrier Constrained CNNs' article 
                (default: 5.0).
            isScalingOn (bool): Flag indicating whether scaling the cost and constraints scheme is activated (default: True).
            isParetoOn (bool): Flag indicating whether Pareto 'multi-objective' optimization scheme is activated (default: False).
            paretoWarmup(int): Warm up period before Pareto optimizer takes charge. Negative number means no 'warm-up' 
                period (default: -1).
            smoothing (float): Used to scale the old running means for determining the scaling factors of costs and constraints 
                (default: 0.9).
            isSimpleBenchmarkOn (bool): Flag indicating whether to measure the execution time of each cost function and constraint 
                (default: False).
            device (torch.device): The device on which all tensors reside.
            @param adamBetas Adam-family betas; converted to an immutable float tuple at construction.
            @param weightDecay Explicit Adam-family decay; the SGD branch is unchanged.
            bookKeeping (disNonTriSym.data.book_keeping.BookKeeping): Object to keep record of cost/constraint related data 
                for later visualization (default: None).
        """
        assert optimMode != OptimMode.VALIDATION, \
        "Initial optimization mode could either be TRAINING or TESTING"
        assert (
            (optimMode == OptimMode.TESTING and valSteps < 0) or 
            optimMode == OptimMode.TRAINING
        ), "Validation in TESTING mode is irrelevant"
        self._model            = model
        self._module           = self._model.module if isinstance(self._model, DDP) else self._model
        self._numBatches       = int(numSteps / numEpochs) # Training or Testing; Validation not included
        self._numEpochs        = numEpochs
        self._numSteps         = numSteps
        self._valSteps         = valSteps
        self._activeIdxList    = None # Global indices into the items of current batch
        self._bookKeeping      = bookKeeping
        self._device           = device
        self._adamBetas        = adamBetas
        self._weightDecay      = weightDecay
        self._trainStep        = 0 # Note: it only makes sense if initial mode is training
        self._validStep        = 0 # Note: it only makes sense if initial mode is training
        self._testStep         = 0
        self._epoch            = 1 # Note: it only makes sense if initial mode is training
        self._initialOptimMode = optimMode # Initial optim mode

        # Quadratic extended penalty related parameters # TODO: Make them configurable
        self._initT = torch.tensor(1e2).to(device)
        self._maxT  = torch.tensor(2e3).to(device)
        self._t     = self._initT.clone()

        # WARNING! Before any optimizer is set up, we should "explicity" specify parameters to be 
        # trained in the "optimMode" setter function by subclassing it, as the default behavior of 
        # '_paramsToBeOptimized' method is to include only ones with 'requires_grad' field set to 'True'.
        self.optimMode = optimMode

        # Create/Store costs and constraints in an OrderedDict
        self._costFuncs   = OrderedDict()
        self._constraints = OrderedDict()
        self._generateCostFuncs(self._costFuncs)
        self._generateConstraints(self._constraints)
        # Check if all are "Callable" objects
        Optimizer._checkForCallableObject("cost", self._costFuncs)
        Optimizer._checkForCallableObject("constraint", self._constraints)
        self._numCosts           = len(self._costFuncs.keys())
        self._numConstraints     = len(self._constraints.keys())
        self._ccNames            = list(self._costFuncs.keys()) + list(self._constraints.keys())
        self._numTotalToOptimize = self._numCosts + self._numConstraints

        # Create/Store step diagnostics in an OrderedDict. They are not part of optimization 
        # objectives. They are called like any objective at every training/validation/testing 
        # step
        self._stepDiags = OrderedDict()
        self._generateStepDiagnostics(self._stepDiags)
        Optimizer._checkForCallableObject("stepDiagnostics", self._stepDiags)
        self._stepDiagNames = list(self._stepDiags.keys())
        self._numStepDiags  = len(self._stepDiagNames)

        # Create optimization groups
        self._optimGroups = OrderedDict()
        for n in optimNames:
            self._optimGroups[n] = None
        self._numOptimGrps   = len(optimNames)
        self._optimGrpAcStat = [True]*self._numOptimGrps # Initially all are active
        self._prepareOptimGroups(self._optimGroups)
        # Check optimGrp consistency
        allNames = self._ccNames+self._stepDiagNames
        for n, l in self._optimGroups.items():
            assert n in optimNames, "Do not change group names while preparing optim groups!"
            validCC = [cn in allNames for cn in l]
            assert all(validCC), f"In optim group '{n}' there exist wrong/missing cost/cnst/diag names"

        # Initialize optimizer statistics
        self._valTestCosts    = torch.zeros((self._numTotalToOptimize * 2,)).to(device)
        self._valTestNumSteps = torch.zeros((self._numTotalToOptimize * 2,), dtype=torch.int64).to(device)
        if self._initialOptimMode == OptimMode.TRAINING:
            self._trainCosts    = torch.zeros((self._numTotalToOptimize,)).to(device)
            self._trainNumSteps = torch.zeros((self._numTotalToOptimize,), dtype=torch.int64).to(device)
        self._stepDiagsCosts    = torch.zeros((self._numStepDiags*3,)).to(device)
        self._stepDiagsNumSteps = torch.zeros((self._numStepDiags*3,), dtype=torch.int64).to(device)

        # Class-wide objects used at every training step across different routines
        self._lastCostList = []
        self._lastCnstList = []
        self._lastDiagList = []
        # Flag indicating whether a certain cost/cnst is executed in the current step
        self._isExecuted = [False]*self._numTotalToOptimize

        # Benchmarking
        self._isSimpleBenchmarkOn = isSimpleBenchmarkOn
        if isSimpleBenchmarkOn:
            self._simpleBenchmarks = torch.zeros(
                (self._numTotalToOptimize + self._numStepDiags,)
            ).to(device)

        # Training-related fields
        if self._initialOptimMode == OptimMode.TRAINING:
            # Set up optimizer per optimGrp
            # self._augLag = []
            # for _ in range(self._numConstraints):
            #     augLag = ou.AugmentedLagrangian(
            #         numSamples, 
            #         initMu=1.0, 
            #         initLambda=1.0, 
            #         lambdaUpdFac=1.1, 
            #         slackLR=6e-4, 
            #         device=device
            #     )
            #     self._augLag.append(augLag)
            (self._optimizerDict, self._schedulerDict) = self._createOptimizers(
                optimNames, 
                optims, 
                learningRate, 
                numSteps, 
                hasScheduler=hasScheduler, 
                pctStart=pctStart, 
                divFactor=divFactor, 
                finalDivFactor=finalDivFactor
            )
            # The following dictionary holds the active status of optimizers across all 
            # optimization groups. All are initially active, by default. 
            self._optimAcStat    = {n: True for n in self._optimGroups.keys()}
            self._schVerbose     = schVerbose
            self._gradNorms      = torch.zeros((self._numOptimGrps, )).to(device)
            self._epochCCHistory = [[] for _ in range(self._numOptimGrps)]
            # Prepare scaling factors if activated
            self._isScalingOn = isScalingOn
            if any(isScalingOn) and self._numTotalToOptimize > 1:
                self._runningMeans   = torch.ones((self._numTotalToOptimize, )).to(device)
                self._scaleFactors   = torch.ones((self._numTotalToOptimize, )).to(device)
                self._smoothing      = smoothing
                self._minRunningMean = torch.tensor(1e-3).to(device)  # Minimum value for running mean to prevent over-scaling
                torch.tensor(1e3).to(device)
            # Pareto 'multi-objective' optimizers
            self._isParetoOn      = OrderedDict()
            self._paretoWarmup    = OrderedDict()
            self._paretoDict      = OrderedDict()
            self._paretoTrack     = OrderedDict()
            self._rescalingCoeffs = self._createRescalingCoeffs()
            int(self._numSteps / self._numEpochs)
            for (isParOn, warmup, n) in zip(isParetoOn, paretoWarmup, optimNames):
                numObj                = len(self._optimGroups[n]) - len(self.getOptimGrpStepDiagIdxList(n))
                self._paretoWarmup[n] = warmup
                if isParOn and numObj > 1:
                    print(f"\t-Attaching ParetoOptimizer for optimGrp '{n}'...", flush=True)
                    self._isParetoOn[n] = True
                    self._paretoDict[n] = ou.ParetoOptimizer(
                        self._module, 
                        isLogging=True, 
                        regEps=1e-8, 
                        eps=1e-12, 
                        threshold=1e-17, 
                        device=device
                    ) # TODO: should be config
                    self._paretoTrack[n] = ou.ParetoTracker(self._paretoDict[n], numObj, device)
                else:
                    self._isParetoOn[n]  = False
                    self._paretoDict[n]  = None
                    self._paretoTrack[n] = None

    @staticmethod
    def _checkForCallableObject(objectiveType: str, objectiveDict: OrderedDict):
        for name, func in objectiveDict.items():
            if not isinstance(func, Callable):
                raise ValueError(
                    f"{objectiveType} function must be an instance of 'Callable'! {type(func)} is not a "
                    f"Callable type for the {objectiveType} function '{name}'."
                )

    @staticmethod
    def assertTraining(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            assert (
                self._initialOptimMode == OptimMode.TRAINING and 
                self._optimMode == OptimMode.TRAINING
            ), (
                f"{func.__name__} cannot be called unless Optimizer is created for "
                f"training and the current Optimizer mode is set to TRAINING!"
            )
            return func(self, *args, **kwargs)
        return wrapper

    def getOptimGrpIdx(self, optimGrpName: str):
        return list(self._optimGroups.keys()).index(optimGrpName)

    def getOptimGrpCostIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        idxList = [i for i, n in enumerate(self._costFuncs.keys()) if n in ccNames]
        return idxList

    def getOptimGrpCnstIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        idxList = [i for i, n in enumerate(self._constraints.keys()) if n in ccNames]
        return idxList

    def getOptimGrpCCIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        idxList = [i for i, n in enumerate(self._ccNames) if n in ccNames]
        return idxList

    def getOptimGrpStepDiagIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        idxList = [i for i, n in enumerate(self._stepDiagNames) if n in ccNames]
        return idxList

    def getCCIdxList(self, ccNames: List):
        idxList = [i for i, n in enumerate(self._ccNames) if n in ccNames]
        return idxList

    def getExecIdxList(self):
        idxList = [i for i, e in enumerate(self._isExecuted) if e]
        return idxList

    def getExecCostIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        coNames = self._costFuncs.keys()
        idxList = []
        for i, n in enumerate(coNames):
            if n in ccNames and self._isExecuted[i]:
                idxList.append(i)
        return idxList

    def getExecCnstIdxList(self, optimGrpName: str):
        ccNames = self._optimGroups[optimGrpName]
        cnNames = self._constraints.keys()
        idxList = []
        for i, n in enumerate(cnNames):
            if n in ccNames and self._isExecuted[i + self._numCosts]:
                idxList.append(i)
        return idxList

    def isOptimGrpActive(self, optimGrpName: str):
        optimGrpIdx = self.getOptimGrpIdx(optimGrpName)
        return self._optimGrpAcStat[optimGrpIdx]

    def setOptimGrpAcStat(self, stat: bool, optimGrpName: str=None):
        if optimGrpName:
            optimGrpIdx = self.getOptimGrpIdx(optimGrpName)
            self._optimGrpAcStat[optimGrpIdx] = stat
        else:
            for i in range(self._numOptimGrps):
                self._optimGrpAcStat[i] = stat

    def isCCActive(self, ccName: str):
        for n, l in self._optimGroups.items():
            if ccName in l and self.isOptimGrpActive(n):
                return True
        return False

    def isAnyCnstActive(self):
        for cnst in self._constraints.keys():
            if self.isCCActive(cnst):
                return True
        return False

    def isScalingOn(self, optimGrpName: str):
        optimGrpIdx = self.getOptimGrpIdx(optimGrpName)
        return self._isScalingOn[optimGrpIdx]

    def isScalingOnForCC(self, ccName: str):
        if self._initialOptimMode == OptimMode.TESTING:
            return False
        for n, l in self._optimGroups.items():
            if ccName in l:
                return self.isScalingOn(n)
        raise ValueError(
            f"The specified cost/constraint cannot be found in any optimization group: "
            f"{ccName}"
        )

    def getAcCCIdxList(self):
        acCosts = []
        for i, ccName in enumerate(self._ccNames):
            if self.isCCActive(ccName):
                acCosts.append(i)
        return acCosts

    def getExecRscCoeffs(self, optimGrpName:str):        
        if not self.isParetoActive(optimGrpName):
            return None
        idxList = self.getOptimGrpCCIdxList(optimGrpName)
        isExec  = torch.zeros((len(self._isExecuted),), dtype=torch.bool, device=self._device)
        for idx in idxList:
            isExec[idx] = self._isExecuted[idx]
        if not torch.any(isExec):
            return None
        rscCoeffs = self._rescalingCoeffs[isExec]
        return rscCoeffs

    @assertTraining
    def isParetoActive(self, optimGrpName:str):
        if (
            self._initialOptimMode == OptimMode.TRAINING and 
            self._isParetoOn[optimGrpName] and 
            (
                self._paretoWarmup[optimGrpName] < 0 or 
                self._paretoWarmup[optimGrpName] < self._epoch
            )
        ):
            return True
        return False

    @assertTraining
    def optimAcStat(self, optimGrpName: str):
        return self._optimAcStat[optimGrpName]

    @assertTraining
    def setOptimAcStat(self, optimGrpName: str, state: bool):
        oldState = self._optimAcStat[optimGrpName]
        if oldState == state: # Silently return
            return

        self._optimAcStat[optimGrpName] = state

    @assertTraining
    def optimStep(self, optimGrpName: str):
        """
        This function should be called, exactly where any 'optimizer.step()' 
        is called in a training session. This method should be called after every 
        call to "__call__"; regardless of whether any 'p.grad' field is filled or not.
        """
        if not self.isOptimGrpActive(optimGrpName):
            raise RuntimeError(
                f"Optimization group '{optimGrpName}' is not active. "
                f"Its step function cannot be called!"
            )

        s       = self._schedulerDict[optimGrpName]
        hookIdx = self.getOptimGrpIdx(optimGrpName)

        # Right before optimizer's step is called
        self._beforeStepCallback(hookIdx, optimGrpName)

        # Either skip optimizer update and do some other update, or continue 
        # with the regular optimizer update
        if self._optimAcStat[optimGrpName]:
            result = self._optimizerDict[optimGrpName].step()
        else:
            result = self._subOptimStep(hookIdx, optimGrpName)

        # Right after optimizer's step is called
        self._afterStepCallback(hookIdx, optimGrpName)

        # Scheduler status update
        if (
            self._optimAcStat[optimGrpName] and 
            s is not None and 
            not isinstance(s, torch_optim.lr_scheduler.ReduceLROnPlateau)
        ):
            s.step()

        return result

    def _createOptimizers(
        self, 
        optimGrpNames: List[str], 
        optims: List[str], 
        learningRate: List[float], 
        numSteps: int, 
        hasScheduler: List[bool]=[True], 
        pctStart: List[float]=[0.2], 
        divFactor: List[float]=[10.0], 
        finalDivFactor: List[float]=[100.0]
    ):
        # TODO: Following optimizer params are for AdamW! Please make it configurable
        optimizerDict = OrderedDict()
        schedulerDict = OrderedDict()

        if len(optims) < 1:
            return (optimizerDict, schedulerDict)

        for n, o, l, h, p, d, f in zip(
            optimGrpNames, 
            optims, 
            learningRate, 
            hasScheduler, 
            pctStart, 
            divFactor, 
            finalDivFactor
        ):
            optimizer = self._createTorchOptimizer(n, o, l) # TODO: Add more options for all optimizers
            if h:
                scheduler = self._createScheduler(n, optimizer, l, numSteps, p, d, f)
            else:
                scheduler = None
            optimizerDict[n] = optimizer
            schedulerDict[n] = scheduler

        # Create optimizer for slack variables
        # if len(self._augLag) > 0:
        #     slackOptim = torch_optim.AdamW(
        #         [aL.slack for aL in self._augLag], 
        #         lr=1e-3, 
        #         weight_decay=1e-3, # Default: 1e-2
        #         # betas=(0.90, 0.98) # For lower LR and higher BS
        #         betas=(0.99, 0.98)
        #     )
        # else:
        #     slackOptim = None
        return (optimizerDict, schedulerDict)

    def _createTorchOptimizer(self, optimGrpName: str, optimName: str, lr: float):
        # TODO: Make all fixed arguments configurable
        if optimName == 'SGD':
            optimizer = optimizers[optimName](
                self._paramsToBeOptimized(optimGrpName, lr), 
                lr=lr
            )
        elif optimName == 'Adam' or optimName == 'AdamW' or optimName == 'Adamax':
            optimizer = optimizers[optimName](
                self._paramsToBeOptimized(optimGrpName, lr), 
                lr=lr, 
                weight_decay=self._weightDecay, # Default: 1e-2
                betas=tuple(float(beta) for beta in self._adamBetas) # For lower LR and higher BS
            )
        else:
            raise ValueError("!!Invalid optimizer name!!")

        return optimizer

    def _paramsToBeOptimized(self, optimName: str, learningRate: float):
        return filter(
            lambda param: param.requires_grad, 
            self._module.parameters()
        )

    def _createScheduler(
        self, 
        optimName: str, 
        optimizer: torch_optim.Optimizer, 
        learningRate: float, 
        numSteps: int, 
        pctStart: float, 
        divFactor: float, 
        finalDivFactor: float
    ):
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=1.8 * learningRate,   # Peak learning rate (you can try values slightly higher than 2e-6)
            total_steps=numSteps,  # total_steps = steps_per_epoch * num_epochs
            pct_start=pctStart,  # 30% of training time is increasing LR, 70% is decreasing
            anneal_strategy='cos',  # Cosine annealing for LR decrease
            div_factor=divFactor, # 10,  # Initial LR is max_lr / div_factor
            final_div_factor=finalDivFactor # 100  # Final LR is max_lr / final_div_factor
        )
        return scheduler

    @abstractmethod
    def _generateCostFuncs(self, costFuncs: OrderedDict):
        """
        Args:
            costFuncs (collections.OrderedDict): Add your cost functions to this dictionary in order.
        """
        raise NotImplementedError ("Subclasses should implement '_generateCostFuncs'")

    @abstractmethod
    def _generateConstraints(self, constraints: OrderedDict):
        """
        Args:
            constraints (collections.OrderedDict): Add your constraints to this dictionary in order.
        """
        raise NotImplementedError ("Subclasses should implement '_generateConstraints'")

    @abstractmethod
    def _generateStepDiagnostics(self, stepDiags: OrderedDict):
        """
        Args:
            stepDiags (collections.OrderedDict): Add your step diagnostics to this dictionary in order.
                Those objectives do not have to produce an output, as they are not included in the final 
                objective. If they return a non-empty tensor, then their results are stored only for
                booke-keeping purposes.
        """
        pass

    @abstractmethod
    def _prepareOptimGroups(self, optimGroups: OrderedDict):
        """
        Args:
            optimGroups (collections.OrderedDict): Associate each optimGroup with a subset of costs, constraints, 
            and regularizers.
                Each of its element should be `optimName : List[str]`.
        """
        raise NotImplementedError ("Subclasses should implement '_prepareOptimGroups'")

    def _createRescalingCoeffs(self):
        return torch.ones((self._numTotalToOptimize, ), device=self._device)

    def _updateScalingFactors(self, gradNorm, toUpdateList: List[int]):
        """
        Stable per-objective scaling:
          runningMean_i <- EMA(|cc_i|) with floor minRunningMean
          targetScale_i = 1 / (runningMean_i + eps)

          scaleFactor_i <- EMA_toward(targetScale_i)  (not multiplicative decay)

        Optional: normalize scales so the *max* over all updated objectives is 1.0
        (global normalization is fine since you're updating essentially all objectives;
         if you prefer absolute scales, just disable `doGlobalNormalize`.)
         @notes Updated by ChatGPT
        """
        # ---------------- bookkeeping (unchanged semantics) ----------------
        if self._bookKeeping:
            for i, (n, r, s) in enumerate(zip(self._ccNames, self._runningMeans, self._scaleFactors)):
                if i not in toUpdateList:
                    continue
                self._bookKeeping.addRunningEntry(n + BK_RUNNING_MEANS_SUFFIX, r)
                self._bookKeeping.addRunningEntry(n + BK_SCALING_FACTOR_SUFFIX, s)

        # ---------------- gather current detached objectives ----------------
        detCost, detCnst = self._getDetachedLastCCs()
        cc = detCost + detCnst  # list-like of 0-d tensors (or 1-d with single item)

        device = cc[0].device if len(cc) > 0 else self._scaleFactors.device
        dtype  = cc[0].dtype  if len(cc) > 0 else self._scaleFactors.dtype

        epsVal = torch.tensor(1e-8, device=device, dtype=dtype)
        minRM  = torch.as_tensor(self._minRunningMean, device=device, dtype=dtype)
        smooth = float(self._smoothing)  # EMA coefficient on old mean

        updatedRunningMeans = self._runningMeans.clone()
        updatedScaleFactors = self._scaleFactors.clone()

        # ---------------- choose a scale-factor smoothing rate ----------------
        # We want scale factors to change slowly; adjust a bit if gradients are extreme.
        # (This affects only how fast s_i moves toward target, not its long-run value.)
        # You can tune these; they are intentionally conservative.
        if isinstance(gradNorm, torch.Tensor):
            g = float(gradNorm.detach().clamp(min=0.0).cpu())
        else:
            g = float(max(0.0, gradNorm))

        # gamma = how much we move scaleFactors toward targetScale each call
        # smaller gamma => slower changes (more stable)
        if g < 10.0:
            gamma = 0.01
        elif g > 30.0:
            gamma = 0.03
        else:
            gamma = 0.02

        # ---------------- update running means + target scales ----------------
        targetScales = []   # collect for optional global normalization
        idxs = []

        for i in toUpdateList:
            # abs of current objective value
            absMean = torch.abs(cc[i]).to(device=device, dtype=dtype)

            # running mean update with floor
            newRM = smooth * updatedRunningMeans[i] + (1.0 - smooth) * absMean
            newRM = torch.maximum(newRM, minRM)
            updatedRunningMeans[i] = newRM

            # target scale = 1 / RM
            target = 1.0 / (newRM + epsVal)

            targetScales.append(target)
            idxs.append(i)

        if len(idxs) == 0:
            self._runningMeans = updatedRunningMeans
            self._scaleFactors = updatedScaleFactors
            return

        targetScalesT = torch.stack(targetScales)  # (K,)

        # ---------------- optional global normalization (stable since K~all) ----------------
        # This keeps the largest target scale at 1.0, preventing silly magnitudes.
        # If you want absolute scaling, set doGlobalNormalize=False.
        doGlobalNormalize = True # TODO: Make it config
        if doGlobalNormalize:
            maxTarget = torch.clamp(targetScalesT.max(), min=epsVal)
            targetScalesT = targetScalesT / maxTarget

        # ---------------- clamp target scales to avoid extreme gains ----------------
        # These clamps prevent objectives near 0 from getting absurd scale.
        # Tune if needed.
        sMin = torch.as_tensor(1e-4, device=device, dtype=dtype)
        sMax = torch.as_tensor(1.0,  device=device, dtype=dtype)  # with global normalize, max ~ 1 anyway
        targetScalesT = torch.clamp(targetScalesT, min=sMin, max=sMax)

        # ---------------- update scale factors via EMA toward target ----------------
        for j, i in enumerate(idxs):
            oldS = updatedScaleFactors[i].to(device=device, dtype=dtype)
            newS = (1.0 - gamma) * oldS + gamma * targetScalesT[j]
            updatedScaleFactors[i] = newS

        # ---------------- write back (no in-place on original tensors) ----------------
        self._runningMeans = updatedRunningMeans
        self._scaleFactors = updatedScaleFactors

    @staticmethod
    def getObjBKName(
        optimMode: OptimMode, 
        objectiveName: str, 
        isScaled: bool=False, 
        isPenalized: bool=False
    ):
        """
        This function assumes that every objective name starts with an underscore.
        """
        return (
            optimMode.value + 
            objectiveName + 
            (BK_SCALING_COST_SUFFIX if isScaled else '') + 
            (BK_LOG_PENALTY_SUFFIX if isPenalized else '')
        )

    def _doBookKeeping(self, name, costOrConstr, isScaled: bool=False, isPenalized: bool=False):
        costOrConstr = costOrConstr.detach().mean() # Scalar
        if self._bookKeeping is None:
            return costOrConstr
        bkName = Optimizer.getObjBKName(
            self._optimMode, 
            name, 
            isScaled=isScaled, 
            isPenalized=isPenalized
        )
        self._bookKeeping.addRunningEntry(bkName, costOrConstr)
        return costOrConstr

    def _updateOptimStats(self, optimGrpName: str=None):
        (finalCost, finalCnst) = self._getDetachedLastCCs()
        finalCost              = torch.stack(finalCost+finalCnst)
        if optimGrpName:
            optimGrpIdx = self.getOptimGrpIdx(optimGrpName)
        optimModeIdx = OptimModeDict[self._optimMode.name]
        for i, n in enumerate(self._optimGroups.keys()):
            if (optimGrpName and not (i == optimGrpIdx)) or not self.isOptimGrpActive(n):
                continue
            ccIdxList = self.getOptimGrpCCIdxList(n)
            grpCost   = finalCost[ccIdxList]
            for j, c in enumerate(grpCost):
                if not self._isExecuted[ccIdxList[j]]:
                    continue
                if self._optimMode == OptimMode.TRAINING:
                    self._trainCosts[ccIdxList[j]]    += c
                    self._trainNumSteps[ccIdxList[j]] += 1
                else:
                    stIdx = (optimModeIdx-1) * self._numTotalToOptimize
                    self._valTestCosts[stIdx + ccIdxList[j]]    += c
                    self._valTestNumSteps[stIdx + ccIdxList[j]] += 1

        # Update step diagnostics stats
        stepDiagsCosts = torch.stack(self._lastDiagList)
        stIdx          = optimModeIdx * self._numStepDiags
        for i, n in enumerate(self._optimGroups.keys()):
            if (optimGrpName and not (i == optimGrpIdx)) or not self.isOptimGrpActive(n):
                continue
            ccIdxList = self.getOptimGrpStepDiagIdxList(n)
            grpDiags  = stepDiagsCosts[ccIdxList]
            for j, c in enumerate(grpDiags):
                if c.isnan():
                    continue
                self._stepDiagsCosts[stIdx + ccIdxList[j]]    += c
                self._stepDiagsNumSteps[stIdx + ccIdxList[j]] += 1

    def getOptimStats(self, optimMode: OptimMode=None, costGroup: str=None):
        if optimMode is None:
            optimMode = self._optimMode
        if optimMode != OptimMode.TRAINING:
            optimModeIdx = OptimModeDict[optimMode.name]
            stIdx        = (optimModeIdx-1) * self._numTotalToOptimize
            enIdx        = stIdx + self._numTotalToOptimize
            return (
                self._valTestCosts[stIdx:enIdx].clone(), 
                self._valTestNumSteps[stIdx:enIdx].clone()
            )
        if costGroup:
            ccIdxList = self.getOptimGrpCCIdxList(costGroup)
            return (
                self._trainCosts[ccIdxList].clone(), 
                self._trainNumSteps[ccIdxList].clone()
            )
        else:
            return (
                self._trainCosts.clone(), 
                self._trainNumSteps.clone()
            )

    def getStepDiagStats(self, optimMode: OptimMode=None, costGroup: str=None):
        if optimMode is None:
            optimMode = self._optimMode

        optimModeIdx = OptimModeDict[optimMode.name]
        stIdx        = optimModeIdx * self._numStepDiags

        if costGroup:
            ccIdxList = self.getOptimGrpStepDiagIdxList(costGroup)
            ccIdxList = [stIdx + i for i in ccIdxList]
            return (
                self._stepDiagsCosts[ccIdxList].clone(), 
                self._stepDiagsNumSteps[ccIdxList].clone()
            )
        else:
            enIdx = stIdx + self._numStepDiags
            return (
                self._stepDiagsCosts[stIdx:enIdx].clone(), 
                self._stepDiagsNumSteps[stIdx:enIdx].clone()
            )

    def getNonZeroOptimStats(self, optimMode: OptimMode=None, costGroup: str=None):
        (costs, numSteps) = self.getOptimStats(optimMode=optimMode, costGroup=costGroup)
        gtZeroStep        = numSteps > 0
        return (costs[gtZeroStep], numSteps[gtZeroStep])

    def getNonZeroStepDiagStats(self, optimMode: OptimMode=None, costGroup: str=None):
        (costs, numSteps) = self.getStepDiagStats(optimMode=optimMode, costGroup=costGroup)
        gtZeroStep        = numSteps > 0
        return (costs[gtZeroStep], numSteps[gtZeroStep])

    def resetOptimStats(self, optimMode: OptimMode=None):
        if optimMode is None:
            optimMode = self._optimMode
        if optimMode == OptimMode.TRAINING:
            self._trainCosts.fill_(0.)
            self._trainNumSteps.fill_(0)
            if self._initialOptimMode == OptimMode.TRAINING:
                for parTrack in self._paretoTrack.values():
                    if not (parTrack is None):
                        parTrack.reset()
        else:
            optimModeIdx = OptimModeDict[optimMode.name]
            stIdx        = (optimModeIdx-1) * self._numTotalToOptimize
            enIdx        = stIdx + self._numTotalToOptimize
            self._valTestCosts[stIdx:enIdx].fill_(0.)
            self._valTestNumSteps[stIdx:enIdx].fill_(0)

        # Reset step diagnostics stats
        optimModeIdx = OptimModeDict[optimMode.name]
        stIdx        = optimModeIdx * self._numStepDiags
        enIdx        = stIdx + self._numStepDiags
        self._stepDiagsCosts[stIdx:enIdx].fill_(0.)
        self._stepDiagsNumSteps[stIdx:enIdx].fill_(0)

    def _beforeStepCallback(self, hookIdx: int, optimGrpName: str):
        """
        Do all the cost-backward-related operations here, as it is executed when all 'grad' 
        fields of the model parameters are populated. It runs only in training mode.

        @notes Called after '_endStep()' is executed and right before optimizer's 'step' is called.
        """
        self._gradNorms[hookIdx] = ou.getGradNorm(self._module.parameters())
        self._updateOptimStats(optimGrpName=optimGrpName)
        if self._isScalingOn[hookIdx]:
            toUpdateList = self.getExecIdxList()
            if len(toUpdateList) > 0:
                self._updateScalingFactors(self._gradNorms[hookIdx], toUpdateList)

        if self.isParetoActive(optimGrpName):
            ccIdxList  = self.getOptimGrpCCIdxList(optimGrpName)
            isExecuted = [self._isExecuted[i] for i in ccIdxList]
            self._paretoTrack[optimGrpName].record(isExecuted=isExecuted)

        # for aL in self._augLag:
        #     aL.updateSlack()

    def _subOptimStep(self, hookIdx: int, optimGrpName: str):
        """
        Called if the existing torch optimizer's step is skipped.
        Default behavior: do no parameter update. Subclasses may override this behavior.
        """
        return None

    def _afterStepCallback(self, hookIdx: int, optimGrpName: str):
        """
        @notes Called after both '_endStep()' and optimizer's 'step()' are executed.
        """
        self._gradNorms[hookIdx].fill_(0.)

    def _createMissingCC(self, numEl: int=1):
        missingCC    = torch.empty((numEl, ), device=self._device)
        missingCC[:] = du.UNPROC_ITEM_PH.item()
        return missingCC

    def _stackFinalResult(self, costList: List[torch.Tensor], cnstList: List[torch.Tensor]):
        missingCC = self._createMissingCC()
        if len(costList) > 0 and len(cnstList) > 0:
            return (torch.stack(costList), torch.stack(cnstList))
        elif len(costList) > 0:
            return (torch.stack(costList), missingCC)
        elif len(cnstList) > 0:
            return (missingCC, torch.stack(cnstList))
        else:
            return (missingCC, missingCC)

    def _getDetachedLastCCs(self):
        detachedCost = [c.detach() for c in self._lastCostList]
        detachedCnst = [c.detach() for c in self._lastCnstList]
        return (detachedCost, detachedCnst)

    def _prepareInputBatch(self, samples):
        """
        Default behavior is "do nothing".
        """
        return samples

    def _initStep(self, samples: torch.Tensor, *args, isOnlyExec=False, **kwargs):
        # Invalidate previous step's output
        self._lastCostList = []
        self._lastCnstList = []
        self._lastDiagList = []

        # Extract index info for any type of use, e.g. caching purposes by the subclasses
        self._activeIdxList = samples[:, 0].to(torch.int64) # (B)
        samples             = du.undoIdxDimension(samples) # (B, D)
        self._activeSamples = self._prepareInputBatch(samples)
        self._isExecuted[:] = [False]*self._numTotalToOptimize

    def _setExecStatus(self, objective: torch.Tensor, objIdx: int):
        """
            The purpose of this routine is to:
              1-) Decide on whether the objective is executed and 
              2-) Replace "UNPROC_ITEM_PH" with zero tensor to avoid any trouble.
        """
        if (
            not torch.equal(objective.cpu(), du.UNPROC_ITEM_PH) and 
            (
                self._optimMode != OptimMode.TRAINING or 
                (
                    hasattr(objective, 'grad_fn') and 
                    objective.grad_fn is not None
                )
            )
        ):
            self._isExecuted[objIdx] = True
        else:
            objective = torch.tensor(0.).to(self._device)
        return objective

    def __call__(self, samples: torch.Tensor, *args, isOnlyExec=False, **kwargs):
        """
        Calculates the cost to be minimized.

        Args:
            samples (torch.Tensor): Batch of samples passed to every cost and constraint registered to 
            this 'Optimizer' instance (B, D+1).
        Returns:
            (torch.Tensor, torch.Tensor): (
                One-dimensional tensor of cost functions of shape (C), C=# cost functions, 
                One-dimensional tensor of constraints of shape (Co), Co=# of constraints
            )
        """
        # 1-) Initialize the optimization step
        self._initStep(samples, *args, isOnlyExec=isOnlyExec, **kwargs)
        # if self._optimMode == OptimMode.TRAINING:
        #     for aL in self._augLag:
        #         aL.setActiveParams(self._activeIdxList)

        costList = []
        cnstList = []
        diagList = []

        # 2-) Evaluate cost functions
        for i, (name, costF) in enumerate(self._costFuncs.items()):
            if not self.isCCActive(name):
                costList.append(torch.tensor(0.).to(self._device)) # Placeholder
                continue

            if self._isSimpleBenchmarkOn:
                cost, timeCost = bu.simpleFuncBenchmark(costF, self._activeSamples, *args, **kwargs)
                self._simpleBenchmarks[i] += timeCost
            else:
                cost = costF(self._activeSamples, *args, **kwargs) # Scalar tensor

            cost = self._setExecStatus(cost, i)
            self._doBookKeeping(name, cost) # Record cost

            if self._optimMode == OptimMode.TRAINING and self.isScalingOnForCC(name):
                # To avoid in-place update for tensors taking place in the loss
                s    = self._scaleFactors[i]
                cost = s * cost
                self._doBookKeeping(name, cost, isScaled=True)
            costList.append(cost)

        # 3-) Evaluate constraints
        for i, (name, constr) in enumerate(self._constraints.items()):
            if not self.isCCActive(name):
                cnstList.append(torch.tensor(0.).to(self._device)) # Placeholder
                continue
            if self._isSimpleBenchmarkOn:
                cnst, timeCnst = bu.simpleFuncBenchmark(constr, self._activeSamples, *args, **kwargs)
                self._simpleBenchmarks[self._numCosts+i] += timeCnst
            else:
                cnst = constr(self._activeSamples, *args, **kwargs) # (B)

            cnst = self._setExecStatus(cnst, self._numCosts+i)
            self._doBookKeeping(name, cnst) # Record constraint

            # Passing through penalty before returning the final constraint
            cnst = eu.quadExtPenalty(cnst, self._t)
            self._doBookKeeping(name, cnst, isScaled=False, isPenalized=True)

            # if self._optimMode == OptimMode.TRAINING:
            #     if self._trainStep > 1:
            #         self._augLag[i].updateMultipliers(cnst)
            #     cnst = self._augLag[i].compute(cnst)
            # else:
            #     cnst = cnst.mean()

            if self._optimMode == OptimMode.TRAINING and self.isScalingOnForCC(name):
                # To avoid in-place update for tensors taking place in the loss
                s    = self._scaleFactors[self._numCosts+i]
                cnst = s * cnst
                self._doBookKeeping(name, cnst, isScaled=True, isPenalized=True) # Scalar tensor
            cnstList.append(cnst)

        # 4-) Evaluate step diagnostics
        for i, (name, diag) in enumerate(self._stepDiags.items()):
            if not self.isCCActive(name):
                diagList.append(torch.tensor(float('nan'), device=self._device)) # Placeholder
                continue

            if self._isSimpleBenchmarkOn:
                diag, timeDiag = bu.simpleFuncBenchmark(diag, self._activeSamples, *args, **kwargs)
                self._simpleBenchmarks[self._numTotalToOptimize+i] += timeDiag
            else:
                diag = diag(self._activeSamples, *args, **kwargs)

            if diag is None:
                diag = torch.tensor(float('nan'), device=self._device)
            else:
                self._doBookKeeping(name, diag) # Record step diagnostic

            diagList.append(diag.detach())

        # 5-) Store step results for class-wide post-step operations
        self._lastCostList = costList
        self._lastCnstList = cnstList
        self._lastDiagList = diagList

        # 6-) Eliminate not-executed costs and constraints and stack the the final result
        if isOnlyExec:
            if self._numCosts > 0:
                costList = [c for i, c in enumerate(costList) if self._isExecuted[i]]
            if self._numConstraints > 0:
                cnstList = [
                    c for i, c in enumerate(cnstList) 
                    if self._isExecuted[self._numCosts+i]
                ]

        # 7-) Finalize the optimization step and return the result
        # Training's status-update is done in '_beforeStepCallback', 
        # but for testing/validation, we do it here
        if self._optimMode != OptimMode.TRAINING:
            self._updateOptimStats()
        self._endStep()

        return self._stackFinalResult(costList, cnstList)

    def _endStep(self):
        if self._optimMode == OptimMode.TRAINING:
            self._trainStep += 1
        elif self._optimMode == OptimMode.VALIDATION:
            self._validStep += 1
        else:
            self._testStep += 1
        # Invalidate data related to the previous step
        self._activeIdxList = None
        self._activeSamples = None

    @assertTraining
    def endEpoch(self, logFile: TextIOBase=None):
        """
        Finalize the optimizer for the given epoch (starting at 0). Call this function after every epoch.
        TODO: Use distributed cost to update scheduler and log stats only in master proc.

        Args:
            logFile: If non-empty, it logs the status of the optimizer for the training epoch (default: None).

        @notes Call this method after validation and/or testing, if there is any, is/are completed.
        """
        # Turn off the measuring execution time for each cost function and constraint after the very first 
        # epoch!
        if self._isSimpleBenchmarkOn:
            print("+"*50, flush=True)
            print(f"  Average execution times for {type(self).__name__}:", flush=True)
            (_, numSteps) = self.getOptimStats()
            for i, (ns, cc) in enumerate(zip(numSteps, self._ccNames)):
                if ns.item() > 0:
                    print(
                        f"\t-{cc}: {bu.formatTime(self._simpleBenchmarks[i].item() / ns.item())}", 
                        flush=True
                    )
                else:
                    print(f"\t-{cc}: Executed zero times!")
            print("+"*50, flush=True)
            self._isSimpleBenchmarkOn = False

        # Constraint-related update
        if self.isAnyCnstActive():
            epochTen = torch.tensor(self._epoch, device=self._device)
            self._t  = eu.updateQuadExtPenaltyT(
                epochTen, 
                initT=self._initT, 
                maxT=self._maxT, 
                tau=0.2 * self._numEpochs
            )

        # Prepare the epoch message of the optimizer
        if logFile:
            msg  = f"{'+'*50}\n"
            msg += f'{type(self).__name__} status: \n'
            if any(self._isScalingOn) and self._numTotalToOptimize > 1:
                msg += '  +Scaling (runningMean / factor): \n'
                for n, r, s in zip(self._ccNames, self._runningMeans, self._scaleFactors):
                    msg += f'\t-{n}: {r} / {s}\n'
            if self._numConstraints > 0:
                msg += '  +quadExtPenalty:\n'
                msg += f"\t-t: {self._t}"

        # Record average cost value for the epoch
        for hList, grpName in zip(self._epochCCHistory, self._optimGroups.keys()):
            if not self.isOptimGrpActive(grpName):
                continue
            (costs, numSteps) = self.getNonZeroOptimStats(costGroup=grpName)
            if numSteps.numel() > 0:
                hList.append((costs / numSteps).mean())
                if logFile:
                    msg += f"\t-{grpName}#epoch-avgCost: {self._epoch}-{hList[-1]:.4e}\n"
            else:
                hList.append(torch.tensor(0.).to(self._device))

        # Record scheduler data and update if it is of 'ReduceLROnPlateau' type
        for n, s in self._schedulerDict.items():
            if s is None or not self.isOptimGrpActive(n):
                continue

            bkSchedName       = n + BK_SCH_STEP_SUFFIX
            (costs, numSteps) = self.getNonZeroOptimStats(costGroup=n)
            if numSteps.numel() > 0:
                avgCost = (costs / numSteps).mean()
                # TODO: What if its optimizer is never active for the entire epoch?
                if isinstance(s, torch_optim.lr_scheduler.ReduceLROnPlateau):
                    s.step(avgCost)

            # List[float], len=# of groups within particular optimization group
            lastLR = s.get_last_lr()
            lastLR = torch.stack(
                [torch.tensor(lr) for lr in lastLR], dim=0
            ).unsqueeze(0) # (1, Gr)

            if self._schVerbose:
                if self._bookKeeping.exists(bkSchedName):
                    oldLRs = self._bookKeeping.getEntry(bkSchedName) # (E, Gr)
                    self._bookKeeping.addEntry(
                        bkSchedName, 
                        torch.concatenate([oldLRs, lastLR], dim=0) # (E+1, Gr)
                    )
                else:
                    self._bookKeeping.addEntry(bkSchedName, lastLR)

            # Prepare scheduler message
            if logFile:
                msg += f'  +{bkSchedName}:\n'
                msg += f"\t-Learning rates: {lastLR}\n"

        # End of epoch-recording
        if logFile:
            msg += f"{'+'*50}\n"
            logFile.write(msg)
            logFile.flush()

        # Reset epoch status for the next round
        self._epoch    += 1
        self._trainStep = 0
        self._validStep = 0
        self._testStep  = 0

        self.resetOptimStats()

    def getModeNumSteps(self, optimMode: OptimMode=None):
        if optimMode is None:
            optimMode = self._optimMode
        # Return relevant number of steps
        if optimMode == OptimMode.TESTING:
            return self.testStep
        elif optimMode == OptimMode.TRAINING:
            return self.trainStep
        else:
            return self.validStep

    @property
    def numBatches(self):
        return self._numBatches

    @property
    def numEpochs(self):
        return self._numEpochs

    @property
    def numSteps(self):
        return self._numSteps

    @property
    def valSteps(self):
        return self._valSteps

    @property
    def activeIdxList(self):
        return self._activeIdxList

    @property
    def model(self):
        return self._model

    @property
    def module(self):
        return self._module

    @property
    def optimizerDict(self):
        return self._optimizerDict

    @property
    def schedulerDict(self):
        return self._schedulerDict

    @property
    def isParetoOn(self):
        return self._isParetoOn

    @property
    def paretoWarmup(self):
        return self._paretoWarmup

    @property
    def paretoDict(self):
        return self._paretoDict

    @property
    def paretoTrack(self):
        return self._paretoTrack

    @property
    def schVerbose(self):
        return self._schVerbose

    @property
    def device(self):
        return self._device

    @property
    def t(self):
        return self._t

    @property
    def optimNames(self):
        return self._optimGroups.keys()

    @property
    def costFuncs(self):
        return self._costFuncs

    @property
    def constraints(self):
        return self._constraints

    @property
    def stepDiags(self):
        return self._stepDiags

    @property
    def numCosts(self):
        return self._numCosts

    @property
    def numConstraints(self):
        return self._numConstraints

    @property
    def numTotalToOptimize(self):
        return self._numTotalToOptimize

    @property
    def numStepDiags(self):
        return self._numStepDiags

    @property
    def smoothing(self):
        return self._smoothing
    # TODO: Add a safeguard to avoid non-existing attribute, as 
    # such fields are only available in 'training' mode
    @property
    def runningMeans(self):
        return self._runningMeans if any(self._isScalingOn) else None

    @property
    def scaleFactors(self):
        return self._scaleFactors if any(self._isScalingOn) else None

    @assertTraining
    def epochCCHistory(self, optimGrpName: str):
        optimGrpIdx = self.getOptimGrpIdx(optimGrpName)
        return self._epochCCHistory[optimGrpIdx]

    @property
    def epoch(self):
        return self._epoch

    @property
    def trainStep(self):
        return self._trainStep

    @property
    def validStep(self):
        return self._validStep

    @property
    def testStep(self):
        return self._testStep

    @property
    def isExecuted(self):
        return self._isExecuted

    @property
    def initialOptimMode(self):
        return self._initialOptimMode

    @property
    def optimMode(self):
        return self._optimMode

    @optimMode.setter
    def optimMode(self, optimMode: OptimMode):
        if (
            self._initialOptimMode == OptimMode.TESTING and 
            optimMode != OptimMode.TESTING
        ):
            raise ValueError(
                f"If initial mode is set to TESTING, "
                f"the current mode cannot be set to any other mode"
            )
        self._optimMode = optimMode
        if optimMode != OptimMode.TRAINING:
            self.module.modelMode = mc.ModelMode.TESTING
        else:
            self.module.modelMode = mc.ModelMode.TRAINING

    # ################################################################# #
    # ######### torch-style state saving/restoring utilities ########## #
    # ################################################################# #
    def _checkForNewModule(self, module: nn.Module):
        """
        Subclasses should override for additional compatibility issues of the new module.
        Don't do any post-update operations here! Implement them by overriding 'updateModel' 
        and calling the super class' 'updateModel' first.
        """
        pass

    def updateModel(self, model: nn.Module):
        newModule = model.module if isinstance(model, DDP) else model
        # We demand exact same types
        if type(newModule) is not type(self._module):
            raise TypeError(
                f"Expected modules of the same type, "
                f"got {type(newModule).__name__} and {type(self._module).__name__}."
            )

        # Additional controls
        self._checkForNewModule(newModule)

        # Update parameters for optimizers and all other objects; e.g. Pareto optimizers
        with torch.no_grad():
            for p, newP in zip(self._module.parameters(), newModule.parameters()):
                p.copy_(newP)

    def _extra_state_dict(self) -> dict:
        """
        Hook for subclass-specific optimizer state.
        """
        return {}

    def _load_extra_state_dict(self, state: dict, strict: bool = True) -> None:
        """
        Hook for restoring subclass-specific optimizer state.
        """
        return None

    @torch.no_grad()
    def state_dict(self) -> dict:
        # Ensure that it is the beginning of a particular epoch, when restored, as many state variables 
        # may depend on them being reset.
        if self._trainStep != 0 or self._validStep != 0 or self._testStep != 0:
            raise ValueError(
                "Elapsed steps should be equal to 0; i.e. should be beginning of the next epoch: "
                f"saved (train|valid|test): {self.trainStep}|{self.validStep}|{self.testStep}"
            )

        state = {
            "initialOptimMode": self._initialOptimMode.name, 
            "epoch": int(self._epoch),
            "trainStep": int(self._trainStep), 
            "validStep": int(self._validStep), 
            "testStep": int(self._testStep), 
            "isSimpleBenchmarkOn": bool(self._isSimpleBenchmarkOn), 
            "t": self._t.clone(), 

            "extra": self._extra_state_dict()
        }

        if self._initialOptimMode == OptimMode.TRAINING:
            trainingState = {
                "optimAcStat": copy.deepcopy(self._optimAcStat), 
                "torchOptimizers": {
                    name: optim.state_dict()
                    for name, optim in self._optimizerDict.items()
                },
                "schedulers": {
                    name: (
                        None if scheduler is None else scheduler.state_dict()
                    )
                    for name, scheduler in self._schedulerDict.items()
                },

                "isScalingOn": list(self._isScalingOn),
                "runningMeans": (
                    None
                    if not any(self._isScalingOn)
                    else self._runningMeans.detach().clone()
                ),
                "scaleFactors": (
                    None
                    if not any(self._isScalingOn)
                    else self._scaleFactors.detach().clone()
                ),

                # Pareto-related state. No need for ParetoTracker, as checkpnt saving 
                # is always assumed to be post-epoch operation.   
                "isParetoOn": copy.deepcopy(self._isParetoOn), 
                "paretoWarmup": copy.deepcopy(self._paretoWarmup), 
                "paretoDict": {
                    n : None if p is None else p.state_dict()
                    for n, p in self._paretoDict.items()
                }
            }

            # Add if any loss history exists
            lossHistoryDict = {}
            for n, hist in zip(self._optimGroups.keys(), self._epochCCHistory):
                if hist:
                    lossHistoryDict[n] = torch.stack(hist, dim=0)
                else:
                    lossHistoryDict[n] = None
            trainingState["lossHistoryDict"] = lossHistoryDict

            # Update global state with the training one
            state.update(trainingState)

        return state

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool = True) -> None:

        initialOptimMode = OptimMode[state["initialOptimMode"]]
        if initialOptimMode != self._initialOptimMode:
            raise ValueError(
                "Initial optimization mode configuration mismatch: "
                f"saved={initialOptimMode}, current={self._initialOptimMode}"
            )

        self._epoch               = int(state["epoch"])
        self._trainStep           = int(state["trainStep"])
        self._validStep           = int(state["validStep"])
        self._testStep            = int(state["testStep"])
        self._isSimpleBenchmarkOn = bool(state["isSimpleBenchmarkOn"])

        self._t.copy_(
            state["t"].to(
                device=self._device, 
                dtype=self._t.dtype
            )
        )

        self._load_extra_state_dict(
            state.get("extra", {}),
            strict=strict
        )

        # Rest of the state variables are not defined unless the initial optimizer is 
        # set to 'TRAINING'
        if self._initialOptimMode != OptimMode.TRAINING:
            return

        savedScaling = list(state["isScalingOn"])
        if strict and savedScaling != list(self._isScalingOn):
            raise ValueError(
                "Optimizer scaling configuration mismatch: "
                f"saved={savedScaling}, current={list(self._isScalingOn)}"
            )

        isParetoOn = OrderedDict(state["isParetoOn"])
        if isParetoOn != self._isParetoOn:
            raise ValueError(
                "ParetoOptimizer optimGroups state configuration mismatch: "
                f"saved={isParetoOn}, current={self._isParetoOn}"
            )
        paretoWarmup = OrderedDict(state["paretoWarmup"])
        if strict and paretoWarmup != self._paretoWarmup:
            raise ValueError(
                "ParetoOptimizer warmup configuration mismatch: "
                f"saved={paretoWarmup}, current={self._paretoWarmup}"
            )

        optimAcStat = OrderedDict(state["optimAcStat"])
        for n, s in optimAcStat.items():
            if n not in self._optimAcStat:
                if strict:
                    raise KeyError(
                        f"Saved optimizer group '{name}' is missing."
                    )
                continue

            self._optimAcStat[n] = s

        for name, optimState in state["torchOptimizers"].items():
            if name not in self._optimizerDict:
                if strict:
                    raise KeyError(
                        f"Saved optimizer group '{name}' is missing."
                    )
                continue

            self._optimizerDict[name].load_state_dict(optimState)

        for name, schedulerState in state["schedulers"].items():
            if schedulerState is None:
                continue

            if name not in self._schedulerDict:
                if strict:
                    raise KeyError(
                        f"Saved scheduler group '{name}' is missing."
                    )
                continue

            scheduler = self._schedulerDict[name]
            if scheduler is None:
                if strict:
                    raise ValueError(
                        f"Saved scheduler state exists for '{name}', "
                        "but no scheduler is instantiated."
                    )
                continue

            scheduler.load_state_dict(schedulerState)

        if any(self._isScalingOn):
            self._runningMeans.copy_(
                state["runningMeans"].to(
                    device=self._device,
                    dtype=self._runningMeans.dtype
                )
            )
            self._scaleFactors.copy_(
                state["scaleFactors"].to(
                    device=self._device,
                    dtype=self._scaleFactors.dtype
                )
            )

        paretoDict = state["paretoDict"]
        for n, s in paretoDict.items():
            if s is None:
                continue

            if n not in self._paretoDict:
                if strict:
                    raise KeyError(
                        f"Saved Pareto optimizer group '{n}' is missing."
                    )
                continue

            if self._paretoDict[n] is None:
                if strict:
                    raise ValueError(
                        f"Saved Pareto state exists for group '{n}', "
                        "but no Pareto optimizer is instantiated."
                    )
                continue

            self._paretoDict[n].load_state_dict(s, strict=strict)

        # Restore loss history
        lossHistoryDict = dict(state["lossHistoryDict"])
        for n, sv in lossHistoryDict.items():
            if not (n in self._optimGroups.keys()):
                if strict:
                    raise ValueError(
                        f"Saved epoch history state exists for optimization group '{n}', "
                        "but no epoch history for that group is instantiated."
                    )
                else:
                    continue

            # Restore the history list
            idx = self.getOptimGrpIdx(n)
            if sv is None:
                self._epochCCHistory[idx] = []
            else:
                sv = sv.to(self._device) # Move to correct device
                sv = [v[0] for v in torch.split(sv, 1, dim=0)] # Convert to a list of scalars
                self._epochCCHistory[idx] = sv


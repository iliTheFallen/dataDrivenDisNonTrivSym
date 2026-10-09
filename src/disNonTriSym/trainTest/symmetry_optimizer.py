import math
from typing import List, Optional, Sequence, Literal, Union, Dict
import warnings
from collections import OrderedDict
from functools import wraps
from io import TextIOBase
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev
import torch.optim as torch_optim
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.config import model_conf as mc
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.eqn import eqn_utils as eu
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.data import data_utils as du
from disNonTriSym.model.cached_vecField import CacheArg
from disNonTriSym.model.symmetry_generator import SymmetryGenerator
from disNonTriSym.model.generators import Generators
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode, OptimModeDict
from disNonTriSym.trainTest import optim_utils as ou

# Costs and constraints for discovery of 'Intrinsic Symmetry Generators'
J_NLU_DEP   = "_nonLinUDepCost"  # Cost for preventing generators from having non-linear u-dependence
J_INF_SYM   = "_infSymCost"      # Cost for infinitesimal symmetry condition
J_LIN_IND   = "_linIndCost"      # Cost for linearly independent vector field system
C_NON_CNST  = "_nonCnstCnstr"    # Constraint for avoiding 'constant-generator' trap
C_NON_TRIV  = "_nonTrivCnstr"    # Constraint for avoiding any generator to live in the Cartan distribution
C_RES       = "_resCnstr"        # Constraint for avoiding any generator to be lower than dataset resolution
C_ANTI_SLTN = "_antiSltnCnstr"   # Constraint for avoiding any generator to be lower than dataset resolution

# Single optimization group
SYM_OPTIM_GRP_COST = '_symOptimGrpCost'

# Objective values, that could be used within the decision criteria for admitting an 
# 'Intrinsic Symmetry Generators'. "symDis" prefix stands for symmetry-discovery.
BK_CR_INF_COST        = "symDisCrInfCost"
BK_CR_REL_INF_COST    = "symDisCrRelInfCost"
BK_CR_NUM_SATIS       = "symDisCrNumSatis"
BK_CR_V_NRM           = "symDisCrVNorm"
BK_CR_Q_NRM           = "symDisCrQNorm"
BK_CR_COS_SIM_COST    = "symDiscCrCosSimCost"
BK_CR_LI_REL_ORT      = "symDiscCrRelOrt"
BK_CR_LI_REL_SUM      = "symDiscCrRelSum"
BK_CR_LI_REL_ORT_ANCH = "symDiscCrRelOrtAnch" # TODO: Remove it
BK_CR_LI_REL_SUM_ANCH = "symDiscCrRelSumAnch" # TODO: Remove it
BK_CR_G_FLOOR         = "symDisCrGFloor"


class AdaptiveOneCycleScheduler(object):
    def __init__(
        self, 
        optimizer: torch_optim.Optimizer, 
        numGens: int, 
        startMaxLR: float, 
        totalSteps: int, 
        startPCTStart: int, 
        startDivFactor: float, 
        startFinalDivFactor: float
    ):
        self._optimizer           = optimizer
        self._numGens             = numGens
        self._totalSteps          = totalSteps
        self._startPCTStart       = startPCTStart
        self._startDivFactor      = startDivFactor
        self._startFinalDivFactor = startFinalDivFactor
        self._baseMaxLR           = startMaxLR
        self._numGensMod          = numGens // 5
        self._scheduler           = self._createScheduler()

    def _createScheduler(self):
        """
        TODO: Make all params configurable
        """
        self._maxLR          = 1.8 * (self._baseMaxLR * (0.98 ** self._numGensMod))  # Reduce LR slightly per generator
        self._divFactor      = self._startDivFactor + 1 * self._numGensMod  # Gradually increase div_factor
        self._finalDivFactor = self._startFinalDivFactor + 10 * self._numGensMod  # More gradual decay for later generators
        self._pctStart       = max(self._startPCTStart - 0.015 * self._numGensMod, 0.1)  # Shrink warmup phase, but not too much

        return torch_optim.lr_scheduler.OneCycleLR(
            self._optimizer, 
            max_lr=self._maxLR,
            total_steps=self._totalSteps,
            pct_start=self._pctStart,
            anneal_strategy='cos', # 'cos' or 'linear'
            div_factor=self._divFactor,
            final_div_factor=self._finalDivFactor
        )

    def step(self):
        """Step through the scheduler."""
        self._scheduler.step()

    def get_last_lr(self):
        return self._scheduler.get_last_lr()

    def __str__(self):
        msg  = "AdaptiveOneCycleScheduler parameters:\n"
        msg += f"  +numGens       : {self._numGens}\n"
        msg += f"  +numGensMod    : {self._numGensMod}\n"
        msg += f"  +totalSteps    : {self._totalSteps}\n"
        msg += f"  +maxLR         : {self._maxLR}\n"
        msg += f"  +pctStart      : {self._pctStart}\n"
        msg += f"  +divFactor     : {self._divFactor}\n"
        msg += f"  +finalDivFactor: {self._finalDivFactor}"
        return msg

# ================================================================
# Calculates the norm of a given object of shape (B, D), whose 
# D dimension is split into jet subspaces and hence, requires a 
# block-wise normalization.
# ================================================================
BlckNormMode = Literal["on", "off", "mix"]

class BlockNormEMA(object):
    """
    @author ChatGPT
    Tracks EMA of RMS scale per block, for on-shell and off-shell streams,
    and returns a block-normalized magnitude usable as a denominator
    or a diagnostic.

    blocks: list of tensors, each (B, Dk) or (B,)
    scale estimate per block uses RMS over (B, Dk): sqrt(mean(x^2)).
    """
    def __init__(
        self, 
        blkSize: Sequence[int], 
        device: torch.device, 
        beta: float=0.99, 
        eps: float=1e-12, 
        alphaMix: float=0.5
    ):
        self._blkSize   = blkSize
        self._device    = device
        self._numBlocks = len(self._blkSize)
        self._beta      = beta
        self._eps       = eps
        self._alphaMix  = alphaMix  # s_mix = alpha*s_on + (1-alpha)*s_off
        self._pauseCnt  = -1
        # Running scales for on and off shell samples
        self._sOn     = torch.ones(self._numBlocks, device=device)
        self._sOff    = torch.ones(self._numBlocks, device=device)
        self._initOn  = torch.zeros(self._numBlocks, device=device, dtype=torch.bool)
        self._initOff = torch.zeros(self._numBlocks, device=device, dtype=torch.bool)

    @torch.no_grad()
    def _rmsBlock(self, blk: torch.Tensor) -> torch.Tensor:
        # blk: (B, Dk) or (B,)
        if blk.dim() == 1:
            x = blk
        else:
            x = blk.reshape(-1)
        # RMS = sqrt(mean(x^2))
        return torch.sqrt(torch.mean(x * x) + self._eps)

    @torch.no_grad()
    def update(
        self, 
        blocks: Union[Sequence[torch.Tensor], torch.Tensor], 
        stream: Literal["on", "off"]
    ) -> None:
        if not isinstance(blocks, torch.Tensor) and len(blocks) != self._numBlocks:
            raise ValueError(f"Expected {self._numBlocks} blocks, got {len(blocks)}.")

        if isinstance(blocks, torch.Tensor):
            blocks = torch.split(blocks.detach(), self._blkSize, dim=-1)

        s    = self._sOn if stream == "on" else self._sOff
        init = self._initOn if stream == "on" else self._initOff

        for k, blk in enumerate(blocks):
            rms = self._rmsBlock(blk.detach())
            if not init[k]:
                s[k]    = rms
                init[k] = True
            else:
                s[k] = self._beta * s[k] + (1.0 - self._beta) * rms # EMA

    @torch.no_grad()
    def scales(self, mode: BlckNormMode = "mix") -> torch.Tensor:
        if mode == "on":
            return self._sOn
        if mode == "off":
            return self._sOff

        # mode == "mix" with sensible startup behavior
        a    = float(self._alphaMix)
        sMix = a * self._sOn + (1.0 - a) * self._sOff

        # If only one stream is initialized for a block, trust that one.
        onlyOn  = self._initOn & (~self._initOff)
        onlyOff = self._initOff & (~self._initOn)
        neither = (~self._initOn) & (~self._initOff)

        sMix = torch.where(onlyOn,  self._sOn,  sMix)
        sMix = torch.where(onlyOff, self._sOff, sMix)
        sMix = torch.where(neither, torch.ones_like(sMix), sMix)  # just in case

        return sMix # (numBlocks, )

    def blkNorm(
        self, 
        x: torch.Tensor, 
        *,
        mode: BlckNormMode="mix",
        updateStream: Optional[Literal["on", "off"]]=None, 
        scaleOverrides: torch.Tensor=None, 
        isDetach: Optional[bool]=True
    ) -> torch.Tensor:
        """
        Returns per-sample block-normalized magnitude: (B,).

        mode:
          - "mix" (recommended): uses mixed scales for both J_sym and J_ind
          - "on" / "off": uses that stream's EMA scales

        updateStream:
          - "on" or "off" to update the corresponding EMA using these blocks
          - None to not update
        """
        blocks = torch.split(x, self._blkSize, dim=-1)
        if updateStream is not None and self._pauseCnt < 0:
            self.update(blocks, stream=updateStream)

        if scaleOverrides is None:
            s = self.scales(mode=mode)  # (numBlocks,)
        else:
            s = scaleOverrides

        # per-sample sum_k ||blk_k(b)|| / (s_k + eps)
        B   = blocks[0].shape[0]
        out = torch.zeros(B, device=self._device)

        for k, blk in enumerate(blocks):
            blk2d = blk if blk.dim() > 1 else blk[:, None]
            blk2d = blk2d.detach() if isDetach else blk2d
            # per-sample L2 norm over coordinates of this block
            # Even if each block is scaled so its RMS is ~1, blocks with more coordinates 
            # tend to have larger \ell^2 norms just because of dimension: 
            # \\mathbb{E}\\|z\\|_2 \sim \\sqrt{D_k} when components are comparable.
            bn  = torch.linalg.vector_norm(blk2d, ord=2, dim=-1)  # (B,)
            Dk  = blk2d.shape[-1]
            out = out + bn / ((s[k] + self._eps) * (Dk ** 0.5)) # (B, )

        return out

    def whitenBlocks(
        self,
        blocks: Sequence[torch.Tensor],
        *,
        mode: BlckNormMode="mix",
        updateStream: Optional[Literal["on", "off"]]=None, 
        scaleOverrides: torch.Tensor=None
    ) -> Sequence[torch.Tensor]:
        """
        Returns whitened blocks: blk_k / (s_k * sqrt(Dk)).
        Shapes preserved: each output block is (B, Dk) (or (B,1) if input was (B,)).
        """
        if updateStream is not None and self._pauseCnt < 0:
            self.update(blocks, stream=updateStream)

        if scaleOverrides is None:
            s = self.scales(mode=mode)  # (numBlocks,)
        else:
            s = scaleOverrides

        outBlocks = []
        for k, blk in enumerate(blocks):
            blk2d = blk if blk.dim() > 1 else blk[:, None]
            Dk    = blk2d.shape[-1]
            denom = (s[k] + self._eps) * (Dk ** 0.5)
            outBlocks.append(blk2d / denom)

        return outBlocks

    def whitenVec(
        self,
        x: torch.Tensor,
        *,
        mode: BlckNormMode="mix",
        updateStream: Optional[Literal["on", "off"]]=None, 
        scaleOverrides: torch.Tensor=None
    ) -> torch.Tensor:
        """
        Whiten a (B, D) vector by splitting into blocks and scaling each block.
        Returns (B, D).
        """
        blocks  = torch.split(x, self._blkSize, dim=-1)
        wblocks = self.whitenBlocks(
            blocks,
            mode=mode,
            updateStream=updateStream, 
            scaleOverrides=scaleOverrides
        )
        return torch.cat(wblocks, dim=-1)

    def unwhitenBlocks(
        self,
        blocks: Sequence[torch.Tensor],
        *,
        mode: BlckNormMode="mix", 
        scaleOverrides: torch.Tensor=None
    ) -> Sequence[torch.Tensor]:
        """
        Returns unwhitened blocks: blk_k * (s_k * sqrt(Dk)).
        Shapes preserved: each output block is (B, Dk) (or (B,1) if input was (B,)).
        """

        if scaleOverrides is None:
            s = self.scales(mode=mode)  # (numBlocks,)
        else:
            s = scaleOverrides

        outBlocks = []
        for k, blk in enumerate(blocks):
            blk2d = blk if blk.dim() > 1 else blk[:, None]
            Dk    = blk2d.shape[-1]
            num   = (s[k] + self._eps) * (Dk ** 0.5)
            outBlocks.append(num * blk2d)

        return outBlocks

    def undoWhiteningVec(
        self, 
        x: torch.Tensor, 
        *, 
        mode: BlckNormMode="mix", 
        scaleOverrides: torch.Tensor=None
    ) -> torch.Tensor:
        blocks  = torch.split(x, self._blkSize, dim=-1)
        ublocks = self.unwhitenBlocks(
            blocks,
            mode=mode,
            scaleOverrides=scaleOverrides
        )
        return torch.cat(ublocks, dim=-1)

    def pauseEMAUpdate(self, period: int):
        self._pauseCnt = period - 1

    def decPauseCnt(self):
        if self._pauseCnt < 0:
            return
        self._pauseCnt -= 1

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "blkSize": tuple(self._blkSize),
            "beta": float(self._beta),
            "eps": float(self._eps),
            "alphaMix": float(self._alphaMix),
            "pauseCnt": int(self._pauseCnt),

            "sOn": self._sOn.detach().clone(),
            "sOff": self._sOff.detach().clone(),
            "initOn": self._initOn.detach().clone(),
            "initOff": self._initOff.detach().clone(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        if strict:
            if tuple(state["blkSize"]) != tuple(self._blkSize):
                raise ValueError(
                    "BlockNormEMA block-size mismatch: "
                    f"saved={tuple(state['blkSize'])}, "
                    f"current={tuple(self._blkSize)}"
                )

            if float(state["beta"]) != float(self._beta):
                raise ValueError(
                    "BlockNormEMA beta mismatch: "
                    f"saved={state['beta']}, current={self._beta}"
                )

            if float(state["alphaMix"]) != float(self._alphaMix):
                raise ValueError(
                    "BlockNormEMA alphaMix mismatch: "
                    f"saved={state['alphaMix']}, current={self._alphaMix}"
                )

        self._pauseCnt = int(state["pauseCnt"])

        self._sOn.copy_(
            state["sOn"].to(device=self._device, dtype=self._sOn.dtype)
        )
        self._sOff.copy_(
            state["sOff"].to(device=self._device, dtype=self._sOff.dtype)
        )
        self._initOn.copy_(
            state["initOn"].to(device=self._device, dtype=self._initOn.dtype)
        )
        self._initOff.copy_(
            state["initOff"].to(device=self._device, dtype=self._initOff.dtype)
        )


# TODO: Remove "points" and/or "pointsBar" args from cost/constraint functions if unnecessary.
# TODO: Change its name into SymDiscoveryOptimizer
class SymmetryOptimizer(Optimizer):
    """
    Legacy optimizer implementing the earlier fully optimization-based symmetry-discovery
    formulation discussed in Secs. III-A and III-B of the manuscript.

    This class is retained for methodological reference and is not used by the current
    operator-theoretic discovery workflow or by the numerical experiments reported in
    the manuscript. In particular, solution-dependence and non-constancy quantities
    retained here are treated as diagnostics rather than as active optimization
    constraints.

    The optimizer acts on a single trainable vector field at a time while keeping the
    parameters of previously trained vector fields fixed. It therefore represents the
    historical sequential multi-objective optimization route rather than the current
    KANDict/operator-theoretic implementation.
    """
    def __init__(
        self, 
        eqn: Equation, 
        model: nn.Module, 
        numEpochs: int, 
        numSteps: int, 
        valSteps: int=-1, 
        optimNames: List[str]=[], # For subgroups
        optimMode: OptimMode=OptimMode.TRAINING, 
        # **************************************************
        optims: List[str]=['AdamW'], 
        learningRate: List[float]=[0.0003], 
        hasScheduler: List[bool]=[True], 
        pctStart: List[float]=[0.3], 
        divFactor: List[float]=[10.0], 
        finalDivFactor: List[float]=[10.0], 
        isScalingOn: List[bool]=[True], 
        isParetoOn: List[bool]=[True], 
        paretoWarmup: List[int]=[-1], 
        # **************************************************
        schVerbose: bool=True, 
        initT: float=5.0, 
        smoothing: float=0.9, 
        isSimpleBenchmarkOn: bool=False, 
        device: torch.device=torch.device('cpu'), 
        bookKeeping: BookKeeping=None,
        minBlockRMS: float=5.0e-3,
        ntrRatioThreshold: float=2.0e-3,
        adamBetas: List[float]=TrainTestConf().trainTest_adamBetas,
        weightDecay: float=TrainTestConf.trainTest_weightDecay
    ):
        """
        @brief Initialize symmetry optimization and its current metric targets.
        @param adamBetas Adam-family betas forwarded to the existing optimizer boundary.
        @param weightDecay Adam-family decay, without changing the SGD route.
        @param minBlockRMS Minimum block-RMS target for the norm penalty.
        @param ntrRatioThreshold Active characteristic/block-norm ratio threshold.
        @note These targets retain their existing assignment and initialization order.
        """
        module = model.module if isinstance(model, DDP) else model
        # TODO: Also check out the type for each generator and ensure that it is a 
        # subclass of 'SymmetryGenerator'.
        assert isinstance(module, Generators), \
        (
            f"SymmetryOptimizer only admits Generators or a subclass of it as its underlying model!"
        )
        # 1-) Fields used during the initialization of the super-class
        self._G = len(module)
        super().__init__(
            model, 
            numEpochs, 
            numSteps, 
            valSteps=valSteps, 
            optimMode=optimMode, 
            optimNames=[SYM_OPTIM_GRP_COST]+optimNames, 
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
        # 2-) Fields used across different tasks within the class
        self._eqn         = eqn
        self._warmup      = int(0.3 * numEpochs) # TODO: All should be configurable
        self._stepSize    = 6e-4
        self._tauMax      = 2.0
        self._tauNTR      = ntrRatioThreshold
        self._tauMin      = minBlockRMS
        self._hasCache    = []
        self._ncCum       = np.cumsum(self._eqn.jetSpace.numCoords)
        self._jacGen      = None
        self._jacGenBar   = None
        self._tauF        = SymmetryOptimizer._gradFloorDecayRate(self.numEpochs-self._warmup, r=0.1)

        # ------------ Required for equally emphasizing all jet coordinates for several objectives ------------
        blkSize         = eqn.jetSpace.numCoords.tolist()
        self._blkNrmEMA = BlockNormEMA(
            blkSize, 
            device=self.device, 
            beta=0.99, 
            eps=1e-12, 
            alphaMix=0.5, 
        )
        numCOOCoeffJet      = eqn.jetSpace.BSD * eqn.jetSpace.numInd
        blkSize             = eqn.jetSpace.numCoords[0:2].tolist() + [numCOOCoeffJet]
        self._baseBlkNrmEMA = BlockNormEMA(
            blkSize, 
            device=self.device, 
            beta=0.99, 
            eps=1e-12, 
            alphaMix=0.5, 
        )
        self._scUpdCDPrd = 100 # In terms of training steps
        self._scUpdCDCnt = 1

        # ------------ Fields required for '_linIndCost' ------------
        self._liEye        = torch.eye(self._G-1, device=self.device)
        # LI-specific metric / split / ridge
        self._liRidgeRel = 1e-10
        # Relative global tolerance
        minTol = 1e-2
        gamma  = 1.25
        maxTol = 1.0
        self._liRelTol = min(minTol * (gamma ** max(0, self._G-5)), maxTol)

        self._jacobianFit  = jacrev(self._jacHelper)

        # Log the current discovery hyper-params
        if self.initialOptimMode == OptimMode.TRAINING:
            print(
                f"  +warmup / #G / stepSize / blkSize / tauF / liRelTol: "
                f"{self._warmup} / {self._G} / {self._stepSize:.4e} / {blkSize} / {self._tauF:.4e} / "
                f"{self._liRelTol:.4e}", 
                flush=True
            )

        # Fields that could be utilized by subclasses, for various purposes, to avoid 
        # computing the same quantities for more than once.
        self._liCoeffs    = None # Coefficients for v_par - Graph-dependent
        self._liCoeffsJet = None
        self._liScales    = None

        # 3-) Additional decision-on-discovery criteria stored in the book keeper object and logging
        self._infCost    = torch.zeros((3,), device=device)
        self._infPerpNrm = torch.zeros((3, 2), device=device)
        self._infRelCost = torch.zeros((3,), device=device)
        self._infDenom   = torch.zeros((3,), device=device)
        self._numSatis   = torch.zeros((3,), dtype=torch.long, device=device)
        self._cntmMetric = torch.zeros((3,), device=device)
        # Non-triviality 
        self._vNorm      = torch.zeros((3,), device=device)
        self._qNorm      = torch.zeros((3, 4), device=device) # (mean, min, quantile(0.01), quantile(0.05))
        self._ntrRatio   = torch.zeros((3, 4), device=device) # (mean, min, quantile(0.01), quantile(0.05))
        self._ntrC       = torch.zeros((3, 4), device=device) # (c_min, c_max, c_ntr, max(c_ntr))
        self._ntrGate    = torch.zeros((3,), device=device)
        # Non-constancy
        self._gFloor     = torch.zeros((3, self._eqn.jetSpace.BSD), device=device)
        self._rowConc    = torch.zeros((3,), device=device)
        self._colConc    = torch.zeros((3,), device=device)
        # Linear independence
        self._cosSimCost = torch.zeros((3, 2), device=device) # (globalCosE, globalCosF)
        self._vDecNrm    = torch.zeros((3, 9), device=device) # (vParENrm, vPerpENrm, xiPerpENrm, varphiPerpENrm, vParNrm, vPerpNrm, xiPerpNrm, varphiPerpNrm, coeJetPerpNrm)
        self._relDec     = torch.zeros((3, 4), device=device) # (relParE, relOrtE, relParF, relOrtF)
        self._liExecCnt  = torch.zeros((3,), dtype=torch.long, device=device)
        # Anti-solution log-info
        self._antiSltGates = torch.zeros((3, 3), device=device) # (gateVert, gateUIndep, gateDanger)
        self._kerRatio     = torch.zeros((3,), device=device)
        self._phiUNrm      = torch.zeros((3,), device=device)
        self._horRatio     = torch.zeros((3,), device=device)
        self._prVPNorm     = torch.zeros((3,), device=device)
        self._depExecCnt   = torch.zeros((3,), dtype=torch.long, device=device)

    @staticmethod
    def _gradFloorDecayRate(ePost: int, r: float=0.05):
        """
        Decides what fraction r of the original floor you want 
        at the very end of training for that generator.
        ePost (int): Number of remaining epochs after the 'warmup' period.
        r (float): The percentage of the original gradient floor at the end of 
            training (default:5%).
        """
        return ePost / math.log(1 / r)

    def addCache(self, optimMode: OptimMode, dataLoader: DataLoader):
        """
        Loads evaluation of 'already-trained' symmetry generators.
        Args:
            optimMode (OptimMode): The optimization mode, which data loader is 
                associated with.
            dataLoader (torch.utils.data.DataLoader): Data loader used to evaluate 
                'already-trained' symmetry generators at.
        """
        # There is no trained symmetry generator yet!
        if self._G < 2:
            return

        if (OptimModeDict[optimMode.name] * 2) in self._hasCache:
            warnings.warn(
                f"An attempt to call 'addCache' for optimizer mode {optimMode.name} "
                "more than once"
            )
            return

        # Add evaluated generators to the cache for the specifiec optimizer mode
        ou.addSymGenCache(
            OptimModeDict[optimMode.name] * 2, # * 2 = origDL + pertDL
            self.module, 
            dataLoader, 
            self._eqn.jetSpace.D, 
            self.device, 
            genSubset=list(range(self._G-1))
        )
        # Let the optimizer know what cache is available to itself
        self._hasCache.append(OptimModeDict[optimMode.name] * 2)
        self._hasCache.append(OptimModeDict[optimMode.name] * 2 + 1)

    def generateAnchorDataset(
        self, 
        trainDL: DataLoader, 
        validDL: DataLoader=None, 
        liNumSmpl: int=65536, 
        infNumSmpl: int=2000
    ):
        """ 
        Generates anchor samples for global LI and DGN-like _infSymCost
        """

        if hasattr(self, "_infAnchorData"):
            warnings.warn("An attempt to call 'generateAnchorDataset' more than once")
            return

        self._learnedCoeJet = self._generateLearnedCoeJet(trainDL, validDL)
        (
            self._infAnchorData, 
            self._liAnchorData
        ) = self._generateAnchorData(
            trainDL, 
            infNumSmpl=infNumSmpl, 
            liNumSmpl=liNumSmpl
        )

    def _prepCacheArg(self, optimMode: OptimMode, isRegular: bool, activeIdxList=None):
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

    def _extractIdxAndPnts(self, batch: torch.Tensor, isOnShell):
        D = self._eqn.jetSpace.D

        activeIdxList = batch[:, 0].to(torch.int64) # (B)
        points        = du.undoIdxDimension(batch) # (B, 2*D)
        if isOnShell:
            (points, _) = du.splitIntoOrig_Pert(points, D, hasIdxDim=False) # on-shell sample
        else:
            (_, points) = du.splitIntoOrig_Pert(points, D, hasIdxDim=False) # on-shell sample
        points        = points.to(self.device)
        activeIdxList = activeIdxList.to(self.device)
        return (activeIdxList, points)

    def _jacCoeJetHelper(self, bndPoints: torch.Tensor):
        curSymRes = self.module(
            bndPoints, 
            isEnforceGen=True, 
            evalOrder=0, 
            genSubset=list(range(self._G-1))
        ) # (G-1, B, BSD)
        return curSymRes.sum(dim=1).view(-1) # (G-1*BSD)

    def _generateLearnedCoeJet(self, trainDL: DataLoader, validDL: DataLoader):
        """
        Called in the beginning of every training session to store coefficient jet data 
        for "already" discovered generators.
        """
        if self._G < 2:
            return None

        BSD = self._eqn.jetSpace.BSD
        P   = self._eqn.jetSpace.numInd

        jacobian = jacrev(self._jacCoeJetHelper)

        def _genItem(batch: torch.Tensor):
            # Extract off-shell samples and their indices
            (activeIdxList, pointsBar) = self._extractIdxAndPnts(batch, False)
            pointsBar                  = pointsBar[:, 0:BSD]

            learnedJac = jacobian(pointsBar).view(self._G-1, BSD, -1, BSD) # (G-1, BSD, B, BSD)
            coeffJet   = learnedJac[..., 0:P].permute(0, 2, 1, 3) # (G-1, B, BSD, P)
            coeffJet   = coeffJet.contiguous().view(self._G-1, -1, BSD*P) # (G-1, B, BSD*P)
            return (activeIdxList, coeffJet) # (B,) (G-1, B, BSD*P)

        trCoeJet = {
            "idxList"       : [], 
            "learnedCoeJet" : []
        }
        for batch in trainDL:
            (activeIdxList, coeffJet) = _genItem(batch)
            trCoeJet["idxList"].append(activeIdxList)
            trCoeJet["learnedCoeJet"].append(coeffJet)

        allIdx = torch.cat(trCoeJet["idxList"], dim=0)
        assert torch.unique(allIdx).numel() == allIdx.numel(), \
            "Duplicate indices detected in coefficient-jet cache for training dataset."

        trCoeJet["idxList"]       = du.buildIdx(allIdx) # (maxID+1,)
        trCoeJet["learnedCoeJet"] = torch.cat(trCoeJet["learnedCoeJet"], dim=1) # (G-1, S, BSD*P)

        if validDL:
            vaCoeJet = {
                "idxList"       : [], 
                "learnedCoeJet" : []
            }
            for batch in validDL:
                (activeIdxList, coeffJet) = _genItem(batch)
                vaCoeJet["idxList"].append(activeIdxList)
                vaCoeJet["learnedCoeJet"].append(coeffJet)

            allIdx = torch.cat(vaCoeJet["idxList"], dim=0)
            assert torch.unique(allIdx).numel() == allIdx.numel(), \
                "Duplicate indices detected in coefficient-jet cache for validation dataset."

            vaCoeJet["idxList"]       = du.buildIdx(allIdx) # (maxID+1,)
            vaCoeJet["learnedCoeJet"] = torch.cat(vaCoeJet["learnedCoeJet"], dim=1) # (G-1, S, BSD*P)
        else:
            vaCoeJet = None

        return [trCoeJet, vaCoeJet]

    def _getLearnedCoeJet(self, coeJetData: Dict[str, torch.Tensor], activeIdxList: torch.Tensor):
        idxList       = coeJetData["idxList"]
        learnedCoeJet = coeJetData["learnedCoeJet"]

        activeIdxList = activeIdxList.to(device=idxList.device, dtype=torch.long)
        cacheIdx      = idxList[activeIdxList]

        assert (cacheIdx >= 0).all(), \
            "Some active indices are missing from the coefficient-jet cache."

        return learnedCoeJet[:, cacheIdx, :]

    def _generateAnchorData(self, trainDL: DataLoader, infNumSmpl: int=2000, liNumSmpl: int=65536):
        """
        Called in the beginning of every training session to store:
            1-) 'M_{anch}' of shape (G-1, A, BSD) used to calculate the Gram-matrix 
            for 'global' projection of the current generator under training.
            2-) Anchor samples 'S_{anch}' of shape (A, BSD) to evaluate the current 
            generator for its 'global' projection.
        """
        # TODO: Remove anchor dataset for '_infSymCost'
        totalNumSmpls = len(trainDL.dataset)
        assert totalNumSmpls >= infNumSmpl, \
        (
            f"total # of samples < # of inf anchor samples: {totalNumSmpls} < {infNumSmpl}"
        )

        infAnchorData = {
            "M_anch" : None, # Anchor M matrix
            "S_anch" : None  # Anchor samples
        }
        numAnchSmpls  = 0
        infLearnedRes = []
        infAnchSmpls  = []

        for batch in trainDL: # Will start a new pass from the beginning
            # Extract on-shell samples
            (activeIdxList, points) = self._extractIdxAndPnts(batch, True)
            if self._G > 1:
                cacheArg   = self._prepCacheArg(OptimMode.TRAINING, True, activeIdxList=activeIdxList)
                learnedRes = self.module(
                    points, 
                    cacheArg=cacheArg, 
                    genSubset=list(range(self._G-1))
                ).detach()  # (G-1, B, D)
            # Increase counter
            numAnchSmpls += points.shape[0]
            resid         = numAnchSmpls - infNumSmpl
            # Remove overflow samples
            if resid > 0:
                points = points[0:-resid, :]
                if self._G > 1:
                    learnedRes = learnedRes[:, 0:-resid, :]
            # Add anchor samples
            infAnchSmpls.append(points)
            if self._G > 1:
                infLearnedRes.append(learnedRes)
            # Are we done?
            if numAnchSmpls >= infNumSmpl:
                break

        # M_{anch} and S_{anch}
        infAnchorData['S_anch'] = torch.cat(infAnchSmpls, dim=0) # (A, D)
        if self._G > 1:
            infAnchorData['M_anch'] = torch.cat(infLearnedRes, dim=1) # (G-1, A, D)

        # A final sanity check
        assert infNumSmpl == infAnchorData['S_anch'].shape[0], \
        (
            f'# of requested anchor samples != # of generated inf anchor samples: '
            f'{infNumSmpl} != {infAnchorData['S_anch'].shape[0]}'
        )

        if self._G < 2:
            return (infAnchorData, None)

        assert totalNumSmpls >= liNumSmpl, \
        (
            f"total # of samples < # of li anchor samples: {totalNumSmpls} < {liNumSmpl}"
        )

        BSD = self._eqn.jetSpace.BSD
        print(
            f"  +Generating anchor dataset for _linIndCost:\n"
            f"\t-numSamples: {liNumSmpl}", 
            flush=True
        )

        liAnchorData = {
            "M_anch" : None, # Anchor M matrix
            "S_anch" : None  # Anchor samples
        }
        numAnchSmpls = 0
        liLearnedRes = []
        liAnchSmpls  = []

        for batch in trainDL: # Will start a new pass from the beginning
            # Extract off-shell samples and their indices
            (activeIdxList, pointsBar) = self._extractIdxAndPnts(batch, False)
            # Evaluate samples on already discovered generators
            cacheArg   = self._prepCacheArg(OptimMode.TRAINING, False, activeIdxList=activeIdxList)
            learnedRes = self.module(
                pointsBar, 
                evalOrder=0, 
                cacheArg=cacheArg, 
                genSubset=list(range(self._G-1))
            ).detach()  # (G-1, B, BSD)
            pointsBar  = pointsBar[:, 0:BSD] # (B, BSD)
            coeffJet   = self._getLearnedCoeJet(self._learnedCoeJet[0], activeIdxList) # (G-1, B, BSD*P)
            learnedRes = torch.cat([learnedRes, coeffJet], dim=-1) # (G-1, B, BSD+BSD*P)
            # Increase counter
            numAnchSmpls += pointsBar.shape[0]
            resid         = numAnchSmpls - liNumSmpl
            # Remove overflow samples
            if resid > 0:
                learnedRes = learnedRes[:, 0:-resid, :]
                pointsBar  = pointsBar[0:-resid, :]
            # Add anchor samples
            liLearnedRes.append(learnedRes)
            liAnchSmpls.append(pointsBar)
            # Are we done?
            if numAnchSmpls >= liNumSmpl:
                break
        # End of for-loop

        # M_{anch} and S_{anch}
        liAnchorData["M_anch"] = torch.cat(liLearnedRes, dim=1) # (G-1, A, BSD + BSD*P)
        liAnchorData["S_anch"] = torch.cat(liAnchSmpls, dim=0)  # (A, BSD)

        # A final sanity check
        assert liNumSmpl == liAnchorData["S_anch"].shape[0], \
        (
            f'# of requested anchor samples != # of generated li anchor samples: '
            f'{liNumSmpl} != {liAnchorData["S_anch"].shape[0]}'
        )

        return (infAnchorData, liAnchorData)

    # ######################################################################
    # Methods called by the constructor of the super-class 'Optimizer'
    # ######################################################################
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
        scheduler = AdaptiveOneCycleScheduler(
            optimizer, 
            self._G, 
            learningRate, 
            numSteps, 
            pctStart, 
            divFactor, 
            finalDivFactor
        )
        print("-"*50) # TODO: Add a global formatting function to be consistent
        print(f"\t-Scheduler for {optimName}:")
        print(str(scheduler))
        print("-"*50)
        return scheduler

    def _prepareOptimGroups(self, optimGroups: OrderedDict):
        optimGroups[SYM_OPTIM_GRP_COST] = [
            # Listed in the call order for convenience
            # Costs
            J_LIN_IND, 
            J_INF_SYM, 
            # Constraints
            C_NON_TRIV, 
            # Step diagnostics
            C_NON_CNST, 
            C_ANTI_SLTN
        ]

    def _generateCostFuncs(self, costFuncs: OrderedDict):
        # Called in the following order
        costFuncs[J_LIN_IND] = self._linIndCost
        costFuncs[J_INF_SYM] = self._infSymCost

    def _generateConstraints(self, constraints: OrderedDict):
        # Called in the following order 'after' all costs are called
        constraints[C_NON_TRIV]  = self._nonTrivCnstr

    def _generateStepDiagnostics(self, stepDiags: OrderedDict):
        # Called in the following order 'after' all costs and constraints are called
        stepDiags[C_NON_CNST]  = self._nonCnstCnstr
        stepDiags[C_ANTI_SLTN] = self._antiSltnStatsTracker

    # ######################################################################
    # Initialization and Finalization of a Training/Valid/Testing Step
    # ######################################################################
    def _prepareInputBatch(self, samples):
        splitSamples = du.splitIntoOrig_Pert(
            samples, 
            self._eqn.jetSpace.D, 
            hasIdxDim=False
        )
        return splitSamples

    def _jacHelper(self, bndPoints: torch.Tensor):
        # Top-parent class 'VectorField' handles input of both shapes:
        # (B, D) and (B, BSD < D); so long as the requested 'evalOrder' is 
        # compatible with that shape.
        curSymRes = self.module(
            bndPoints, 
            isEnforceGen=True, 
            evalOrder=0, 
            genSubset=[self._G-1]
        ).squeeze(0)  # (B, BSD)
        result = curSymRes.sum(dim=0) # (BSD)

        return result  # (BSD)

    def _evalBothAtOnce(self, points: torch.Tensor, pointsBar: torch.Tensor):
        self._regGenRes = self.module(points, genSubset=[self._G-1]) # (1, B, D)
        self._barGenRes = self.module(pointsBar, evalOrder=0, genSubset=[self._G-1]) # (1, B, BSD)

        if self._G < 2:
            return

        # Evaluate the old generators on both separately
        cacheArg      = self._prepCacheArg(self.optimMode, True)
        learnedRegRes = self.module(
            points, 
            cacheArg=cacheArg, 
            genSubset=list(range(self._G-1))
        ).detach() # (G-1, B, D)
        cacheArg      = self._prepCacheArg(self.optimMode, False)
        learnedBarRes = self.module(
            pointsBar, 
            evalOrder=0, 
            cacheArg=cacheArg, 
            genSubset=list(range(self._G-1))
        ).detach() # (G-1, B, BSD)

        # Prepare the final concatenated results
        self._regGenRes = torch.cat([learnedRegRes, self._regGenRes], dim=0) # (G, B, D)
        self._barGenRes = torch.cat([learnedBarRes, self._barGenRes], dim=0) # (G, B, BSD)

    def _prepareFitRawData(self):
        """
            Raw current anchor output
        """
        BSD = self._eqn.jetSpace.BSD
        P   = self._eqn.jetSpace.numInd

        S_anch = self._liAnchorData["S_anch"]  # (A, BSD)
        M_anch = self._liAnchorData["M_anch"]  # (G-1, A, BSD + BSD*P)

        curFitRaw = self.module(
            S_anch, 
            evalOrder=0, 
            genSubset=[self._G-1]
        ).squeeze(0)  # (A, BSD)
        # Note: 'jacobianFit' is disconnected from the computational graph, b/c 
        # 'relOrtF' is only for logging purposes.
        jacobianFit  = self._jacobianFit(S_anch) # (BSD, A, BSD)
        coeffsFitJet = jacobianFit[..., 0:P].permute(1, 0, 2) # (A, BSD, P)
        coeffsFitJet = coeffsFitJet.contiguous().view(-1, BSD*P) # (A, BSD*P)
        curFitRaw    = torch.cat([curFitRaw, coeffsFitJet], dim=-1) # (A, BSD + BSD*P)

        learnedFitRaw = M_anch  # (G-1, A, BSD + BSD*P), already raw/frozen/detached

        return (curFitRaw, learnedFitRaw)

    def _updateBaseBlkNrmScales(self, curFitRaw: torch.Tensor=None, learnedFitRaw: torch.Tensor=None):
        """
            Update LI scales from RAW current + frozen previous features evaluated on 
            anchor samples.
        """
        if self._G < 2:
            return

        if curFitRaw is None or learnedFitRaw is None:
            (curFitRaw, learnedFitRaw) = self._prepareFitRawData()

        F = curFitRaw.shape[-1]

        allFitRaw = torch.cat(
            [
                curFitRaw,                         # (A, F)
                learnedFitRaw.reshape(-1, F),      # ((G-1)*A, F)
            ],
            dim=0
        )
        self._baseBlkNrmEMA.update(allFitRaw, stream="off")
        self._liScales = self._baseBlkNrmEMA.scales(mode="off")

    def _updateBlkNrmScales(self):
        vPerp = self._vPerp(self._regGenRes[self._G-1, ...], self._regGenRes)  # (B, D)

        self._blkNrmEMA.update(vPerp, stream="on")
        self._infScales = self._blkNrmEMA.scales(mode="on")

    def _initStep(self, samples: torch.Tensor, *args, isOnlyExec=False, **kwargs):
        super()._initStep(samples, *args, isOnlyExec=isOnlyExec, **kwargs)

        BSD = self._eqn.jetSpace.BSD

        points       = self._activeSamples[0]
        pointsBar    = self._activeSamples[1]
        bndPoints    = points[:, :BSD]
        bndPointsBar = pointsBar[:, :BSD]

        # ----------------- Full Jacobian of all component functions -----------------
        if self._G > 1:
            B      = points.shape[0]
            jacGen = torch.autograd.functional.jacobian(
                self._jacHelper,
                torch.cat([bndPoints, bndPointsBar], dim=0), # (2*B, BSD)
                create_graph=True,
                vectorize=True
            )  # (BSD, 2*B, BSD)
            self._jacGen    = jacGen[:, 0:B, :] # (BSD, B, BSD)
            self._jacGenBar = jacGen[:, B:, :] # (BSD, B, BSD)
        else:
            self._jacGen = torch.autograd.functional.jacobian(
                self._jacHelper,
                bndPoints, # (B, BSD)
                create_graph=True,
                vectorize=True
            ) # (BSD, B, BSD)

        # ----------------- Evaluate both off and on-shell samples simultaneously -----------------
        self._evalBothAtOnce(self._activeSamples[0], self._activeSamples[1])

        # ----------------- Update block norm scales -----------------
        if (
            self.optimMode == OptimMode.TRAINING and 
            (self._scUpdCDCnt-1) % self._scUpdCDPrd == 0
        ):
            self._updateBaseBlkNrmScales()
            self._updateBlkNrmScales()
            self._scUpdCDCnt = 1

    def _endStep(self):
        # Grid-updates for KAN models during training phase
        # TODO: Fix all constant values and check for KAN usage
        if (
            self.optimMode == OptimMode.TRAINING and 
            self.module[-1].isKAN
        ):
            period    = 30
            shouldUpd = (
                self.epoch % period == 0 and 
                self.trainStep + 1 == self.numBatches and 
                self.epoch < 91
            )
            if shouldUpd:
                print(f"Updating KAN grid at Epoch#{self.epoch}+Step#{(self.trainStep + 1)}...")
                points            = self._activeSamples[0] # Regular input (B, D)
                kan               = self.module[-1].neuralNet
                # kan.update_grid(points[:, :self._eqn.jetSpace.BSD])
                kan.updateGrid(points[:, :self._eqn.jetSpace.BSD])

        # Update any CD counter in '_endStep'; so that subclasses, that override '_initStep', may 
        # take proper actions by being conditioned on 'cdCnt % cdPrd == 0'
        if self.optimMode == OptimMode.TRAINING:
            self._scUpdCDCnt += 1

        # ------------------------ Invalidate stale objects ------------------------
        # To avoid any further complications, invalidate the cache for the last evaluation
        self.module[self._G-1].invalidateLastEval()
        self._blkNrmEMA.decPauseCnt()
        super()._endStep()

    # ########################################################################## #
    # ####################### Wrappers for Costs/Cnstrs  ####################### #
    # ########################################################################## #
    @staticmethod
    def splitSamples(func):
        @wraps(func)
        def wrapper(self, samples, *args, **kwargs):
            (points, pointsBar) = samples
            return func(self, points, pointsBar, *args, **kwargs)
        return wrapper

    @staticmethod
    def requireDisabledRetrMap(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            assert not self._eqn.isRetrOn, \
            (
                f"During the training, retraction map cannot be active. Only eliminate the data points "
                f"from the dataset before initiating the training phase!"
            )
            return func(self, *args, **kwargs)
        return wrapper

    @staticmethod
    def requirePointsToReqGrad(func):
        @wraps(func)
        def wrapper(self, points, pointsBar, *args, **kwargs):
            gradStat    = points.requires_grad
            gradStatBar = pointsBar.requires_grad
            points.requires_grad_(True)
            pointsBar.requires_grad_(True)
            result = func(self, points, pointsBar, *args, **kwargs)
            points.requires_grad_(gradStat)
            pointsBar.requires_grad_(gradStatBar)
            return result
        return wrapper

    # ######################################################################### #
    # ############################ Cost Functions  ############################ #
    # ######################################################################### #
    @torch.no_grad()
    def _logInfSymDiagnostics(
        self, 
        actEqnRes: torch.Tensor, 
        actEqnResNrm: torch.Tensor, 
        vRaw: torch.Tensor, 
        vPerp: torch.Tensor, 
        eqnJac: torch.Tensor, 
        relCost: torch.Tensor, 
        denom: torch.Tensor
    ):
        rawTol = 1e-8
        relTol = 1e-8
        P      = self._eqn.jetSpace.numInd
        Q      = self._eqn.jetSpace.numDep

        notSatisfied = actEqnResNrm >= rawTol + relTol * denom

        # Contamination metric
        actEqnResRaw = torch.einsum("bd,bed->be", vRaw, eqnJac)     # (B, E)
        cntmMetric   = (actEqnResRaw - actEqnRes) # (B, E)
        cntmMetric   = cntmMetric.norm(p=2, dim=-1).mean()

        optimIdx = OptimModeDict[self.optimMode.name]
        self._numSatis[optimIdx] += int(
            actEqnResNrm.size(0) - torch.sum(notSatisfied).item()
        )
        self._infCost[optimIdx]    += actEqnResNrm.mean()
        self._infRelCost[optimIdx] += relCost.mean()
        self._infDenom[optimIdx]   += denom.pow(2.0).mean().sqrt() # rms(D_i)
        self._infPerpNrm[optimIdx] += torch.stack([
            vPerp[:, :P].detach().norm(p=2, dim=-1).mean(), 
            vPerp[:, P:P+Q].detach().norm(p=2, dim=-1).mean()
        ]) # Novelty seen by '_infSymCost'
        self._cntmMetric[optimIdx] += cntmMetric

    def _signedDetRes(self, points: torch.Tensor, v: torch.Tensor):
        eps = 1e-12

        # ------------------------------------------------------------
        # 1) Block-normalized magnitude of vPerp
        #    This replaces ||vPerp|| in the denominator.
        # ------------------------------------------------------------
        blkNrm = self._blkNrmEMA.blkNorm(
            v,
            mode="on",
            updateStream=None, 
            scaleOverrides=self._infScales
        )  # (B,)

        # Detach denominator scales so the optimizer cannot reduce the loss
        # merely by inflating the vector-field norm.
        vScale = blkNrm.clamp_min(eps)

        # ------------------------------------------------------------
        # 2) Evaluate pr^{(s)}(v)(Delta^{(s)})
        # ------------------------------------------------------------
        eqnJac    = self._eqn.jacobian(points, createGraph=False) # (B, E, D)
        actEqnRes = torch.einsum("bd,bed->be", v, eqnJac)      # (B, E)

        # ------------------------------------------------------------
        # 3) Relative/angle-like tangency failure
        # ------------------------------------------------------------
        eqnJacNrm = torch.linalg.matrix_norm(
            eqnJac,
            ord="fro",
            dim=(1, 2)
        ).clamp_min(eps)  # (B,)

        denom = (eqnJacNrm * vScale).clamp_min(eps)  # (B,)

        # ------------------------------------------------------------
        # 4) Signed normalized residual required by 
        #    least-squares/Gauss-Newton.
        # ------------------------------------------------------------
        batchSize = actEqnRes.shape[0]
        rho       = actEqnRes / (
            math.sqrt(batchSize) * denom.unsqueeze(-1)
        )  # (B, E)

        rhoFlat = rho.reshape(-1)  # (B*E,)

        return (
            actEqnRes, # (B, E)
            eqnJac, # (B, E, D)
            denom, # (B,)
            rhoFlat # (B*E,)
        )

    @requireDisabledRetrMap
    @splitSamples
    def _infSymCost(self, points: torch.Tensor, *_):

        # --------------------------------------------------------------------
        # 1) Use the raw field to avoid contamination from earlier generators
        # --------------------------------------------------------------------
        vPerp = self._vPerp(self._regGenRes[self._G - 1, ...], self._regGenRes) # (B, D)

        # ------------------------------------------------------------
        # 2) Calculate the signed determining residual
        # ------------------------------------------------------------
        (
            actEqnRes, 
            eqnJac, 
            denom, 
            rhoFlat
        ) = self._signedDetRes(points, vPerp)

        # Diagnostic relative residual norm per sample.
        actEqnResNrm = actEqnRes.norm(p=2, dim=-1) # (B,)
        relCost      = actEqnResNrm / denom  # (B,)

        # Canonical least-squares symmetry objective.
        infSymLSCost = 0.5 * rhoFlat.pow(2.0).sum()

        # ------------------------------------------------------------
        # 3) Log
        # ------------------------------------------------------------
        self._logInfSymDiagnostics(
            actEqnRes.detach(), 
            actEqnResNrm.detach(), 
            self._regGenRes[self._G - 1, ...].detach(), 
            vPerp.detach(), 
            eqnJac.detach(), 
            relCost.detach(), 
            denom.detach()
        )

        return infSymLSCost

    @torch.no_grad()
    def _logLIDiagnostics(
        self, 
        vPar: torch.Tensor, 
        vPerp: torch.Tensor, 
        vParE: torch.Tensor, 
        vPerpE: torch.Tensor, 
        relParF: torch.Tensor, 
        relOrtF: torch.Tensor, 
        relParE: torch.Tensor, 
        relOrtE: torch.Tensor, 
        globalCosF: torch.Tensor, 
        globalCosE: torch.Tensor, 
        eps: float=1e-12
    ):
        optimIdx = OptimModeDict[self.optimMode.name]
        BSD      = self._eqn.jetSpace.BSD
        P        = self._eqn.jetSpace.numInd
        Q        = self._eqn.jetSpace.numDep

        self._cosSimCost[optimIdx] += torch.stack([globalCosE, globalCosF])
        self._vDecNrm[optimIdx]    += torch.stack([
            # TE
            vParE.norm(p=2, dim=-1).mean(), # parallel base cmp
            vPerpE.norm(p=2, dim=-1).mean(), # perpendicular base cmp
            vPerpE[:, 0:P].norm(p=2, dim=-1).mean(), # perp horizontal cmp norm
            vPerpE[:, P:].norm(p=2, dim=-1).mean(), # perp vertical cmp norm
            # F_1
            vPar[:, :BSD].norm(p=2, dim=-1).mean(), # parallel base cmp
            vPerp[:, :BSD].norm(p=2, dim=-1).mean(), # perpendicular base cmp
            vPerp[:, 0:P].norm(p=2, dim=-1).mean(), # perp horizontal cmp norm
            vPerp[:, P:P+Q].norm(p=2, dim=-1).mean(), # perp vertical cmp norm
            vPerp[:, BSD:].norm(p=2, dim=-1).mean() # perp coefficient jet norm
        ])
        self._relDec[optimIdx] += torch.stack([
            relParE, relOrtE, 
            relParF, relOrtF
        ])
        self._liExecCnt[optimIdx] += 1

    def _vPerp(self, vRaw: torch.Tensor, genRes: torch.Tensor):

        if self._G < 2 or self._liCoeffs is None:
            return vRaw

        # Detach them for proper usability of '_vPerp' after the current computational 
        # graph is freed.
        prevGenRes = genRes[0:self._G-1, ...].detach()
        coeffs     = self._liCoeffs

        vPar = torch.einsum(
            "g,gbd->bd",
            coeffs,
            prevGenRes,
        )

        return vRaw - vPar

    def _liSolveForC(self):
        BSD = self._eqn.jetSpace.BSD
        P   = self._eqn.jetSpace.numInd
        F   = BSD + BSD*P

        # ------------------------------------------------------------
        # 1) Raw current anchor output
        # ------------------------------------------------------------
        (curFitRaw, learnedFitRaw) = self._prepareFitRawData()

        # ------------------------------------------------------------
        # 2) Whiten using frozen epoch scales
        # ------------------------------------------------------------
        curFit = self._baseBlkNrmEMA.whitenVec(
            curFitRaw,
            mode="off",
            updateStream=None,
            scaleOverrides=self._liScales,
        ) # (A, BSD + BSD*P)

        learnedFit = self._baseBlkNrmEMA.whitenVec(
            learnedFitRaw.reshape(-1, F),
            mode="off",
            updateStream=None,
            scaleOverrides=self._liScales,
        ).view(self._G-1, -1, F) # (G-1, A, BSD + BSD*P)

        # ----------------------------------------------
        # 3) Solve one global anchor coefficient vector 
        # ----------------------------------------------
        def _doSolveForC(yFit, MFit):
            gram = MFit.T @ MFit
            rhs  = MFit.T @ yFit

            gramDiagMean = gram.diagonal().mean().clamp_min(1.0)
            ridge        = self._liRidgeRel * gramDiagMean
            A            = gram + ridge * self._liEye

            return torch.linalg.solve(A, rhs)

        # Including jet coefficients / Only for diagnostic purposes
        with torch.no_grad():
            yFit              = curFit.reshape(-1)
            MFit              = learnedFit.reshape(self._G-1, -1).T
            self._liCoeffsJet = _doSolveForC(yFit, MFit)

        # Note: '_liCoeffs' is still connected to the computational graph
        yFit           = curFit[:, :BSD].reshape(-1)
        MFit           = learnedFit[..., :BSD].reshape(self._G-1, -1).T
        self._liCoeffs = _doSolveForC(yFit, MFit)

    @splitSamples
    def _linIndCost(self, points: torch.Tensor, pointsBar: torch.Tensor):

        if self._G < 2:
            return du.UNPROC_ITEM_PH

        eps    = 1e-12
        k      = 50.0

        BSD = self._eqn.jetSpace.BSD
        P   = self._eqn.jetSpace.numInd
        F   = BSD + BSD*P

        # -------------------------------------------------------------------
        # Validation / Test: only MEASURE using the last stored coefficients
        # -------------------------------------------------------------------
        if self.optimMode == OptimMode.TRAINING:
            self._liSolveForC()

        # ------------------------------------------------------------
        # 1) Score dataset
        # ------------------------------------------------------------
        genRes = self._barGenRes

        curScore     = genRes[-1, ...] # (B, BSD)
        coeffsScoJet = self._jacGenBar[..., 0:P].permute(1, 0, 2) # (B, BSD, P)
        coeffsScoJet = coeffsScoJet.contiguous().view(-1, BSD*P) # (B, BSD*P)
        curScore     = torch.cat([curScore, coeffsScoJet], dim=-1) # (B, BSD + BSD*P)
        curScore     = self._baseBlkNrmEMA.whitenVec(
            curScore, # (B, D)
            mode="off",
            updateStream=None, 
            scaleOverrides=self._liScales
        ) # (B, BSD + BSD*P)

        learnedScore = genRes[0:-1, ...] # (G-1, B, BSD)
        coeffsScoJet = self._getLearnedCoeJet(
            self._learnedCoeJet[0] if self.optimMode == OptimMode.TRAINING else self._learnedCoeJet[1], 
            self._activeIdxList
        ) # (G-1, B, BSD*P)
        learnedScore = torch.cat([learnedScore, coeffsScoJet], dim=-1) # (G-1, B, BSD + BSD*P)
        learnedScore = self._baseBlkNrmEMA.whitenVec(
            learnedScore.view(-1, F), # (G-1*B, BSD + BSD*P)
            mode="off",
            updateStream=None, 
            scaleOverrides=self._liScales
        ).view(self._G-1, -1, F).detach() # (G-1, B, BSD + BSD*P)

        # ------------------------------------------------------------
        # 2a) F1 loss: value + coefficient-jet feature space
        # ------------------------------------------------------------
        yF = curScore.reshape(-1)
        MF = learnedScore.reshape(self._G - 1, -1).T

        yParF  = MF @ self._liCoeffsJet.detach()
        yPerpF = yF - yParF


        yParF2  = yParF.pow(2).sum()
        yPerpF2 = yPerpF.pow(2).sum()
        yF2     = yF.pow(2).sum().clamp_min(eps)

        relParF = yParF2 / yF2
        relOrtF = yPerpF2 / yF2

        # ------------------------------------------------------------
        # 2b) E loss: value-space global LI, differentiable in current y
        #     This is the quantity used for the final discovery decision.
        # ------------------------------------------------------------
        yE = curScore[:, :BSD].reshape(-1)
        ME = learnedScore[..., :BSD].reshape(self._G - 1, -1).T

        # Keeps coeffs detached, as our cost is based on 'relOrt' ratio and 
        # the backpropagation is not adversely affected by it.
        yParE  = ME @ self._liCoeffs.detach()
        yPerpE = yE - yParE

        yParE2  = yParE.pow(2).sum()
        yPerpE2 = yPerpE.pow(2).sum()
        yE2     = yE.pow(2).sum().clamp_min(eps)

        relParE = yParE2 / yE2
        relOrtE = yPerpE2 / yE2

        liCost = eu.softConstraint(
            -relOrtE,
            margin=-self._liRelTol,
            sharpness=k
        )

        # ------------------------------------------------------------
        # 3) Logging
        # ------------------------------------------------------------        
        globalCosF = (yPerpF * yParF).sum().abs() / (yPerpF2.sqrt() * yParF2.sqrt() + eps)
        globalCosE = (yPerpE * yParE).sum().abs() / (yPerpE2.sqrt() * yParE2.sqrt() + eps)

        vPar   = yParF.view(-1, F)
        vPerp  = yPerpF.view(-1, F)
        vParE  = yParE.view(-1, BSD)
        vPerpE = yPerpE.view(-1, BSD)

        self._logLIDiagnostics(
            vPar.detach(), 
            vPerp.detach(), 
            vParE.detach(), 
            vPerpE.detach(), 
            relParF.detach(), 
            relOrtF.detach(), 
            relParE.detach(), 
            relOrtE.detach(), 
            globalCosF.detach(), 
            globalCosE.detach(), 
            eps=eps
        )

        return liCost

    # ######################################################################### #
    # ######################### Constraint Functions  ######################### #
    # ######################################################################### #
    @staticmethod
    def _rationalRepulsion(ratio, tau=2e-3, p=4, eps=1e-12):
        z = ratio / (tau + eps)
        return 1.0 / (1.0 + z.pow(p))

    @torch.no_grad()
    def _logNTRDiagnostics(
        self, 
        qNorm: torch.Tensor, 
        vNorm: torch.Tensor, 
        ntrGate: torch.Tensor, 
        ntrRatio: torch.Tensor, 
        c_min: torch.Tensor, 
        c_max: torch.Tensor, 
        c_ntr: torch.Tensor
    ):
        # Additional decision-on-discovery criteria
        optimIdx = OptimModeDict[self.optimMode.name]
        self._qNorm[optimIdx] += torch.stack([
            qNorm.mean(), 
            qNorm.min(), 
            qNorm.quantile(0.01), 
            qNorm.quantile(0.05)
        ])
        self._ntrRatio[optimIdx] += torch.stack([
            ntrRatio.mean(), 
            ntrRatio.min(), 
            ntrRatio.quantile(0.01), 
            ntrRatio.quantile(0.05)
        ])
        self._ntrC[optimIdx] += torch.stack([
            c_min.mean(), 
            c_max.mean(), 
            c_ntr.mean(), 
            c_ntr.max()
        ])
        self._ntrGate[optimIdx] += ntrGate
        self._vNorm[optimIdx]   += vNorm.mean() # Raw norm

    def _Qv(self, vPerp: torch.Tensor, points: torch.Tensor):
        P     = self._eqn.jetSpace.numInd
        Q     = self._eqn.jetSpace.numDep
        stIdx = P + Q
        enIdx = stIdx + Q * P

        # Calculate the 'characteristics'
        xi    = vPerp[:, 0:P] # (B, P)
        phi   = vPerp[:, P:P+Q] # (B, Q)
        du_dx = points[:, stIdx:enIdx] # (B, Q*P)
        du_dx = du_dx.view(-1, Q, P) # (B, Q, P)
        Q_v   = (
            phi - # (B, Q)
            torch.bmm(
                du_dx,           # (B, Q, P)
                xi.unsqueeze(-1) # (B, P, 1)
            ).squeeze(-1) # (B, Q)
        ) # (B, Q)
        return Q_v

    @splitSamples
    def _nonTrivCnstr(self, points: torch.Tensor, pointsBar: torch.Tensor):
        """
        Avoid learning trivial vector fields in the Cartan distribution.
        Uses a delayed smooth ramp so that the optimizer is not suddenly forced
        out of the near-trivial region while J_ind is also becoming active.
        """
        # '_linIndCost' is called before '_nonTrivCnstr'
        BSD       = self._eqn.jetSpace.BSD
        vRawOn    = self._regGenRes[self._G - 1, :, :BSD]
        vPerp     = self._vPerp(vRawOn, self._regGenRes[..., :BSD])  # (B, BSD)
        vPerpNorm = vPerp.norm(p=2, dim=-1)

        Q_v   = self._Qv(vPerp, points)
        qNorm = Q_v.norm(p=2, dim=-1) # (B)
        vNorm = vRawOn.norm(p=2, dim=-1) # (B) Use off-shell samples for c_max

        # Membership of Cartan distribution is 'relative' to the norm of 'v'
        ratio  = qNorm / vPerpNorm.detach().clamp_min(1e-3) # (B)
        tauNTR = self._tauNTR # if self._warmup < self.epoch else 5e-3
        tauMin = self._tauMin # if self._warmup < self.epoch else 1e-3
        tauMax = self._tauMax
        k      = 50.0

        c_min = eu.softConstraint(-vPerpNorm.mean(), margin=-tauMin, sharpness=k)
        c_max = eu.softConstraint(vNorm.mean(), margin=tauMax, sharpness=k)
        # Turn off 'c_ntr' to prevent it from dragging the optimizer farther unnecessarily
        with torch.no_grad():
            ratio_q05 = ratio.detach().quantile(0.05)
            ntrGate   = torch.sigmoid(
                50.0 * (5.0 * tauNTR - ratio_q05)
            )

        c_ntr = ntrGate * SymmetryOptimizer._rationalRepulsion(
            ratio,
            tau=tauNTR,
            eps=1e-12
        )

        # Logging
        self._logNTRDiagnostics(
            qNorm.detach(), 
            vNorm.detach(), 
            ntrGate.detach(), 
            ratio.detach(), 
            c_min.detach(), 
            c_max.detach(), 
            c_ntr.detach()
        )
        # return c_ntr
        # Apply quadExtPenalty separately to avoid cross terms and 
        # keep their influence equal under reduce= 'mean'.
        return torch.cat([
            c_ntr,
            c_min.expand_as(c_ntr).reshape(-1), 
            c_max.expand_as(c_ntr).reshape(-1)
        ])

    # ######################################################################## #
    # ########################### Step Diagnostics  ########################## #
    # ######################################################################## #
    @torch.no_grad()
    def _nonCnstCnstr(self, *_):
        eps = 1e-12
        k   = 50.0

        BSD = self._eqn.jetSpace.BSD

        # ------------------------------------------------------------
        # 1) Generator Jacobian restricted to base-bundle coordinates
        #    Original shape: (BSD_out, B, BSD_in)
        # ------------------------------------------------------------
        J = self._jacGen[..., 0:BSD] # (BSD, B, BSD)

        # For logging, same convention as before
        gradsNrm = J.norm(p=2, dim=-1)  # (BSD, B)

        optimIdx = OptimModeDict[self.optimMode.name]
        self._gFloor[optimIdx, :] += gradsNrm.detach().mean(dim=1)

        # Batch-first form: (B, BSD_out, BSD_in)
        Jb = J.permute(1, 0, 2)

        # ------------------------------------------------------------
        # 2) Per-sample Frobenius norm floor
        # ------------------------------------------------------------
        gPool = torch.linalg.matrix_norm(
            Jb,
            ord="fro",
            dim=(1, 2)
        )  # (B,)

        e = self.epoch - self._warmup
        if e <= 0:
            w = 1.0
            f = 1e-3
        else:
            tau  = 50
            wMin = 0.05
            w    = wMin + (1.0 - wMin) * math.exp(-e / tau)
            f    = 1e-3 * math.exp(-e / self._tauF)

        cFloor = eu.softConstraint(-gPool, margin=-f, sharpness=k)

        # ---------------------------------------------------------------
        # 3) Row concentration: output-component concentration (Logging)
        # ---------------------------------------------------------------
        rowEnergy = Jb.pow(2.0).sum(dim=(0, 2))  # (BSD_out,)
        rowProb   = (rowEnergy + eps) / (rowEnergy.sum() + eps * BSD)
        rowConc   = rowProb.pow(2.0).sum()
        self._rowConc[optimIdx] += rowConc.detach()

        # ------------------------------------------------------------------
        # 4) Column concentration: input-coordinate concentration (Logging)
        # ------------------------------------------------------------------
        colEnergy = Jb.pow(2.0).sum(dim=(0, 1))  # (BSD_in,)
        colProb   = (colEnergy + eps) / (colEnergy.sum() + eps * BSD)
        colConc   = colProb.pow(2.0).sum()
        self._colConc[optimIdx] += colConc.detach()

        return cFloor.mean()

    @torch.no_grad()
    def _doAntiSltnStats(
        self, 
        points: torch.Tensor, 
        genRes: torch.Tensor, 
        jacGen: torch.Tensor, 
        P: int
    ):
        # gateVert ~ 1 when ||xi|| ~ 0
        xi       = genRes[:, :P]                       # (B, P)
        xiNrm    = xi.norm(p=2, dim=-1)                # (B,)
        tauXi    = self._stepSize if self._warmup < self.epoch else 5 * self._stepSize
        alpha    = 50.0
        gateVert = torch.sigmoid(alpha * (tauXi - xiNrm)).detach()  # (B,)

        dphi_du = jacGen[P:, :, P:] # (Q, B, Q)
        phiUNrm = dphi_du.norm(p=2, dim=-1) # (Q, B)

        # gateUIndep ~ 1 when mean ||∂φ/∂u|| is small (close to u-independent)
        phiUNrmMean = phiUNrm.mean(dim=0)               # (B,)
        tauU        = self._stepSize if self._warmup < self.epoch else 5 * self._stepSize
        beta        = 50.0
        gateUIndep  = torch.sigmoid(beta * (tauU - phiUNrmMean)).detach() # (B,)
        gateDanger  = gateVert * gateUIndep # (B,)

        # Always compute (no hard if); quadratic exterior penalty will ignore negative values.
        # +++ Changes only the PDE-kernel behavior of varphi ~ a solution phi
        y        = points[:, :P]                         # (B, P)
        prVarphi = genRes[:, P:]                         # (B, D-P)
        prSect   = torch.cat([y, prVarphi], dim=-1)      # (B, D)

        (_, resid) = self._eqn(prSect)                   # resid: (B, E)
        eqnSatis   = resid.norm(p=2, dim=-1)             # (B,)

        prVPNorm = prVarphi.norm(p=2, dim=-1)                                 # (B,)
        kerRatio = eqnSatis / (prVPNorm + 1e-12)                              # (B,)
        horRatio = xiNrm / (prVPNorm + 1e-12)

        # ------------------- Logging purposes -------------------
        optimIdx = OptimModeDict[self.optimMode.name]
        # Log all gates
        antiSltGates                  = torch.stack([gateVert, gateUIndep, gateDanger]) # (3, B)
        self._antiSltGates[optimIdx] += antiSltGates.detach().mean(dim=-1)
        # Other critical \& decisive diagnostic metrics
        self._kerRatio[optimIdx]   += kerRatio.detach().mean()
        self._phiUNrm[optimIdx]    += phiUNrm.detach().mean()
        self._horRatio[optimIdx]   += horRatio.detach().mean()
        self._prVPNorm[optimIdx]   += prVPNorm.detach().mean()
        self._depExecCnt[optimIdx] += 1


    @splitSamples
    def _antiSltnStatsTracker(self, points: torch.Tensor, *_):
        self._doAntiSltnStats(
            points, 
            self._regGenRes[-1, ...], 
            self._jacGen, 
            self._eqn.jetSpace.numInd
        ) # (Q+2*B,)

    # ################################################################
    # ####################### End of Epoch Ops #######################
    # ################################################################
    def _addCriteria(
        self, 
        optimMode: OptimMode, 
        infCost: torch.Tensor, 
        infRelCost: torch.Tensor, 
        numSatis: torch.Tensor, 
        vNorm: torch.Tensor, 
        vNumSteps: int, 
        qNorm: torch.Tensor, 
        cosSimCost: torch.Tensor, 
        liRelOrt: torch.Tensor, 
        liRelSum: torch.Tensor, 
        gFloor: torch.Tensor
    ):
        # Decide on the number of steps executed thusfar
        numSteps = self.getModeNumSteps(optimMode=optimMode)
        if numSteps < 1:
            return

        if vNumSteps < 0:
            vNumSteps = numSteps
        # Construct names for book keeping
        infCostName    = Optimizer.getObjBKName(optimMode, BK_CR_INF_COST)
        infRelCostName = Optimizer.getObjBKName(optimMode, BK_CR_REL_INF_COST)
        numSatisName   = Optimizer.getObjBKName(optimMode, BK_CR_NUM_SATIS)
        vNormName      = Optimizer.getObjBKName(optimMode, BK_CR_V_NRM)
        qNormName      = Optimizer.getObjBKName(optimMode, BK_CR_Q_NRM)
        gFloorName     = Optimizer.getObjBKName(optimMode, BK_CR_G_FLOOR)
        # Store decision-on-discovery criteria
        self._bookKeeping.addRunningEntry(infCostName, infCost / numSteps)
        self._bookKeeping.addRunningEntry(infRelCostName, infRelCost / numSteps)
        self._bookKeeping.addRunningEntry(numSatisName, numSatis)
        self._bookKeeping.addRunningEntry(vNormName, vNorm / vNumSteps)
        self._bookKeeping.addRunningEntry(qNormName, qNorm / numSteps)
        self._bookKeeping.addRunningEntry(gFloorName, gFloor / numSteps)
        # Linear independence decision-on-discovery criteria
        optimIdx   = OptimModeDict[optimMode.name]
        numLISteps = self._liExecCnt[optimIdx].item()
        if numLISteps > 0:
            cosSimCostName = Optimizer.getObjBKName(optimMode, BK_CR_COS_SIM_COST)
            liRelOrtName   = Optimizer.getObjBKName(optimMode, BK_CR_LI_REL_ORT)
            liRelSumName   = Optimizer.getObjBKName(optimMode, BK_CR_LI_REL_SUM)
            self._bookKeeping.addRunningEntry(cosSimCostName, cosSimCost / numLISteps)
            self._bookKeeping.addRunningEntry(liRelOrtName, liRelOrt / numLISteps)
            self._bookKeeping.addRunningEntry(liRelSumName, liRelSum / numLISteps)

    def bookKeepDecisionCriteria(self):
        """
        Save all decision-criteria variables into book keeping object and reset them.

        @notes In the case of 'initialOptimMode == TESTING', it should be called manually!
        """    
        if self.initialOptimMode == OptimMode.TESTING:
            self._addCriteria(
                OptimMode.TESTING, 
                self._infCost[-1], 
                self._infRelCost[-1], 
                self._numSatis[-1], 
                self._vDecNrm[-1, 1] if self._G > 1 else self._vNorm[-1], # vPerpNrm only
                self._liExecCnt[-1].item() if self._G > 1 else -1, 
                self._qNorm[-1, 0], # mean(q_perp)
                self._cosSimCost[-1], 
                self._relDec[-1, 1], # relOrtE
                self._relDec[-1, 0] + self._relDec[-1, 1], # relSumE
                self._gFloor[-1]
            )
        else:
            for i, optimMode in enumerate(OptimMode):
                self._addCriteria(
                    optimMode, 
                    self._infCost[i], 
                    self._infRelCost[i], 
                    self._numSatis[i], 
                    self._vDecNrm[i, 1] if self._G > 1 else self._vNorm[i], # vPerpNrm only
                    self._liExecCnt[i].item() if self._G > 1 else -1, 
                    self._qNorm[i, 0], # mean(q_perp)
                    self._cosSimCost[i], 
                    self._relDec[i, 1], # relOrtE
                    self._relDec[i, 0] + self._relDec[i, 1], # relSumE
                    self._gFloor[i, :]
                )
        self._infCost.fill_(0.)
        self._infRelCost.fill_(0.)
        self._numSatis.fill_(0)
        self._vNorm.fill_(0.)
        self._qNorm.fill_(0.)
        self._gFloor.fill_(0.)
        # Linear-independence stats
        self._cosSimCost.fill_(0.)
        self._vDecNrm.fill_(0.)
        self._relDec.fill_(0.)
        self._liExecCnt.fill_(0)

    @Optimizer.assertTraining
    def endEpoch(self, logFile: TextIOBase=None):
        # ------------------------- Logging and book-keeping -------------------------
        optimIdx    = OptimModeDict[OptimMode.TRAINING.name]
        valOptimIdx = OptimModeDict[OptimMode.VALIDATION.name]
        # Pareto related logging
        if self.isParetoActive(SYM_OPTIM_GRP_COST):
            paretoTrack        = self.paretoTrack[SYM_OPTIM_GRP_COST]
            avgParProjIFRStats = paretoTrack.avgParProjIFRStats.cpu().numpy()
            print(f"ParetoTracker-Epoch#{self.epoch}:")
            with np.printoptions(formatter={'float': '{:.4e}'.format}):
                print(
                    f"  +avgAlpha: {paretoTrack.avgParAlpha.cpu().numpy()}\n"
                    f"  +avgAlphaCost: {paretoTrack.avgParAlphaCost.cpu().numpy()}\n"
                    f"  +avgAlphaCnst: {paretoTrack.avgParAlphaCnst.cpu().numpy()}\n"
                    f"  +avgParGradNorms: {paretoTrack.avgParGradNorms.cpu().numpy()}\n"
                    f"  +[avgBeforePos, avgAfterPos, avgCorrWhenNeed]: {avgParProjIFRStats[0:3]}\n"
                    f"  +[avgR, maxR, p90R]: {avgParProjIFRStats[3:6]}\n"
                    f"  +[needRate, failRateGivenNeed]: {avgParProjIFRStats[6:8]}\n"
                    f"  +avgParCosSim:"
                )
                print(paretoTrack.fmtParCosSim(prepend="\t-"))
        # All criteria to decide on the existence of a discovery
        msg  = f"{SYM_OPTIM_GRP_COST}-Epoch#{self.epoch}-Training:\n"
        msg += f"\t-infSymCost / numSatis / contamination / infPerpNrm: \n"
        msg += f"\t  *train: "
        msg += f"{(self._infCost[optimIdx] / self.trainStep):.4e} / "
        msg += f"{self._numSatis[optimIdx]} / {self._cntmMetric[optimIdx] / self.trainStep:.4e} / "
        msg += f"{self._infPerpNrm[optimIdx] / self.trainStep}"
        msg += f"\n"
        if self.validStep > 0:
            msg += f"\t  *valid: "
            msg += f"{(self._infCost[valOptimIdx] / self.validStep):.4e} / "
            msg += f"{self._numSatis[valOptimIdx]} / {self._cntmMetric[valOptimIdx] / self.validStep:.4e} / "
            msg += f"{self._infPerpNrm[valOptimIdx] / self.validStep}\n"
        msg += f"\t-gradientFloor / rowConc / colConc: "
        msg += f"{self._gFloor[optimIdx, :] / self.trainStep} / {self._rowConc[optimIdx] / self.trainStep:.4e} / "
        msg += f"{self._colConc[optimIdx] / self.trainStep:.4e}\n"
        # Non-triviality
        msg += f"\t-vNormRaw: {(self._vNorm[optimIdx] / self.trainStep):.4e}\n"
        msg += f"\t-qPerpNorm[mean, min, q_01, q_05]: {(self._qNorm[optimIdx] / self.trainStep)}\n"
        msg += f"\t-ntrRatio[mean, min, q_01, q_05]: {(self._ntrRatio[optimIdx] / self.trainStep)}\n"
        msg += f"\t-ntrGate: {self._ntrGate[optimIdx] / self.trainStep}\n"
        msg += f"\t-ntrC[c_min, c_max, c_ntr, max(c_ntr)]: {(self._ntrC[optimIdx] / self.trainStep)}\n"
        msg += f"\t-onShellSc: {self._blkNrmEMA.scales(mode='on')}\n"
        msg += f"\t-offShellSc: {self._baseBlkNrmEMA.scales(mode='off')}"
        # Anti-solution logging
        numDepSteps = self._depExecCnt[optimIdx].item()
        if numDepSteps > 0:
            msg += "\n"
            msg += f"\t-[gateVert, gateUIndep, gateDanger]: {(self._antiSltGates[optimIdx] / numDepSteps)}\n"
            msg += f"\t-kerRatio: {(self._kerRatio[optimIdx] / numDepSteps):.4e}\n"
            msg += f"\t-phiUNrm: {(self._phiUNrm[optimIdx] / numDepSteps):.4e}\n"
            msg += f"\t-horRatio: {(self._horRatio[optimIdx] / numDepSteps):.4e}\n"
            msg += f"\t-prVPNorm: {(self._prVPNorm[optimIdx] / numDepSteps):.4e}"
        # Linear independence logging
        numLISteps    = self._liExecCnt[optimIdx].item()
        numValLISteps = self._liExecCnt[valOptimIdx].item()
        if numLISteps > 0 and numValLISteps > 0:
            trainCost     = self._cosSimCost[optimIdx] / numLISteps # (2,)
            validCost     = self._cosSimCost[valOptimIdx] / numValLISteps # (2,)
            liCostRat     = validCost / (trainCost + 1e-12) # (2,)
            # Related ratio        
            trLIRelOrt    = self._relDec[optimIdx, 1] / numLISteps
            vdLIRelOrt    = self._relDec[valOptimIdx, 1] / numValLISteps
            stability     = min(trLIRelOrt, vdLIRelOrt) / (max(trLIRelOrt, vdLIRelOrt) + 1e-12)
            liRelSum      = (self._relDec[optimIdx, 0] + self._relDec[optimIdx, 1]) / numLISteps
            liRelSumVal   = (self._relDec[valOptimIdx, 0] + self._relDec[valOptimIdx, 1]) / numValLISteps
            # Prepare the message
            msg += "\n"
            msg += f"\t-cossim[glCosE, glCosF]:\n"
            msg += f"\t  *train: {trainCost}\n"
            msg += f"\t  *valid: {validCost}\n"
            msg += f"\t  *ratio: {liCostRat}\n"
            msg += f"\t-[parENrm, perpENrm, xiPerpENrm, phiPerpENrm, parNrm, perpNrm, xiPerpNrm, phiPerpNrm, coeJetPerpNrm]:\n"
            msg += f"\t  *train: {self._vDecNrm[optimIdx] / numLISteps}\n"
            msg += f"\t  *valid: {self._vDecNrm[valOptimIdx] / numValLISteps}\n"
            msg += f"\t-[relParE, relOrtE, relParF, relOrtF]:\n"
            msg += f"\t  *train: {self._relDec[optimIdx] / numLISteps}\n"
            msg += f"\t  *valid: {self._relDec[valOptimIdx] / numValLISteps}\n"
            msg += f"\t-stability: {stability:.4e}\n"
            msg += f"\t-relSum (train|valid): {liRelSum:.4e} | {liRelSumVal:.4e}"
        print(msg, flush=True)
        # Add decision-on-discovery criteria to the book keeper object
        self.bookKeepDecisionCriteria()
        # -------------------- Reset unsaved stats 'AFTER' book-keeping --------------------
        # Infinitesimal symmetry condition cost, that are not saved
        self._infDenom.fill_(0.)
        self._infPerpNrm.fill_(0.)
        self._cntmMetric.fill_(0.)
        # Anti-solution stats, that are not saved
        self._antiSltGates.fill_(0.)
        self._kerRatio.fill_(0.)
        self._phiUNrm.fill_(0.)
        self._horRatio.fill_(0.)
        self._prVPNorm.fill_(0.)
        self._depExecCnt.fill_(0)
        # Non-triviality constraint stats. that are not saved
        self._ntrRatio.fill_(0.)
        self._ntrC.fill_(0.)
        self._ntrGate.fill_(0.)
        # Non-constancy constraint stats, that are not saved
        self._rowConc.fill_(0.)
        self._colConc.fill_(0.)
        # Finalize the current epoch
        super().endEpoch(logFile=logFile)

    # ################################################################
    # ####################### Class properties #######################
    # ################################################################
    @property
    def warmup(self) -> int:
        return self._warmup

    @property
    def liRelTol(self) -> float:
        return self._liRelTol

    @property
    def eqn(self) -> Equation:
        return self._eqn

    @property
    def infAnchorData(self) -> Dict:
        return self._infAnchorData

    @property
    def liAnchorData(self) -> Dict:
        return self._liAnchorData

    @Optimizer.optimMode.setter
    def optimMode(self, optimMode: OptimMode):
        Optimizer.optimMode.fset(self, optimMode) # Call the super class
        if self._G > 1 and optimMode == OptimMode.TRAINING:
            # Enable gradient-flow only for the one under training
            self.module.setModelModes(mc.ModelMode.TESTING, genIdx=list(range(self._G-1)))

    # ################################################################# #
    # ######### torch-style state saving/restoring utilities ########## #
    # ################################################################# #
    def _checkForNewModule(self, module: nn.Module):
        newG = len(module)

        if newG != self._G:
            raise ValueError(
                "# of generators in new module is not equal to the # of generators in "
                "the existing module: "
                f"newG = {newG}, G = {self._G}"
            )

    def _extra_state_dict(self) -> dict:
        # Its super class has no overridden '_extra_state_dict'. No need to call and 
        # update that dictionary.
        return {
            "G": int(self._G),

            "blkNrmEMA": self._blkNrmEMA.state_dict(),
            "baseBlkNrmEMA": self._baseBlkNrmEMA.state_dict(),

            "liCoeffs": (
                None
                if self._liCoeffs is None
                else self._liCoeffs.detach().clone()
            ),
            "liCoeffsJet": (
                None
                if self._liCoeffsJet is None
                else self._liCoeffsJet.detach().clone()
            )
        }

    def _load_extra_state_dict(
        self,
        state: dict,
        strict: bool = True
    ) -> None:
        # Its super class has no overridden '_load_extra_state_dict'. No need to load 
        # the extra state for the super class.
        if strict and int(state["G"]) != self._G:
            raise ValueError(
                "SymmetryOptimizer generator-index mismatch: "
                f"saved={state['G']}, current={self._G}"
            )

        self._blkNrmEMA.load_state_dict(
            state["blkNrmEMA"],
            strict=strict
        )

        self._baseBlkNrmEMA.load_state_dict(
            state["baseBlkNrmEMA"],
            strict=strict
        )

        savedCoeffs = state["liCoeffs"]

        if savedCoeffs is None:
            self._liCoeffs = None
        else:
            self._liCoeffs = savedCoeffs.to(self._device).clone()

        savedCoeffsJet = state["liCoeffsJet"]

        if savedCoeffsJet is None:
            self._liCoeffsJet = None
        else:
            self._liCoeffsJet = savedCoeffsJet.to(self._device).clone()


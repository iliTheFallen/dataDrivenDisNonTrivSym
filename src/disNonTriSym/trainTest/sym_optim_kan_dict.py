import math
import warnings
from collections import OrderedDict
from io import TextIOBase
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.data import data_utils as du
from disNonTriSym.model.symmetry_generator import SymmetryGenerator
from disNonTriSym.trainTest.kan_dict_analysis import (
    KANDictAnalysis,
    KAN_NULL_REL_TOL_F,
    KAN_NULL_REL_TOL_A
)
from disNonTriSym.trainTest.exceptions import (
    DiscoveryExhausted,
    DiscoveryRecoveryFailure,
    KANDictAllowedSubspaceExhausted
)
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode
from disNonTriSym.trainTest.symmetry_optimizer import (
    SymmetryOptimizer,
    SYM_OPTIM_GRP_COST,
    J_INF_SYM,
    J_LIN_IND,
    C_NON_CNST,
    C_ANTI_SLTN
)


# Single genuine objective for the KANDict nullspace optimizer.
J_KAN_NTR = "_kanNTRCost"


class SymOptimKANDict(SymmetryOptimizer):
    """
    KANDict finite-dictionary optimizer for intrinsic symmetry discovery.

    This optimizer uses the existing SymmetryOptimizer infrastructure for
    batching, anchor generation, old-generator caches, diagnostics and logging,
    but replaces the old soft objectives

        J_sym      and      J_ind

    by hard linear-algebraic constraints in the coefficient space of the current
    KANDict-based SymmetryGenerator.

    If a is the combined flat coefficient vector of the current generator, and

        Y_F(a) = B_F a        prolonged response on infinitesimal-symmetry anchors,
        Y_E(a) = B_E a        base TE-response on LI anchors,

    then the allowed coefficient space is built as

        N_F   = ker(A_F B_F),
        Z_add = ker(C_nonadd N_F),
        N_add = N_F Z_add,
        N_int = N_F Z_int,
        N_E   = ker(Q_old,E^T B_E N_int),
        T     = orth(N_int N_E).

    Here C_nonadd is the sampled matrix of the manuscript operator
    T_nadd[v] = (xi, vec(d_u phi)).  Since N_F already satisfies the determining
    equations, ker(C_nonadd N_F) is precisely the represented sampled additive
    solution sector for a linear DE.  Z_int is the orthogonal complement of
    Z_add in N_F-coordinates and therefore chooses one coefficient-space
    representative of each vector-space quotient class.

    Training then optimizes only the non-triviality objective while projecting
    the gradient and post-step coefficient vector to Im(T).
    """

    def __init__(
        self,
        eqn: Equation,
        model: nn.Module,
        numEpochs: int,
        numSteps: int,
        valSteps: int = -1,
        optimNames: List[str] = [],
        optimMode: OptimMode = OptimMode.TRAINING,
        # **************************************************
        optims: List[str] = ["AdamW"],
        learningRate: List[float] = [0.0003],
        hasScheduler: List[bool] = [True],
        pctStart: List[float] = [0.3],
        divFactor: List[float] = [10.0],
        finalDivFactor: List[float] = [10.0],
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
        rowChunkSize: int = TrainTestConf.trainTest_kanRowChunkSize,
        nullRelTolF: float = KAN_NULL_REL_TOL_F,
        nullRelTolE: float = 1e-8,
        ntrWeight: float = TrainTestConf.trainTest_kanNTRWeight,
        normMinWeight: float = TrainTestConf.trainTest_kanMinNormWeight,
        normMaxWeight: float = 1.0,
        nullRelTolA: float = KAN_NULL_REL_TOL_A,
        minBlockRMS: float = TrainTestConf.trainTest_kanMinBlockRMS,
        ntrRatioThreshold: float = TrainTestConf.trainTest_kanNTRRatioThreshold,
        ntrQuantile: float = TrainTestConf.trainTest_kanNTRQuantile,
        gammaStart: float = TrainTestConf.trainTest_kanGammaStart,
        gammaFinal: float = TrainTestConf.trainTest_kanGammaFinal,
        speedTargetRMS: float = TrainTestConf.trainTest_kanSpeedTargetRMS,
        speedTailFraction: float = TrainTestConf.trainTest_kanSpeedTailFraction,
        speedRhoMax: float = TrainTestConf.trainTest_kanSpeedRhoMax,
        speedSpikeWeight: float = TrainTestConf.trainTest_kanSpeedSpikeWeight,
        initMaxTries: int = TrainTestConf.trainTest_kanInitMaxTries,
        adamBetas: List[float] = TrainTestConf().trainTest_adamBetas,
        weightDecay: float = TrainTestConf.trainTest_weightDecay,
        ntrGateSlope: float = TrainTestConf.trainTest_kanNTRGateSlope,
        ntrGateFactor: float = TrainTestConf.trainTest_kanNTRGateFactor,
        initVisibleRMS: float = TrainTestConf.trainTest_kanInitVisibleRMS,
    ):
        """
        @brief Initialize fixed-dictionary discovery with configured run controls.
        @param rowChunkSize Positive configured VJP/response-row batch size.
        @param ntrWeight Independent gated NTR objective weight.
        @param normMinWeight Independent minimum block-norm penalty weight.
        @param adamBetas Adam-family betas forwarded without changing creation order.
        @param weightDecay Explicit Adam-family decay.
        @param ntrGateSlope Sigmoid gate slope.
        @param ntrGateFactor Multiplier of the existing NTR ratio threshold in the gate.
        @param initVisibleRMS Off-shell recovery-candidate RMS target, not a visibility epsilon.
        @param minBlockRMS Minimum block-RMS hinge target passed to the parent.
        @param ntrRatioThreshold Ratio target shared by loss and acceptance.
        @param ntrQuantile Lower ratio quantile for gating and validation.
        @param gammaStart Initial penalty-continuation value.
        @param gammaFinal Final penalty-continuation value.
        @param speedTargetRMS Post-step off-shell speed normalization target.
        @param speedTailFraction Upper-tail sample fraction in the spike penalty.
        @param speedRhoMax Shared speed ratio bound and spike-penalty scale.
        @param speedSpikeWeight Weight of the existing speed-spike penalty.
        @param initMaxTries Maximum draws in allowed-subspace recovery.
        @note Assignments, parent construction and later recovery retain their order.
        """
        if type(rowChunkSize) is not int or rowChunkSize <= 0:
            raise ValueError("trainTest_kanRowChunkSize must be a positive integer (not a boolean/string/float/null).")
        # Response-matrix / nullspace settings must be defined before the super
        # constructor creates optimizers and possibly calls subclass methods.
        self._kanRowChunkSize = rowChunkSize
        self._kanNullRelTolF  = nullRelTolF
        self._kanNullRelTolA  = nullRelTolA
        self._kanNullRelTolE  = nullRelTolE
        self._kanNTRWeight    = ntrWeight
        self._kanNormMinW     = normMinWeight

        super().__init__(
            eqn,
            model,
            numEpochs,
            numSteps,
            valSteps=valSteps,
            optimMode=optimMode,
            optimNames=optimNames,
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
            minBlockRMS=minBlockRMS,
            ntrRatioThreshold=ntrRatioThreshold,
            adamBetas=adamBetas,
            weightDecay=weightDecay
        )

        # Section IV uses alpha=0.9 for the prolonged-response block scales.
        self._blkNrmEMA._beta = 0.9

        # Initialization hyperparameters for KANDict coefficients
        self._kanInitCoeffScale    = initVisibleRMS
        self._kanInitCoeffMaxTries = initMaxTries

        # Raw, metric-independent objects.  These are built once after anchor
        # generation because the architecture and anchors are then fixed.
        self._kanBF           = None  # Prolonged response matrix: (A_F*D_s, N)
        self._kanLF           = None  # A_F B_F: (A_F*E, N)
        self._kanBQ           = None  # On-shell characteristic response: (A_F*Q, N)
        self._kanBE           = None  # Base response matrix: (A_E*BSD, N)
        self._kanYoldERaw     = None # Old raw LI responses: (G-1, A_E, BSD+BSD*P)
        self._kanBNorm        = None  # Base response matrix used only for coefficient initialization
        self._kanBInitOn      = None  # On-shell base responses for speed-tail initialization
        self._kanAnchorsReady = False
        self._kanVisibleTol   = 1e-12 # Off-shell RMS speed threshold for initialization.

        # Controlling the spike in ||v||
        self._kanSpeedTargetRMS = speedTargetRMS # Used to normalize 'a' in '_renormalizeCurrentCoeffBySpeed' (TRMS).
        self._kanSpeedTailFrac  = speedTailFraction # (TF)
        self._kanSpeedRhoMax    = speedRhoMax # (SRM)
        self._kanSpeedSpikeW    = speedSpikeWeight # (SW)
        self._kanNTRQuantile    = ntrQuantile # (Qua)
        self._kanNTRGateSlope   = ntrGateSlope
        self._kanNTRGateFactor  = ntrGateFactor
        self._kanNTRGammaStart  = gammaStart
        self._kanNTRGammaFinal  = gammaFinal

        # Nullspace / allowed-subspace objects.
        self._kanNF          = None  # ker(A_F B_F), orthonormal columns
        self._kanNAdd        = None  # Represented additive solution sector inside N_F
        self._kanNInt        = None  # Coefficient-orthogonal representatives of N_F / N_Add
        self._kanNE          = None  # ker(Q_old,E^T B_E N_Int), orthonormal columns
        self._kanT           = None  # orth(N_Int N_E), orthonormal columns
        self._kanRankF       = -1
        self._kanRankA       = -1   # rank(C_nonadd N_F) = represented vector-quotient dimension
        self._kanRankE       = -1
        self._kanDimNF       = -1
        self._kanDimNAdd     = -1
        self._kanDimNInt     = -1
        self._kanDimNE       = -1
        self._kanDimT        = -1
        self._kanSVF         = None
        self._kanSVA         = None
        self._kanCAddShape   = None
        self._kanCAddNFShape = None

        # Characteristic-response ranks are diagnostics only.  They distinguish
        # the full determining nullspace, its additive part, and the retained
        # quotient representatives on the same on-shell anchor set.
        self._kanRankQFull = -1
        self._kanRankQAdd  = -1
        self._kanRankQInt  = -1
        self._kanSVQFull   = None
        self._kanSVQAdd    = None
        self._kanSVQInt    = None

        # Diagnostics for the *current* final allowed basis T.  These reproduce
        # the earlier rank(C_Q T) calculation, now for arbitrary Q=numDep:
        # C_Q T has shape (numAnchors * Q, dim T).
        self._kanRankQT    = -1
        self._kanDimKerQT  = -1
        self._kanSVQT      = None
        self._kanCQTShape  = None

        # Lightweight diagnostics for the projected-coefficient dynamics.
        self._kanProjCnt      = torch.zeros((2,), dtype=torch.int32, device=device) # grad, coeff
        self._kanProjRelJump  = torch.zeros((2,), device=device) # grad jump, coeff jump
        self._kanNTRLossStats = torch.zeros((5,), device=device) # gated NTR, c_min, spike, gamma, total
        self._kanNTRLossCnt   = torch.zeros((1,), dtype=torch.int32, device=device)

    # ######################################################################
    # ######################### Compatibility checks #######################
    # ######################################################################
    def _checkForKANDictModule(self):
        """
        Check that the active generator exposes the coefficient-linear API.

        Already-discovered generators only need to be evaluable for diagnostics
        and old-span construction.  The current generator additionally needs
        flatCoeff, setFlatCoeff and responseMatrix.
        """
        module = self.module[self._G - 1]
        assert isinstance(module, SymmetryGenerator), \
        (
            f"Current generator is not a SymmetryGenerator; "
            f"but {module.__class__.__name__}."
        )

        for attr in ["flatCoeff", "setFlatCoeff", "responseMatrix"]:
            assert hasattr(module, attr), \
            (
                f"Current SymmetryGenerator has no '{attr}' method. "
                "Please use symmetry_generator_update#41.py or later."
            )

        if hasattr(module, "isUseKANDict"):
            assert module.isUseKANDict, \
            (
                "SymOptimKANDict expects the active SymmetryGenerator to use "
                "the KANDict backend."
            )

    # #####################
    # Convenience methods
    # #####################
    def _currentModule(self) -> SymmetryGenerator:
        return self.module[self._G - 1]

    def _currentCoeff(self) -> torch.Tensor:
        return self._currentModule().flatCoeff()

    @torch.no_grad()
    def _setCurrentCoeff(self, coeff: torch.Tensor):
        self._currentModule().setFlatCoeff(coeff)

    def _detOrder(self) -> int:
        if hasattr(self._eqn, "originalJS"):
            return self._eqn.originalJS.order
        return self._eqn.jetSpace.order

    # ######################################################################
    # Methods called by the constructor of the super-class 'Optimizer'
    # ######################################################################
    def _paramsToBeOptimized(self, optimName: str, learningRate: float):
        """
        Restrict the torch optimizer to the active generator parameters.

        The parent SymmetryOptimizer already freezes old generators in training
        mode.  This override is just an additional guard against accidentally
        optimizing old-generator parameters.
        """
        self._checkForKANDictModule()

        return filter(
            lambda param: param.requires_grad,
            self.module[self._G - 1].parameters()
        )

    def _prepareOptimGroups(self, optimGroups: OrderedDict):
        optimGroups[SYM_OPTIM_GRP_COST] = [
            # Genuine objective
            J_KAN_NTR,
            # Diagnostics only
            J_INF_SYM,
            J_LIN_IND,
            C_NON_CNST,
            C_ANTI_SLTN
        ]

    def _generateCostFuncs(self, costFuncs: OrderedDict):
        costFuncs[J_KAN_NTR] = self._kanNTRCost

    def _generateConstraints(self, constraints: OrderedDict):
        # Symmetry and global TE-novelty are hard nullspace constraints now.
        # No soft constraints are needed in this revision.
        return None

    def _generateStepDiagnostics(self, stepDiags: OrderedDict):
        stepDiags[J_INF_SYM]   = self._infSymDiag
        stepDiags[J_LIN_IND]   = self._linIndDiag
        stepDiags[C_NON_CNST]  = self._nonCnstCnstr
        stepDiags[C_ANTI_SLTN] = self._antiSltnStatsTracker

    # ######################################################################
    # ####################### Linear algebra utilities #####################
    # ######################################################################
    # Preserve optimizer helper entry points while sharing their numerical policy.
    _svdFull             = staticmethod(KANDictAnalysis._svdFull)
    _nullBasis           = staticmethod(KANDictAnalysis._nullBasis)
    _kernelAndComplement = staticmethod(KANDictAnalysis._kernelAndComplement)
    _responseRank        = staticmethod(KANDictAnalysis._responseRank)
    _orthColumns         = staticmethod(KANDictAnalysis._orthColumns)
    _rankAtTols          = staticmethod(KANDictAnalysis._rankAtTols)

    def _operatorAnalysis(self):
        """@return Shared analysis inputs without constructing training machinery."""
        return KANDictAnalysis(
            self._eqn,
            self._currentModule(),
            self._infAnchorData["S_anch"],
            self._kanRowChunkSize,
            self._kanNullRelTolF,
            self._kanNullRelTolA
        )

    # ######################################################################
    # ######################## Anchor dataset hook #########################
    # ######################################################################
    def _buildRawResponseOperators(self):
        """
        Build raw response matrices and the raw determining operator.

        This is called once after anchor datasets have been generated.  It does
        not use blockwise normalization; therefore the F-kernel N_F is metric
        independent and can also be built once.
        """
        module   = self._currentModule()
        analysis = self._operatorAnalysis()
        analysis._buildRawResponseOperators()
        self._kanBF = analysis._kanBF
        self._kanLF = analysis._kanLF
        self._kanBQ = analysis._kanBQ

        numCoeff = self._kanBF.shape[1]
        B_F_3    = self._kanBF.view(self._infAnchorData["S_anch"].shape[0], -1, numCoeff)
        BSD      = self._eqn.jetSpace.BSD

        # Base response used for initialization/normalization.
        # Use off-shell anchors for ambient visibility even for the first
        # generator (which has no LI novelty anchors).
        if self._G > 1:
            S_norm = self._liAnchorData["S_anch"]
        else:
            S_norm = self._kanInitOffShellAnchors

        self._kanBNorm = module.responseMatrix(
            S_norm,
            evalOrder=0,
            rowChunkSize=self._kanRowChunkSize,
            isDetach=True
        ).detach()
        self._kanBInitOn = B_F_3[:, :BSD, :].reshape(-1, numCoeff).detach()

        # ---------------------- Base TE / LI side ----------------------
        if self._G > 1:
            S_E = self._liAnchorData["S_anch"]
            B_E = module.responseMatrix(
                S_E,
                evalOrder=0,
                rowChunkSize=self._kanRowChunkSize,
                isDetach=True
            ).detach() # (A_E*BSD, N)

            BSD = self._eqn.jetSpace.BSD
            assert B_E.shape[0] == S_E.shape[0] * BSD, \
                (
                    "B_E row count does not match LI anchor shape: "
                    f"B_E.shape={tuple(B_E.shape)}, S_E.shape={tuple(S_E.shape)}, BSD={BSD}."
                )

            self._kanBE       = B_E
            self._kanYoldERaw = self._liAnchorData["M_anch"].detach()
        else:
            self._kanBE       = None
            self._kanYoldERaw = None

    def _buildNF(self):
        """
        Build N_F = ker(A_F B_F).  This is independent of LI metric scales. Therefore, 
        it is called once after anchor dataset has been generated and '_buildRawResponseOperators' 
        is successfully called.
        """
        if self._kanLF is None:
            raise RuntimeError("Raw determining operator has not been built yet.")

        analysis = self._operatorAnalysis()
        analysis._kanLF = self._kanLF
        analysis._buildNF()
        N_F, S_F, rankF = analysis._kanNF, analysis._kanSVF, analysis._kanRankF

        if N_F.shape[1] < 1:
            raise DiscoveryExhausted(
                "The KANDict determining operator has zero nullity. "
                "No infinitesimal-symmetry candidate exists in this dictionary."
            )

        self._kanNF    = N_F.detach()
        self._kanSVF   = S_F.detach()
        self._kanRankF = rankF
        self._kanDimNF = int(N_F.shape[1])

    def _buildAdditiveFreeBasis(self):
        """@brief Delegate additive quotient/Q diagnostics; preserve discovery stops.
        @note Equation metadata is authoritative for additive-sector removal.
        """
        if self._kanNF is None:
            raise RuntimeError("N_F has not been built yet.")
        if not self._eqn.isLinear:
            warnings.warn(
                "Automatic additive-sector quotienting is defined only for the "
                "linear-DE branch. Proceeding without additive exclusion."
            )
        analysis        = self._operatorAnalysis()
        analysis._kanNF = self._kanNF
        analysis._kanBQ = self._kanBQ
        analysis._buildAdditiveFreeBasis()
        self._kanCAddShape   = analysis._kanCAddShape
        self._kanCAddNFShape = analysis._kanCAddNFShape
        if self._eqn.isLinear and analysis._kanDimNInt < 1:
            raise DiscoveryExhausted(
                "After removing the represented additive solution sector, no "
                "non-additive coefficient direction remains in ker(A_F B_F)."
            )
        names = ["NAdd", "NInt", "SVA", "RankA", "DimNAdd", "DimNInt"]
        for name in names:
            setattr(self, "_kan" + name, getattr(analysis, "_kan" + name))
        if self._eqn.isLinear and self._kanBQ is not None:
            analysis._buildCharacteristicDiagnostics()
            for name in ("SVQFull", "RankQFull", "SVQAdd", "RankQAdd", "SVQInt", "RankQInt"):
                setattr(self, "_kan" + name, getattr(analysis, "_kan" + name))

    def _updateAllowedCharacteristicDiagnostics(self):
        """
        Measure the on-shell characteristic image of the current allowed basis T.

        For q dependent variables, every anchor contributes q characteristic
        coordinates,

            Q^alpha_v = phi^alpha - sum_i u_i^alpha xi^i.

        The matrix self._kanBQ is the sampled characteristic-response operator.
        Thus, for a represented generator with manuscript coefficient vector
        Theta,

            vec(Q_{v_Theta}) = B_Q Theta.

        In particular, "B_Q T" contains the sampled characteristic responses of
        the allowed coefficient-space basis directions. Hence "B_Q T" has shape 
        (A_F*q, dim T), and

            rank(B_Q T)

        is the number of currently allowed coefficient directions that remain
        distinguishable through their on-shell characteristics.  Its nullity is
        the dimension of allowed coefficient combinations whose sampled
        characteristic vanishes.  This is the q-component generalization of the
        previous rank(C_Q T) diagnostic.

        This routine is diagnostic only: it does not alter T.
        """
        if self._kanBQ is None or self._kanT is None:
            self._kanRankQT   = -1
            self._kanDimKerQT = -1
            self._kanSVQT     = None
            self._kanCQTShape = None
            return

        C_QT         = self._kanBQ @ self._kanT
        S_QT, rankQT = SymOptimKANDict._responseRank(
            C_QT,
            relTol=self._kanNullRelTolA
        )

        self._kanSVQT     = S_QT.detach()
        self._kanRankQT   = rankQT
        self._kanDimKerQT = int(self._kanT.shape[1] - rankQT)
        self._kanCQTShape = tuple(C_QT.shape)

    def _prSpikeDiagnostics(self, a0: torch.Tensor):
        """
        Prolonged-response spike diagnostics. They have no effect on 
        the decision for initial coefficient vector 'a0'.
        """

        # B_F was built from responseMatrix(..., evalOrder=detOrder), so its row
        # block dimension is inferred from the matrix itself rather than from
        # the ambient/current jetSpace object.  This avoids accidental mismatch
        # if detOrder and the full model jet order ever differ.
        numAnchF = self._infAnchorData["S_anch"].shape[0]
        dimPr    = self._kanBF.shape[0] // numAnchF

        if self._kanBF.shape[0] != numAnchF * dimPr:
            raise RuntimeError(
                "B_F row count is not divisible by the number of infinitesimal "
                f"anchors: B_F.shape={tuple(self._kanBF.shape)}, "
                f"numAnchF={numAnchF}."
            )

        pr = self._kanBF @ a0
        pr = pr.reshape(numAnchF, dimPr)

        finiteRows = torch.isfinite(pr).all(dim=-1)
        pr         = pr[finiteRows]

        if pr.shape[0] < 1:
            return None

        prSpeed = pr.norm(p=2, dim=-1)
        prSpeed = prSpeed[torch.isfinite(prSpeed)]

        if prSpeed.numel() < 1:
            return None

        prQ50 = torch.quantile(prSpeed, 0.50).clamp_min(1e-12)
        prQ99 = torch.quantile(prSpeed, 0.99)
        prMx  = prSpeed.max()

        prRho99  = prQ99 / prQ50
        prRhoMax = prMx / prQ50

        # Coordinate/block concentration of prolonged response energy.
        # This penalizes concentration, not total derivative energy.
        coordEnergy = pr.pow(2).mean(dim=0)
        totalEnergy = coordEnergy.sum().clamp_min(1e-12)
        coordProb   = coordEnergy / totalEnergy

        jetConc = coordProb.max()

        return (
            prRho99.detach(), 
            prRhoMax.detach(), 
            jetConc.detach()
        )

    @torch.no_grad()
    def _initializeAllowedCoeff(self):
        """
        Initialize the active KANDict coefficient vector inside Im(T).

        The initializer only chooses an initial feasible direction inside the
        already-built allowed subspace T. It does not modify the hard determining
        residual constraint, the global LI constraint, or the training objective.

        Candidate score:
            baseSpikeScore
                favors candidates whose base speed ||v|| is not pointwise spiky.

            coeffScore
                mildly discourages ill-conditioned representatives requiring
                very large KANDict coefficients to produce visible base motion.
        """
        if self._kanT is None:
            raise RuntimeError("Allowed basis T has not been built yet.")

        if self._kanBNorm is None:
            raise RuntimeError("Base response matrix for initialization is not available.")

        T = self._kanT
        r = T.shape[1]
        if r == 0:
            raise DiscoveryExhausted(
                f"Novelty-restricted coefficient space has dimension zero for generator #{self._G}."
            )

        # If restored from a checkpoint, keep the existing nonzero coefficient
        # vector, but project it into the current allowed subspace.
        aCur = self._currentCoeff().detach()
        aCur = T @ (T.T @ aCur)

        BSD = self._eqn.jetSpace.BSD
        def visibilityAndTail(a: torch.Tensor):
            off   = (self._kanBNorm @ a).reshape(-1, BSD)
            speed = (self._kanBInitOn @ a).reshape(-1, BSD).norm(p=2, dim=-1)
            if not torch.isfinite(speed).all() or not torch.isfinite(off).all():
                return float("nan"), float("nan")
            rms  = float(torch.sqrt(off.square().sum(dim=-1).mean()))
            tail = float(speed.quantile(0.99) / speed.quantile(0.50).clamp_min(1e-12))
            return rms, tail

        yCurNorm, curTail = visibilityAndTail(aCur)

        if math.isfinite(yCurNorm) and yCurNorm > self._kanVisibleTol and curTail < self._kanSpeedRhoMax:
            self._setCurrentCoeff(aCur)
            self._currentModule().invalidateLastEval()

            print(
                "  +Using projected existing KANDict coefficients inside allowed subspace:\n"
                f"\t-dim T: {T.shape[1]}\n"
                f"\t-||a||: {aCur.norm(p=2).item():.4e}\n"
                f"\t-off-shell RMS speed: {yCurNorm:.4e}\n"
                f"\t-q99/q50: {curTail:.4e}",
                flush=True
            )
            print("-" * 50, flush=True)
            return

        bestA     = None
        bestNorm  = None
        bestScore = None
        bestInfo  = None

        bestVisibleNorm = 0.0
        sawVisible      = math.isfinite(yCurNorm) and yCurNorm > self._kanVisibleTol
        sawNonfinite    = not math.isfinite(yCurNorm)

        module = self._currentModule()
        BSD    = module.jetSpace.BSD

        # Mild initializer-only coefficient penalty.
        # This should stay small; it is not a training regularizer.
        gammaCoeff = 5.0e-2

        for _ in range(self._kanInitCoeffMaxTries):
            d = torch.randn(r, device=self.device, dtype=T.dtype)
            d = d / d.norm(p=2).clamp_min(1e-12)

            a = T @ d

            y     = self._kanBNorm @ a
            yNorm = torch.sqrt(y.reshape(-1, BSD).square().sum(dim=-1).mean()).detach()
            if not torch.isfinite(yNorm):
                sawNonfinite = True

            if torch.isfinite(yNorm):
                bestVisibleNorm = max(bestVisibleNorm, float(yNorm))

            if (not torch.isfinite(yNorm)) or yNorm <= self._kanVisibleTol:
                continue
            sawVisible = True

            # Normalize visible base response before comparing candidates.
            a0 = (self._kanInitCoeffScale / yNorm.clamp_min(self._kanVisibleTol)) * a
            a0 = T @ (T.T @ a0)
            # RMS_E(v)
            y0     = self._kanBNorm @ a0
            y0Norm = torch.sqrt(y0.reshape(-1, BSD).square().sum(dim=-1).mean()).detach()

            if (not torch.isfinite(y0Norm)) or y0Norm <= self._kanVisibleTol:
                continue

            # --------------------------------------------------------------
            # Base speed spikiness score: ||v||
            # --------------------------------------------------------------
            speed = (self._kanBInitOn @ a0).reshape(-1, BSD).norm(p=2, dim=-1)
            if not torch.isfinite(speed).all():
                sawNonfinite = True
                continue
            speed = speed[torch.isfinite(speed)]

            if speed.numel() < 1:
                continue

            q50 = torch.quantile(speed, 0.50)
            q99 = torch.quantile(speed, 0.99)
            mx  = speed.max()

            q50Safe = q50.clamp_min(1e-12)

            rho99  = q99 / q50Safe
            rhoMax = mx  / q50Safe

            if not torch.isfinite(rho99) or rho99 >= self._kanSpeedRhoMax:
                continue

            baseSpikeScore = rho99 + 0.01 * rhoMax

            # --------------------------------------------------------------
            # Coefficient-size score
            # --------------------------------------------------------------
            coeffRMS   = a0.norm(p=2) / (a0.numel() ** 0.5)
            coeffScore = torch.log1p(coeffRMS)

            # --------------------------------------------------------------
            # Combined initializer-only score
            # --------------------------------------------------------------
            score = baseSpikeScore + gammaCoeff * coeffScore

            if bestScore is None or score < bestScore:
                bestA     = a0.detach()
                bestNorm  = y0Norm.detach()
                bestScore = score.detach()
                bestInfo  = (
                    rho99.detach(),
                    rhoMax.detach(),
                    baseSpikeScore.detach(),
                    coeffRMS.detach(),
                    coeffScore.detach()
                )
                bestPrDiag = self._prSpikeDiagnostics(a0.detach())
                if not (bestPrDiag is None):
                    bestInfo = bestInfo + bestPrDiag
                else:
                    bestInfo = bestInfo + (None, )

        # No visible allowed generator remains for this representation.
        if bestA is None or bestNorm is None or bestNorm <= self._kanVisibleTol:
            if sawVisible or sawNonfinite:
                raise DiscoveryRecoveryFailure(
                    self._G,
                    f"Visible or nonfinite directions were encountered, but none met "
                    f"the finite-speed and q99/q50 < {self._kanSpeedRhoMax:g} "
                    f"conditions in {self._kanInitCoeffMaxTries} draws."
                )
            raise KANDictAllowedSubspaceExhausted(
                genIdx=self._G, 
                dimT=int(T.shape[1]),
                bestVisibleRMS=bestVisibleNorm, 
                visibleTol=float(self._kanVisibleTol)
            )

        a0 = T @ (T.T @ bestA)

        self._setCurrentCoeff(a0)
        self._currentModule().invalidateLastEval()

        y0     = (self._kanBNorm @ a0).reshape(-1, BSD)
        y0Norm = torch.sqrt(y0.square().sum(dim=-1).mean()).detach()

        msg = (
            "  +Initialized KANDict coefficients inside allowed subspace:\n"
            f"\t-dim T: {T.shape[1]}\n"
            f"\t-||a0||: {a0.norm(p=2).item():.4e}\n"
            f"\t-rms(B_norm a0): {y0Norm.item():.4e}"
        )

        if bestInfo is not None:
            (
                rho99,
                rhoMax,
                baseSpikeScore,
                coeffRMS,
                coeffScore, 
                *_
            ) = bestInfo

            msg += (
                "\n"
                f"\t-init speed q99/q50: {rho99.item():.4e}\n"
                f"\t-init speed max/q50: {rhoMax.item():.4e}\n"
                f"\t-init base spikiness score: {baseSpikeScore.item():.4e}\n"
                f"\t-init coeff RMS: {coeffRMS.item():.4e}\n"
                f"\t-init coeff score: {coeffScore.item():.4e}\n"
                f"\t-init combined score: {bestScore.item():.4e}"
            )

            if not (bestInfo[5] is None):
                prDiag = bestInfo[5:]
                msg += (
                    "\n"
                    f"\t-init pr-speed q99/q50: {prDiag[0].item():.4e}\n"
                    f"\t-init pr-speed max/q50: {prDiag[1].item():.4e}\n"
                    f"\t-init jet concentration: {prDiag[2].item():.4e}"
                )

        print(msg, flush=True)
        print("-" * 50, flush=True)

    def generateAnchorDataset(
        self,
        trainDL: DataLoader,
        validDL: DataLoader=None,
        liNumSmpl: int=65536,
        infNumSmpl: int=2000
    ):
        if self._kanAnchorsReady:
            warnings.warn("An attempt to call 'generateAnchorDataset' more than once")
            return

        super().generateAnchorDataset(
            trainDL,
            validDL=validDL,
            liNumSmpl=liNumSmpl,
            infNumSmpl=infNumSmpl,
        )

        # The first generator has no LI anchors; sample the perturbed members
        # of the training pairs for its off-shell visibility operator.
        if self._G == 1:
            off = []
            n = 0
            for batch in trainDL:
                _, pointsBar = self._extractIdxAndPnts(batch, False)
                take = min(pointsBar.shape[0], infNumSmpl - n)
                off.append(pointsBar[:take, :self._eqn.jetSpace.BSD])
                n += take
                if n == infNumSmpl:
                    break
            self._kanInitOffShellAnchors = torch.cat(off, dim=0)

        print("  +Building raw response operators...", flush=True)
        self._buildRawResponseOperators()
        print("  +Building nullspace for determining residual operator...", flush=True)
        self._buildNF()
        print("  +Extracting the represented additive solution sector...", flush=True)
        self._buildAdditiveFreeBasis()

        # Build initial LI scales and the allowed basis before the first training
        # step. The parent optimizer also refreshes these scales periodically.
        if self._G > 1:
            self._updateBaseBlkNrmScales()
        print("  +Building initial allowed basis...", flush=True)
        self._buildAllowedBasisE()
        # rank(C_Q T) is a pre-training/per-discovery diagnostic.  Computing it
        # here avoids repeating a comparatively expensive SVD whenever the LI
        # metric refreshes T during training.
        self._updateAllowedCharacteristicDiagnostics()
        print("  +Initializing KANDict coefficients...", flush=True)
        self._initializeAllowedCoeff()

        self._kanAnchorsReady = True

        # Operator-related log info.
        print("  +KANDict response/nullspace operator stats:", flush=True)
        print(f"\t-B_F shape: {tuple(self._kanBF.shape)}", flush=True)
        print(f"\t-L_F shape: {tuple(self._kanLF.shape)}", flush=True)
        print(f"\t-rank(L_F): {self._kanRankF}", flush=True)
        print(f"\t-dim N_F: {self._kanDimNF}", flush=True)
        if self._kanCAddShape is not None:
            print(f"\t-C_nonadd shape: {self._kanCAddShape}", flush=True)
            print(f"\t-(C_nonadd N_F) shape: {self._kanCAddNFShape}", flush=True)
            print(
                f"\t-rank(C_nonadd N_F) / dim N_add / dim N_int: "
                f"{self._kanRankA} / {self._kanDimNAdd} / {self._kanDimNInt}",
                flush=True,
            )
            print(
                f"\t-rank(C_nonadd N_F) by rel tol: "
                f"{SymOptimKANDict._rankAtTols(self._kanSVA)}",
                flush=True,
            )
            if self._kanSVA is not None and self._kanSVA.numel() > 0:
                print(
                    f"\t-sv(C_nonadd N_F) max/median/min: "
                    f"{self._kanSVA.max().item():.4e} / "
                    f"{self._kanSVA.median().item():.4e} / "
                    f"{self._kanSVA.min().item():.4e}",
                    flush=True,
                )
            print(
                f"\t-characteristic response ranks [full, additive, intrinsic]: "
                f"[{self._kanRankQFull}, {self._kanRankQAdd}, {self._kanRankQInt}]",
                flush=True,
            )
            print(
                f"\t-rank(B_Q N_F) by rel tol: "
                f"{SymOptimKANDict._rankAtTols(self._kanSVQFull)}",
                flush=True,
            )
            print(
                f"\t-rank(B_Q N_add) by rel tol: "
                f"{SymOptimKANDict._rankAtTols(self._kanSVQAdd)}",
                flush=True,
            )
            print(
                f"\t-rank(B_Q N_int) by rel tol: "
                f"{SymOptimKANDict._rankAtTols(self._kanSVQInt)}",
                flush=True,
            )
        if self._G > 1:
            print(f"\t-B_E shape: {tuple(self._kanBE.shape)}", flush=True)
            print(f"\t-rank(C_E): {self._kanRankE}", flush=True)
            print(f"\t-dim N_E: {self._kanDimNE}", flush=True)
        print(f"\t-dim T: {self._kanDimT}", flush=True)
        if self._kanCQTShape is not None:
            print(f"\t-C_Q T shape: {self._kanCQTShape}", flush=True)
            print(
                f"\t-rank(C_Q T) / dim ker(C_Q T) / dim T: "
                f"{self._kanRankQT} / {self._kanDimKerQT} / {self._kanDimT}",
                flush=True,
            )
            print(
                f"\t-rank(C_Q T) by rel tol: "
                f"{SymOptimKANDict._rankAtTols(self._kanSVQT)}",
                flush=True,
            )
            if self._kanSVQT is not None and self._kanSVQT.numel() > 0:
                print(
                    f"\t-sv(C_Q T) max/median/min: "
                    f"{self._kanSVQT.max().item():.4e} / "
                    f"{self._kanSVQT.median().item():.4e} / "
                    f"{self._kanSVQT.min().item():.4e}",
                    flush=True,
                )
        # Whether the calculated rank is robust or tolerance artifact
        print(f"\t-rank(L_F) by rel tol: {SymOptimKANDict._rankAtTols(self._kanSVF)}", flush=True)
        if self._kanSVF is not None and self._kanSVF.numel() > 0:
            print(
                f"\t-sv(L_F) max/median/min: "
                f"{self._kanSVF.max().item():.4e} / "
                f"{self._kanSVF.median().item():.4e} / "
                f"{self._kanSVF.min().item():.4e}",
                flush=True,
            )
        print("-" * 50, flush=True)

    # ######################################################################
    # ################# Building allowed subspace for discovery ############
    # ######################################################################
    def _baseRowDenom(self, numAnch: int) -> torch.Tensor:
        """
        Denominator used by BlockNormEMA.whitenVec for the base TE rows only.

        B_E is stored in sample-major flattened order: (sample, base-coordinate).
        This routine returns the matching row denominators so that dividing B_E
        row-wise is equivalent to applying _baseBlkNrmEMA.whitenVec(...) and
        then taking the first BSD coordinates.
        """
        if self._liScales is None:
            raise RuntimeError("LI scales are not available yet.")

        P = self._eqn.jetSpace.numInd
        Q = self._eqn.jetSpace.numDep

        denXi  = (self._liScales[0] + self._baseBlkNrmEMA._eps) * math.sqrt(P)
        denPhi = (self._liScales[1] + self._baseBlkNrmEMA._eps) * math.sqrt(Q)

        perCoord = torch.cat([
            denXi.expand(P),
            denPhi.expand(Q),
        ], dim=0).to(device=self.device, dtype=self._kanBE.dtype)

        return perCoord.repeat(numAnch)

    @torch.no_grad()
    def _leftMultiplyWhitenBE(
        self,
        QoldE: torch.Tensor,
        numAnch: int,
        rowChunkSize: int=65536,
    ) -> torch.Tensor:
        """
        Compute QoldE.T @ whiten(B_E) without materializing whiten(B_E) @ N_F.

        QoldE : (A*BSD, r_old)
        B_E   : (A*BSD, N)

        Returns:
            QoldE.T @ whiten(B_E), shape (r_old, N).
        """
        if self._kanBE is None:
            raise RuntimeError("Raw B_E is not available.")

        numRows, numCoeff = self._kanBE.shape
        rowDen = self._baseRowDenom(numAnch)

        assert rowDen.numel() == numRows, \
            (
                f"rowDen length mismatch: rowDen={rowDen.numel()}, "
                f"B_E rows={numRows}."
            )

        assert QoldE.shape[0] == numRows, \
            (
                f"QoldE row mismatch: QoldE rows={QoldE.shape[0]}, "
                f"B_E rows={numRows}."
            )

        rOld = QoldE.shape[1]
        out  = torch.zeros((rOld, numCoeff), device=self._kanBE.device)

        for st in range(0, numRows, rowChunkSize):
            en = min(st + rowChunkSize, numRows)

            BE_ch = self._kanBE[st:en, :] / rowDen[st:en].unsqueeze(-1).clamp_min(1e-12)
            Q_ch  = QoldE[st:en, :]

            out += Q_ch.T @ BE_ch

        return out

    def _whitenOldE(self) -> torch.Tensor:
        """
        Return whitened old-generator base TE response matrix with columns as old generators.
        """
        BSD = self._eqn.jetSpace.BSD
        P   = self._eqn.jetSpace.numInd
        F   = BSD + BSD * P

        Yold = self._kanYoldERaw # (G-1, A, F), raw/detached
        Gm1, numAnch, _ = Yold.shape

        YoldW = self._baseBlkNrmEMA.whitenVec(
            Yold.reshape(-1, F),
            mode="off",
            updateStream=None,
            scaleOverrides=self._liScales,
        ).view(Gm1, numAnch, F)

        return YoldW[..., :BSD].permute(1, 2, 0).reshape(-1, Gm1).contiguous()

    def _buildAllowedBasisE(self):
        """
        Build the metric-dependent allowed basis T = orth(N_int N_E).

        N_int is the fixed additive-free representative basis constructed from
        N_F.  If G==1 there is no old-generator span, hence T=N_int.
        """
        if self._kanNInt is None:
            raise RuntimeError("The additive-free basis N_int has not been built yet.")

        if self._G < 2:
            self._kanNE    = None
            self._kanT     = self._kanNInt
            self._kanRankE = 0
            self._kanDimNE = int(self._kanNInt.shape[1])
            self._kanDimT  = int(self._kanT.shape[1])
            return

        if self._kanBE is None or self._kanYoldERaw is None:
            raise RuntimeError("Raw E-side response data has not been built yet.")
        if self._liScales is None:
            raise RuntimeError("LI scales are not available yet; cannot build N_E.")

        YoldE = self._whitenOldE() # (A*BSD, G-1)
        QoldE, _, rankOld = SymOptimKANDict._orthColumns(
            YoldE,
            relTol=self._kanNullRelTolE,
        )

        if rankOld < 1:
            warnings.warn(
                "Old-generator E-span has numerical rank zero under current LI metric. "
                "Proceeding as if there is no old E-span."
            )
            self._kanNE    = None
            self._kanT     = self._kanNInt
            self._kanRankE = 0
            self._kanDimNE = int(self._kanNInt.shape[1])
            self._kanDimT  = int(self._kanT.shape[1])
            return

        numAnch = self._liAnchorData["S_anch"].shape[0]
        QB_E    = self._leftMultiplyWhitenBE(QoldE, numAnch)
        C_E     = QB_E @ self._kanNInt # (rankOld, dimNInt)
        N_E, S_E, rankE = SymOptimKANDict._nullBasis(
            C_E,
            relTol=self._kanNullRelTolE
        )

        if N_E.shape[1] < 1:
            raise DiscoveryExhausted(
                "Novelty-restricted coefficient space has dimension zero. "
                f"Generator #{self._G} requires no initialization."
            )

        T           = self._kanNInt @ N_E
        T, _, rankT = SymOptimKANDict._orthColumns(
            T,
            relTol=self._kanNullRelTolE
        )

        if rankT < 1:
            raise DiscoveryExhausted("Novelty-restricted allowed basis has numerical rank zero.")

        self._kanNE    = N_E.detach()
        self._kanRankE = rankE
        self._kanDimNE = int(N_E.shape[1])
        self._kanT     = T.detach()
        self._kanDimT  = int(T.shape[1])

    # ######################################################################
    # #################### Training step lifecycle hooks ###################
    # ######################################################################
    @torch.no_grad()
    def _projectCurrentCoeff(self) -> torch.Tensor:
        """
        Project current coefficients to Im(T).  Returns relative jump.
        """
        if self._kanT is None:
            return torch.tensor(float("nan"), device=self.device)

        a0 = self._currentCoeff().detach()
        a1 = self._kanT @ (self._kanT.T @ a0)

        den     = torch.maximum(a0.norm(p=2), a1.norm(p=2)).clamp_min(1e-12)
        relJump = (a1 - a0).norm(p=2) / den
        self._setCurrentCoeff(a1)

        self._kanProjCnt[1]     += 1
        self._kanProjRelJump[1] += relJump.detach()

        return relJump.detach()

    @torch.no_grad()
    def _renormalizeCurrentCoeffBySpeed(self):
        if self._kanBNorm is None:
            return

        a = self._currentCoeff().detach()

        # Keep inside allowed subspace first.
        if self._kanT is not None:
            a = self._kanT @ (self._kanT.T @ a)

        y   = self._kanBNorm @ a
        rms = torch.sqrt(y.pow(2).mean()).clamp_min(1e-12)

        target = self._kanSpeedTargetRMS  # e.g. 0.5 or 1.0
        scale  = target / rms

        # Optional safety clamp to avoid huge jumps in Adam dynamics.
        scale = scale.clamp(0.25, 4.0)

        self._setCurrentCoeff(scale * a)

    def _initStep(self, samples: torch.Tensor, *args, isOnlyExec=False, **kwargs):
        super()._initStep(samples, *args, isOnlyExec=isOnlyExec, **kwargs)

        # The parent class updates _liScales whenever this condition is true and
        # then resets _scUpdCDCnt to 1.  Therefore, the same condition after the
        # super call means the LI metric was just refreshed.
        if (
            self.optimMode == OptimMode.TRAINING and
            self._kanAnchorsReady and
            (self._scUpdCDCnt - 1) % self._scUpdCDPrd == 0 and 
            self._G > 1
        ):
            print(
                f"  +Updating KANDict allowed basis at epoch#{self.epoch}/"
                f"step#{self.trainStep + 1}...",
                flush=True,
            )
            # Rebuild the allowed basis using the newly refreshed LI metric.
            # Do not modify the current coefficient parameters here: the parent
            # _initStep has already constructed the autograd graph for this step.
            self._buildAllowedBasisE()
            print(
                f"\t-dim N_F / dim N_E / dim T: "
                f"{self._kanDimNF} / {self._kanDimNE} / {self._kanDimT}",
                flush=True,
            )
            print("-" * 50, flush=True)

    @torch.no_grad()
    def _projectCurrentGrad(self) -> torch.Tensor:
        """
        Project active coefficient gradients to Im(T), if gradients exist.
        """
        if self._kanT is None:
            return torch.tensor(float("nan"), device=self.device)

        params = [p for p in self._currentModule().parameters() if p.requires_grad]
        if len(params) < 1:
            return torch.tensor(float("nan"), device=self.device)

        grads   = []
        anyGrad = False
        for p in params:
            if p.grad is None:
                grads.append(torch.zeros_like(p).reshape(-1))
            else:
                anyGrad = True
                grads.append(p.grad.detach().reshape(-1))

        if not anyGrad:
            return torch.tensor(float("nan"), device=self.device)

        g0      = torch.cat(grads, dim=0)
        g1      = self._kanT @ (self._kanT.T @ g0)
        den     = torch.maximum(g0.norm(p=2), g1.norm(p=2)).clamp_min(1e-12)
        relJump = (g1 - g0).norm(p=2) / den

        offset = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                p.grad.copy_(g1[offset:offset+n].view_as(p))
            offset += n

        self._kanProjCnt[0]     += 1
        self._kanProjRelJump[0] += relJump.detach()

        return relJump.detach()

    def _beforeStepCallback(self, hookIdx: int, optimGrpName: str):
        # Ensure Adam receives only the tangent component in the allowed
        # coefficient subspace.
        if optimGrpName == SYM_OPTIM_GRP_COST and self._kanAnchorsReady:
            self._projectCurrentGrad()

        super()._beforeStepCallback(hookIdx, optimGrpName)

    def _afterStepCallback(self, hookIdx: int, optimGrpName: str):
        # Hard projection, after the optimizer step, removes numerical drift and
        # Adam-moment leakage outside Im(T).
        if optimGrpName == SYM_OPTIM_GRP_COST and self._kanAnchorsReady:
            self._projectCurrentCoeff()
            self._renormalizeCurrentCoeffBySpeed()
            self._currentModule().invalidateLastEval()

        super()._afterStepCallback(hookIdx, optimGrpName)

    # ######################################################################
    # ######################## Cost / diagnostic setup #####################
    # ######################################################################
    def _infSymDiag(self, samples: torch.Tensor, *args, **kwargs):
        # Reuse the parent diagnostic implementation but keep it out of the
        # optimization objective list.
        return self._infSymCost(samples, *args, **kwargs)

    def _linIndDiag(self, samples: torch.Tensor, *args, **kwargs):
        if self._G < 2:
            return None
        return self._linIndCost(samples, *args, **kwargs)

    def _speedSpikePenalty(self, speed: torch.Tensor):
        eps = 1e-12
        B   = speed.numel()

        k_tail = max(1, int(math.ceil(self._kanSpeedTailFrac * B)))  # e.g. 0.01
        tail   = torch.topk(speed, k=k_tail, largest=True).values.mean()

        # Detach median so the gradient suppresses the tail rather than inflating the median.
        med = speed.detach().median().clamp_min(eps)

        logRatio = torch.log(tail / med)
        logRho   = math.log(self._kanSpeedRhoMax)  # e.g. 30, 50, 100

        return torch.relu(logRatio - logRho).pow(2)

    @SymmetryOptimizer.splitSamples
    def _kanNTRCost(self, points: torch.Tensor, pointsBar: torch.Tensor):
        """
        Section IV regularized quadratic-exterior nontriviality loss.
        For this benchmark Q_v is used in place of E_v^(s-1); extending the
        characteristic is a separate planned implementation change.
        """
        if not self._kanAnchorsReady:
            raise RuntimeError(
                "SymOptimKANDict.generateAnchorDataset(...) must be called before training."
            )

        BSD    = self._eqn.jetSpace.BSD
        vRaw   = self._regGenRes[self._G - 1, ...]
        vRawOn = vRaw[:, :BSD]
        # Novelty is already enforced by the allowed coefficient subspace.
        blkNorm = self._blkNrmEMA.blkNorm(
            vRaw, 
            mode="on", 
            updateStream=None,
            scaleOverrides=self._infScales, 
            isDetach=False # Allow gradient-flow for 'cMin'
        )
        Q_v   = self._Qv(vRawOn, points)
        qNorm = Q_v.norm(p=2, dim=-1)
        vNorm = vRawOn.norm(p=2, dim=-1)
        ratio = qNorm / (blkNorm.detach() + 1e-12)

        # The continuation parameter is frozen during validation.
        progress = min(1.0, max(0.0, (self.epoch - 1) / max(1, self.numEpochs - 1)))
        gamma    = self._kanNTRGammaStart * (
            self._kanNTRGammaFinal / self._kanNTRGammaStart
        ) ** progress
        qTail   = ratio.quantile(self._kanNTRQuantile)
        ntrGate = torch.sigmoid(
            self._kanNTRGateSlope * (self._kanNTRGateFactor * self._tauNTR - qTail)
        )
        cNTR = 0.5 * gamma * torch.relu(self._tauNTR - ratio).square()
        cMin = 0.5 * gamma * torch.relu(
            self._tauMin - torch.sqrt(blkNorm.square().mean())
        ).square()
        cSpike   = self._speedSpikePenalty(vNorm)
        gatedNTR = ntrGate * cNTR.mean()
        loss     = self._kanNormMinW * cMin + self._kanNTRWeight * gatedNTR + self._kanSpeedSpikeW * cSpike

        # Reuse the parent NTR bookkeeping fields so endEpoch diagnostics remain
        # familiar and comparable to older runs.
        with torch.no_grad():
            self._logNTRDiagnostics(
                qNorm.detach(),
                vNorm.detach(),
                ntrGate.detach(),
                ratio.detach(),
                cMin.detach().expand_as(ratio),
                torch.zeros_like(ratio),
                (ntrGate * cNTR).detach(),
            )

            self._kanNTRLossStats += torch.stack([
                gatedNTR.detach(),
                cMin.detach(),
                cSpike.detach(),
                loss.new_tensor(gamma),
                loss.detach()
            ])
            self._kanNTRLossCnt += 1

        return loss

    # ######################################################################
    # ############################ End-of-epoch ############################
    # ######################################################################
    @Optimizer.assertTraining
    def endEpoch(self, logFile: TextIOBase = None):
        if self._kanNTRLossCnt.item() > 0:
            print("=" * 50)
            print("KANDict Nullspace Optimizer")
            print("=" * 50)

            avgLoss = self._kanNTRLossStats / self._kanNTRLossCnt.to(self._kanNTRLossStats.dtype)
            msg  = "  +Subspace stats:\n"
            msg += "\t-rank(L_F) / dim N_F / dim N_add / dim N_int / dim N_E / dim T: "
            msg += (
                f"{self._kanRankF} / {self._kanDimNF} / {self._kanDimNAdd} / "
                f"{self._kanDimNInt} / {self._kanDimNE} / {self._kanDimT}\n"
            )
            msg += (
                "\t-rank(C_nonadd N_F) / char-ranks[full,add,int]: "
                f"{self._kanRankA} / "
                f"[{self._kanRankQFull}, {self._kanRankQAdd}, {self._kanRankQInt}]\n"
            )
            msg += (
                "\t-initial rank(C_Q T) / dim ker(C_Q T) / dim T: "
                f"{self._kanRankQT} / {self._kanDimKerQT} / {self._kanDimT}\n"
            )
            msg += "  +Projection stats:\n"
            msg += f"\t-[gradProjCnt, coeffProjCnt]: {self._kanProjCnt}\n"

            gradCnt     = self._kanProjCnt[0].to(self._kanProjRelJump.dtype).clamp_min(1)
            coeffCnt    = self._kanProjCnt[1].to(self._kanProjRelJump.dtype).clamp_min(1)
            aCur        = self._currentCoeff().detach()
            coeffRMSCur = aCur.norm(p=2) / (aCur.numel() ** 0.5)

            msg += "\t-[avgGradRelJump, avgCoeffRelJump]: "
            msg += f"{torch.stack([self._kanProjRelJump[0] / gradCnt, self._kanProjRelJump[1] / coeffCnt])}\n"
            msg += "  +NTR objective stats:\n"
            msg += f"\t-[gatedNTR, cMin, speedSpike, gamma, total]: {avgLoss}\n"
            msg += (
                f"\t-current ||a||: {aCur.norm(p=2).item():.4e}\n"
                f"\t-current coeff RMS: {coeffRMSCur.item():.4e}"
            )
            print(msg)
            print("-" * 50, flush=True)

        # Measure the quality of speed ||v|| on on-shell anchor samples
        v          = self._currentModule()
        speedStats = v.responseSpeedStats(
            self._infAnchorData['S_anch'], 
            evalOrder=0, 
            isDetach=True
        )

        msg  = f"\t-rms: {speedStats['rms']}\n"
        msg += f"\t-q50: {speedStats['q50']}\n"
        msg += f"\t-q95: {speedStats['q95']}\n"
        msg += f"\t-max: {speedStats['max']}\n"
        msg += f"\t-q99_over_q50: {speedStats['q99_over_q50']}\n"
        msg += f"\t-max_over_q50: {speedStats['max_over_q50']}\n"
        msg += f"\t-finite_fraction: {speedStats['finite_fraction']}"

        print("=" * 50)
        print("Speed Stats")
        print("=" * 50)
        print(msg)
        print("-" * 50, flush=True)

        # Reset logging variables for the next epoch
        self._kanProjCnt.fill_(0)
        self._kanProjRelJump.fill_(0.)
        self._kanNTRLossStats.fill_(0.)
        self._kanNTRLossCnt.fill_(0)

        super().endEpoch(logFile=logFile)

    # ######################################################################
    # ########### torch-style state saving/restoring utilities #############
    # ######################################################################
    def _extra_state_dict(self) -> dict:
        return super()._extra_state_dict()

    def _load_extra_state_dict(self, state: dict, strict: bool=True) -> None:
        super()._load_extra_state_dict(state, strict=strict)

    # ######################################################################
    # ############################ Properties ##############################
    # ######################################################################
    @property
    def kanT(self):
        return self._kanT

    @property
    def kanNF(self):
        return self._kanNF

    @property
    def kanNAdd(self):
        return self._kanNAdd

    @property
    def kanNInt(self):
        return self._kanNInt

    @property
    def kanNE(self):
        return self._kanNE

    @property
    def kanDimNAdd(self):
        return self._kanDimNAdd

    @property
    def kanDimNInt(self):
        return self._kanDimNInt

    @property
    def kanRankA(self):
        return self._kanRankA

    @property
    def kanRankQT(self):
        return self._kanRankQT

    @property
    def kanDimKerQT(self):
        return self._kanDimKerQT

    @property
    def kanDimT(self):
        return self._kanDimT

    @property
    def kanSpeedRhoMax(self):
        return self._kanSpeedRhoMax

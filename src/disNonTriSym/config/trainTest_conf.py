"""
@file traintTest_conf.py
@brief Config options that belong to the training/testing-models-management.

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@section dependencies Dependencies
- Python 3.12+
- dataclasses
- typing
"""
import enum
from dataclasses import dataclass, field
from typing import List
import torch


class TrainMode(enum.Enum):
    SYMGEN_TRAIN      = 'symGenTrain'
    CUST_SYMGEN_TRAIN = 'custSymGenTrain'

class TestMode(enum.Enum):
    QUAL_TEST = 'qualTest'

# To avoid TypeError: non-default argument '...' follows default argument
@dataclass(kw_only=True)
class TrainTestConf:
    trainTest_rspStartGridSize: int = field(
        default  = 4,
        metadata = {
            "help": 'RSP starting core-grid interval count; refinement doubles it'
        }
    )
    trainTest_rspNumLevels: int = field(
        default  = 3,
        metadata = {
            "help": 'RSP levels (at least 3), including nominal and finer dictionaries'
        }
    )
    trainTest_rspRowChunkSize: int = field(
        default=128,
        metadata={
            "help": (
                "VJP/response-row chunk size used when constructing generator "
                "responses for the RSP test"
            )
        }
    )
    trainTest_gradClipStart: float = field(
        default  = 0.5,
        metadata = {
            "help": 'Initial generator-dependent discovery gradient clipping norm'
        }
    )
    trainTest_gradClipIncrement: float = field(
        default  = 0.01,
        metadata = {
            "help": 'Gradient clipping norm increment per previously retained generator'
        }
    )
    trainTest_gradClipMax: float = field(
        default  = 0.75,
        metadata = {
            "help": 'Maximum generator-dependent discovery gradient clipping norm'
        }
    )
    trainTest_adamBetas: List[float] = field(
        default_factory = lambda: (0.90, 0.99),
        metadata = {
            "help": 'Adam-family momentum betas; canonicalized to a float tuple at optimizer construction'
        }
    )
    trainTest_weightDecay: float = field(
        default  = 0.0,
        metadata = {
            "help": 'Explicit Adam-family weight decay; does not affect SGD'
        }
    )
    trainTest_kanNTRWeight: float = field(
        default  = 1.0,
        metadata = {
            "help": 'Weight of the gated KANDict nontriviality objective'
        }
    )
    trainTest_kanMinNormWeight: float = field(
        default  = 1.0,
        metadata = {
            "help": 'Independent weight of the KANDict minimum block-norm penalty'
        }
    )
    trainTest_kanNTRGateSlope: float = field(
        default  = 50.0,
        metadata = {
            "help": 'Slope of the active KANDict NTR sigmoid gate'
        }
    )
    trainTest_kanNTRGateFactor: float = field(
        default  = 5.0,
        metadata = {
            "help": 'Multiplier of the NTR ratio threshold in the active sigmoid gate'
        }
    )
    trainTest_kanInitVisibleRMS: float = field(
        default  = 5.0e-2,
        metadata = {
            "help": 'Off-shell RMS target for recovery candidates; distinct from post-step speed normalization'
        }
    )
    trainTest_symCheckpointImproveFactor: float = field(
        default  = 0.98,
        metadata = {
            "help": 'Strict multiplicative symmetry RMS improvement factor for admissible best checkpoints'
        }
    )
    trainTest_ntrCheckpointImproveFactor: float = field(
        default  = 1.02,
        metadata = {
            "help": 'Strict multiplicative NTR tail improvement factor for admissible best checkpoints'
        }
    )
    trainTest_randomSeed: int = field(
        default  = 1975,
        metadata = {
            "help": 'Seed used at the existing training/testing initialization stage; checkpoint RNG restoration takes precedence'
        }
    )
    trainTest_liAnchorSamples: int = field(
        default  = 10000,
        metadata = {
            "help": 'Number of off-shell linear-independence anchors for discovery'
        }
    )
    trainTest_infAnchorSamples: int = field(
        default  = 2000,
        metadata = {
            "help": 'Number of infinitesimal-symmetry anchors and first-generator visibility anchors'
        }
    )
    trainTest_epochIncrementPerGenerator: int = field(
        default  = 20,
        metadata = {
            "help": 'Additional discovery epochs per previously retained generator'
        }
    )
    trainTest_kanMinBlockRMS: float = field(
        default  = 5.0e-3,
        metadata = {
            "help": 'Minimum block-RMS target in the active KANDict norm penalty'
        }
    )
    trainTest_kanNTRRatioThreshold: float = field(
        default  = 2.0e-3,
        metadata = {
            "help": 'Characteristic/block-norm ratio threshold shared by active KANDict loss, gating and discovery acceptance; distinct from legacy trainTest_tol_ntr'
        }
    )
    trainTest_kanNTRQuantile: float = field(
        default  = 0.05,
        metadata = {
            "help": 'Lower NTR ratio quantile used by KANDict gating and validation acceptance'
        }
    )
    trainTest_kanGammaStart: float = field(
        default  = 100.0,
        metadata = {
            "help": 'Initial epoch-continuation penalty for KANDict NTR and minimum norm'
        }
    )
    trainTest_kanGammaFinal: float = field(
        default  = 10000.0,
        metadata = {
            "help": 'Final epoch-continuation penalty for KANDict NTR and minimum norm'
        }
    )
    trainTest_kanSpeedTargetRMS: float = field(
        default  = 0.1,
        metadata = {
            "help": 'Off-shell RMS speed target for post-step coefficient renormalization'
        }
    )
    trainTest_kanSpeedTailFraction: float = field(
        default  = 1.0e-2,
        metadata = {
            "help": 'Upper-tail fraction in the KANDict speed spike penalty'
        }
    )
    trainTest_kanSpeedRhoMax: float = field(
        default  = 50.0,
        metadata = {
            "help": 'Shared speed q99/q50 bound for recovery and acceptance, and spike penalty scale'
        }
    )
    trainTest_kanSpeedSpikeWeight: float = field(
        default  = 1.0e-2,
        metadata = {
            "help": 'KANDict speed spike penalty weight'
        }
    )
    trainTest_kanInitMaxTries: int = field(
        default  = 128,
        metadata = {
            "help": 'Maximum allowed-subspace recovery candidate draws'
        }
    )
    trainTest_symRawRMSAcceptance: float = field(
        default  = 2.0e-8,
        metadata = {
            "help": 'Strict upper bound on full-validation raw symmetry residual RMS'
        }
    )
    trainTest_kanRowChunkSize: int = field(
        default=512,
        metadata={
            "help": (
                "VJP/response-row chunk size used when constructing generator "
                "responses for sequential discovery"
            )
        }
    )
    # ###################### #
    # Training/Test-specific #
    # ###################### #
    trainTest_trainMode: str = field(
        default  = "symGenTrain", 
        metadata = {
            "help": (
                "TrainMode to be executed. See 'TrainMode' enum class for further details "
                "in module 'trainTest_conf'"
            )
        }
    )
    trainTest_testMode: str = field(
        default  = "qualTest", 
        metadata = {
            "help": (
                "TestMode to be executed. See 'TestMode' enum class for further details "
                "in module 'trainTest_conf'"
            )
        }
    )
    trainTest_saveDir: str = field(
        default  = "results", 
        metadata = {
            "help": (
                f'Folder into which training and testing modules save log files, '
                f'configuration options, and book-keeping files'
            )
        }
    )
    trainTest_configFile: str = field(
        default  = "config.json", 
        metadata = {
            "help": 'Json file to save the config of training or testing module'
        }
    )
    trainTest_logFile: str = field(
        default  = "training.log", 
        metadata = {
            "help": 'Log file to save the output of training or testing module'
        }
    )
    trainTest_bkFile: str = field(
        default  = "bookKeeping.pth", 
        metadata = {
            "help": (
                'File to record the data saved into global BookKeeping instance.'
                'Discovery of '
            )
        }
    )
    trainTest_dEpoches: int = field(
        default  = 100,
        metadata = {
            "help": 'Number of epoches to execute the training loop for symmetry-discovery'
        }
    )
    trainTest_tolDHalt: float = field(
        default  = 1e-5,
        metadata = {
            "help": 'Tolerance value to stop the training of "symmetry-discovery"'
        }
    )
    trainTest_logStep: int = field(
        default  = 10,
        metadata = {
            "help": (
                f'The results are output every this many number of training steps '
                f'in any training loop'
            )
        }
    )
    trainTest_valLogStep: int = field(
        default  = 10,
        metadata = {
            "help": (
                f'The results are output every this many number of validation steps '
                f'in any validation loop'
            )
        }
    )
    trainTest_validStep: int = field(
        default  = 10,
        metadata = {
            "help": 'The validation will be run every this many number of epoches'
        }
    )

    # ########################## #
    # Checkpoint-related options #
    # ########################## #
    trainTest_checkPntDir:str = field(
        default  = "checkpoints",
        metadata = {
            "help": (
                'The location where check point files will be stored.'
            )
        }
    )
    trainTest_checkPntList:List[int] = field(
        default_factory = list, # Empty-list
        metadata        = {
            "help": (
                'List of epoch indices, starting at 1, to save checkpoints. '
                'If empty, then no checkpoint is stored.'
            )
        }
    )
    trainTest_checkPntGenList:List[int] = field(
        default_factory = list, # Empty-list
        metadata        = {
            "help": (
                'List of generator indices, starting at 1, to save checkpoints for. '
                'If empty, then checkpoints are saved for all generators at specified '
                'trainTest_checkPntList epochs.'
            )
        }
    )
    trainTest_checkPntRestore: str = field(
        default  = "", 
        metadata = {
            "help": 'Folder from which the checkpnt will be restored.'
        }
    )

    # ######################### #
    # Optimizer-related options #
    # ######################### #
    trainTest_optims: List[str] = field(
        default_factory = lambda: ["Adam"], 
        metadata        = {
            "help": (
                f'Type of the optimizers. "Adam", "Adamax", and "AdamW" are supported. '
                f'See "optimizers" in "optimizer.py" module'
            )
        }
    )
    trainTest_learningRate: List[float] = field(
        default_factory = lambda: [1e-5], 
        metadata        = {
            "help": 'Learning rates for costs and constraints, in order, used by the "optimizer".'
        }
    )
    trainTest_hasScheduler: List[bool] = field(
        default_factory = lambda: [True], 
        metadata        = {
            "help": 'Flag indicating whether to associate "optimizer" with a learning rate scheduler'
        }
    )
    trainTest_pctStart: List[float] = field(
        default_factory  = lambda: [0.2],
        metadata         = {
            "help": 'The percent of training time is increasing LR, the rest is decreasing'
        }
    )
    trainTest_divFactor: List[float] = field(
        default_factory  = lambda: [10.0],
        metadata         = {
            "help": 'Initial LR is max_lr / trainTest_divFactor'
        }
    )
    trainTest_finalDivFactor: List[float] = field(
        default_factory  = lambda: [100.0],
        metadata         = {
            "help": 'Final LR is max_lr / trainTest_finalDivFactor'
        }
    )
    trainTest_isScalingOn: List[bool] = field(
        default_factory = lambda: [True],
        metadata        = {
            "help": 'Flag indicating whether scaling the cost and constraints scheme is activated'
        }
    )
    trainTest_schVerbose: bool = field(
        default  = True, 
        metadata = {
            "help": 'Flag indicating whether the learning rate scheduler prints log'
        }
    )
    trainTest_initT: float = field(
        default  = 5.0,
        metadata = {
            "help": 'Initial value of the scaling parameter "t" as mentioned in "Log Barrier Constrained CNNs" article'
        }
    )
    trainTest_smoothing: float = field(
        default  = 0.9,
        metadata = {
            "help": 'Used to scale the old running means for determining the scaling factors of costs and constraints'
        }
    )
    trainTest_isSimpleBenchmarkOn: bool = field(
        default  = False, 
        metadata = {
            "help": 'Flag indicating whether scaling the cost and constraints scheme is activated'
        }
    )
    # ############################### #
    # SymGenOptimizer-related options #
    # ############################### #
    trainTest_tol_ntr: float = field(
        default  = 0.02,
        metadata = {
            "help": 'Tolerance value for non-trivial symmetry generator constraint'
        }
    )
    trainTest_tol_ind: float = field(
        default  = 0.84,
        metadata = {
            "help": 'Tolerance value for linear-independence constraint'
        }
    )
    trainTest_tol_dep: float = field(
        default  = 1e-3,
        metadata = {
            "help": 'Tolerance value for avoiding-solution-dependent-symmetry-generator constraint'
        }
    )
    trainTest_eps_dep: float = field(
        default  = 1e-6,
        metadata = {
            "help": (
                f'Tolerance value for avoiding zero-division within '
                f'avoiding-solution-dependent-symmetry-generator constraint.'
            )
        }
    )
    # ########################## #
    # CustOnePar-related options #
    # ########################## #
    trainTest_custSymGen_tolHalt: float = field(
        default  = 1e-5,
        metadata = {
            "help": 'Tolerance value to stop the training of "custom symmetry generator"'
        }
    )
    trainTest_custSymGen_epochs: int = field(
        default  = 100,
        metadata = {
            "help": 'Number of epochs to execute the training loop for custom symmetry generator'
        }
    )
    trainTest_custSymGen_fitOriginal: bool = field(
        default  = True, 
        metadata = {
            "help": (
                'Whether on-shell samples are used to train the custom symmetry generator. '
                'Note: both "trainTest_custSymGen_fitOriginal" and "trainTest_custSymGen_fitPerturbed" '
                'cannot be set to "False".'
            )
        }
    )
    trainTest_custSymGen_fitPerturbed: bool = field(
        default  = True, 
        metadata = {
            "help": (
                'Whether off-shell samples are used to train the custom symmetry generator. '
                'Note: both "trainTest_custSymGen_fitOriginal" and "trainTest_custSymGen_fitPerturbed" '
                'cannot be set to "False".'
            )
        }
    )
    trainTest_custSymGen_eps: float = field(
        default  = 1.0e-12,
        metadata = {
            "help": 'Used to clamp small values for numerical stability.'
        }
    )
    trainTest_custSymGen_lstsqRCond: float = field(
        default  = None, 
        metadata = {
            "help": (
                'Optional rcond forwarded to "torch.linalg.lstsq" used to solve the linear system '
                'for the coefficients of custom symmetry generator.'
            )
        }
    )
    trainTest_custSymGen_svdRelTol: float = field(
        default  = 1.0e-10, 
        metadata = {
            "help": (
                'Relative singular-value tolerance used only for rank and condition-number '
                'diagnostics.'
            )
        }
    )
    trainTest_custSymGen_ridge: float = field(
        default  = 0., 
        metadata = {
            "help": (
                'Optional Tikhonov ridge strength for solveLeastSquares.  If zero '
                'an ordinary least-squares solve is used.'
            )
        }
    )
    trainTest_custSymGen_forceCPU: bool = field(
        default  = False, 
        metadata = {
            "help": (
                'Whether to solve the least square problem for global-constant coefficients '
                'of custom symmetry generator on the cpu.'
            )
        }
    )
    trainTest_custSymGen_checkPntRestore: str = field(
        default  = "", 
        metadata = {
            "help": (
                'Folder from which the checkpnt for custom symmetry  generator will be restored.'
            )
        }
    )
    # ####################### #
    # Testing-related options #
    # ####################### #
    # Group-action
    trainTest_grpAct_numApp: int = field(
        default  = 1,
        metadata = {
            "help": 'Number of times the group action is applied to a solution'
        }
    )
    trainTest_grpAct_activeGrps: List[int] = field(
        default_factory = lambda: [0],
        metadata        = {
            "help": 'Active group indices to formulate normal coordinate map'
        }
    )
    trainTest_grpAct_eps: float = field(
        default  = 1e-3,
        metadata = {
            "help": 'epsilon parameter to construct the exponential map'
        }
    )
    trainTest_grpAct_expOrder: int = field(
        default  = 2, 
        metadata = {
            "help": 'Expansion order of exponential map.'
        }
    )

    # Lie-bracket closure
    trainTest_bracketRankRelTol: float = field(
        default  = max(100.0 * torch.finfo(torch.double).eps, 1.0e-12), 
        metadata = {
            "help": 'Relative tolerance to cut-off eigen values of the Gram matrix'
        }
    )
    trainTest_bracketRidgeRel: float = field(
        default  = max(100.0 * torch.finfo(torch.double).eps, 1.0e-12), 
        metadata = {
            "help": 'Parameter of the ridge-regularization for global-coefficient fitting'
        }
    )
    trainTest_bracketZeroRelTol: float = field(
        default  = 1e-10,
        metadata = {
            "help": (
                'Relative tolerance to measure the significance of each Lie-bracket pair '
                'w.r.t. overall energy of generators'
            )
        }
    )
    trainTest_bracketCoeffPrintTol: float = field(
        default  = 1e-10,
        metadata = {
            "help": 'Threshold to cut-off insignificant coefficients of the Lie-bracket closure'
        }
    )
    # ############################ #
    # Distribution-related options #
    # ############################ #
    dist_backend: str = field(
        default  = "nccl", 
        metadata = {
            "help": 'Backend used to execute the module in a distributed environment'
        }
    )
    dist_worldSize: int = field(
        default  = 1, 
        metadata = {
            "help": 'Number of processes to spawn in the distributed environment'
        }
    )
    dist_masterAddress: str = field(
        default  = "127.0.0.1", 
        metadata = {
            "help": 'IP address for the master process to communicate.'
        }
    )
    dist_masterPort: str = field(
        default  = '8080', 
        metadata = {
            "help": 'Port for master process to bind to'
        }
    )

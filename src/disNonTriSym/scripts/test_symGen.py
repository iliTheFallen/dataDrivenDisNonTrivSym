"""
Post-recovery tests for discovered symmetry generators.

The testing entry point is intentionally organized around two levels of
dispatch:

    TestMode.QUAL_TEST
        -> one or more registered quality tests.

Only Lie-bracket closure is implemented at present.  Additional post-recovery
tests can be added to ``QUAL_TEST_REGISTRY`` without duplicating dataset,
equation, checkpoint, logging, or model setup.

1-) Lie-bracket closure is evaluated as a global finite-dimensional statement.
For every recovered pair (v_i, v_j), one constant coefficient vector is fitted
on off-shell training samples,

    [v_i, v_j] ~= sum_k c_ij^k v_k,

and the same coefficients are evaluated on disjoint off-shell validation
samples.  Point-dependent fits are deliberately excluded because they would
not test closure of a finite-dimensional Lie algebra over R.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import enum
from io import TextIOBase
import os
from typing import Callable, Dict, Iterable, Mapping, Sequence, Tuple

import torch
from torch.utils.data import DataLoader
import torch.multiprocessing as mp
import torch.distributed as dist

from disNonTriSym.config.config_mgr import ConfigMgr
from disNonTriSym.config.data_conf import DataConf
from disNonTriSym.config.eqn_conf import EqnConf
from disNonTriSym.config.model_conf import ModelConf, ModelMode
from disNonTriSym.config.trainTest_conf import TrainTestConf, TestMode
from disNonTriSym.data import data_utils as du
from disNonTriSym.data.base_dataset import BaseDataset
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.eqn.eqn_mapping import EQN_MAPPING
from disNonTriSym.model.generators import Generators
from disNonTriSym.trainTest.symGen_dataset import SymGenDataset
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.trainTest.trainer import Trainer
from disNonTriSym.trainTest import trainTest_utils as tu


# ---------------------------------------------------------------------------
# Common objects used across all test cases
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TestPaths:
    saveDir: str # Path to where bk-object & output-log are saved
    savedCheckDir: str # Path to where trained model is saved
    sampleFolder: str # Path to where sample dataset exists
    logFileName: str # File in which output-log is saved
    bkFileName: str # File in which the 'BookKeeping' object for the current test-mode is saved


@dataclass(frozen=True)
class TestData:
    """Separate datasets are required for fitting and held-out validation."""
    fitLoader: DataLoader
    validLoader: DataLoader


@dataclass
class TestContext:
    args: object
    device: torch.device
    eqn: Equation
    data: TestData
    model: Generators
    logFile: TextIOBase
    bookKeeping: BookKeeping


# ---------------------------------------------------------------------------
# Shared setup
# ---------------------------------------------------------------------------
def setupPaths(args) -> TestPaths:
    """Resolve all paths used by every test mode."""

    saveDir       = os.path.join(args.mainDir, args.trainTest_saveDir)
    savedCheckDir = os.path.join(args.mainDir, args.trainTest_checkPntDir)
    sampleFolder  = os.path.join(args.mainDir, args.data_sampleFolder)

    os.makedirs(saveDir, exist_ok=True) # Ensure that the output folder exists

    return TestPaths(
        saveDir=saveDir,
        savedCheckDir=savedCheckDir,
        sampleFolder=sampleFolder,
        logFileName=os.path.join(saveDir, args.trainTest_logFile),
        bkFileName=os.path.join(saveDir, args.trainTest_bkFile)
    )

def setupLogAndBookKeeping(paths: TestPaths) -> Tuple[TextIOBase, BookKeeping]:
    """Create the common log and result container."""

    return open(paths.logFileName, "w"), BookKeeping()


def setupEquation(args) -> Equation:
    """Construct the singleton equation object used by datasets and tests."""

    return EQN_MAPPING[args.eqn_eqnName](args)

def createDataset(args, eqn: Equation, sampleFolder: str, fileName: str) -> SymGenDataset:
    """Create one unpadded symmetry-generator dataset."""

    if not fileName:
        raise ValueError("A non-empty dataset filename is required")

    return SymGenDataset(
        eqn=eqn,
        accTol=args.data_accTol,
        sampleFolder=sampleFolder,
        fileName=fileName,
        isPadForDistSmplr=False
    )

def createDataLoader(args, dataset: SymGenDataset) -> DataLoader:
    """Create a deterministic loader; every accepted sample is evaluated."""

    _, loader = BaseDataset.createDataLoader(
        dataset,
        args.data_batchSize,
        shuffle=False,
        dropLast=False
    )
    return loader

def setupData(args, eqn: Equation, paths: TestPaths) -> TestData:
    """
    Load datasets. Some test-cases may require distinct fitting and validation datasets; e.g. 
    'qualTest/lieBracketClosure'. If a single test dataset is sufficient, then set and use  
    only 'fitDataset' instance.
    """

    fitDataset = createDataset(args, eqn, paths.sampleFolder, args.data_fileName)
    if args.data_validFileName:
        validDataset = createDataset(args, eqn, paths.sampleFolder, args.data_validFileName)
    else:
        validDataset = None

    return TestData(
        fitLoader=createDataLoader(args, fitDataset),
        validLoader=createDataLoader(args, validDataset),
    )

def resolveModelFile(args, paths: TestPaths) -> str:
    """Resolve either a standalone saved model or a trainer checkpoint model."""

    savedModelFile = os.path.join(
        paths.savedCheckDir, 
        args.trainTest_checkPntRestore, 
        "model.pth"
    )

    if os.path.isfile(savedModelFile):
        return savedModelFile

    raise FileNotFoundError(
        f"Could not locate the file {savedModelFile}! Check if 'trainTest_checkPntRestore' "
        f"and 'trainTest_checkPntDir' config options are set correctly."
    )

def loadRecoveredModel(
    args,
    eqn: Equation,
    device: torch.device,
    paths: TestPaths
) -> Generators:
    """Construct the generator container and restore the requested generators."""

    numGens = int(args.model_savedNumGens)
    model   = SymGenTrainer.setupSymGenModel(
        args,
        eqn,
        device,
        numGens
    )
    regexp = Generators.symGenStateDictPattern(list(range(numGens)))
    model  = Trainer.loadModel(
        model,
        device,
        modelFile=resolveModelFile(args, paths),
        regexp=regexp,
        rank=0,
        worldSize=1
    )

    model.modelMode = ModelMode.TESTING # Puts model in 'eval' mode and freeze all params
    return model


# ###############################################################################
# ############################### Quality Testbed ###############################
# ###############################################################################


# #####################################################################
# ######################## Lie-Bracket Closure ########################
# #####################################################################
@dataclass
class NormalEquationStats:
    """Streaming sufficient statistics for all pairwise bracket fits."""
    gram: torch.Tensor
    cross: torch.Tensor
    bracketSquare: torch.Tensor
    numRows: int


@dataclass(frozen=True)
class BracketFit:
    coefficients: torch.Tensor  # (G, K), K=G*(G-1)/2
    fitAbsRMS: torch.Tensor      # (K,)
    fitRelError: torch.Tensor    # (K,)
    designRank: int
    designCondition: torch.Tensor
    ridge: torch.Tensor


@dataclass(frozen=True)
class BracketClosureResult:
    pairs: Tuple[Tuple[int, int], ...]
    structureConstants: torch.Tensor  # (G, G, G), antisymmetric in axes 0,1
    fit: BracketFit
    validAbsRMS: torch.Tensor          # (K,)
    validRelError: torch.Tensor        # (K,)
    validBracketRMS: torch.Tensor      # (K,)
    validZeroMask: torch.Tensor        # (K,)
    generatorRMS: torch.Tensor
    zeroThreshold: torch.Tensor

# BookKeeping keys.  Pairwise vectors use the lexicographic ordering returned
# by "generatorPairs" below; square tensors use generator indices on both axes.
QUAL_BRACKET_PAIR_INDICES       = "_qualBracketPairIndices"
QUAL_BRACKET_STRUCTURE_CONST    = "_qualBracketStructureConstants"
QUAL_BRACKET_FIT_ABS_RMS        = "_qualBracketFitAbsRMS"
QUAL_BRACKET_FIT_REL_ERR        = "_qualBracketFitRelError"
QUAL_BRACKET_VALID_ABS_RMS      = "_qualBracketValidAbsRMS"
QUAL_BRACKET_VALID_REL_ERR      = "_qualBracketValidRelError"
QUAL_BRACKET_VALID_BRACKET_RMS  = "_qualBracketValidBracketRMS"
QUAL_BRACKET_VALID_ZERO_MASK    = "_qualBracketValidZeroMask"
QUAL_BRACKET_GENERATOR_RMS      = "_qualBracketGeneratorRMS"
QUAL_BRACKET_ZERO_THRESHOLD     = "_qualBracketZeroThreshold"
QUAL_BRACKET_DESIGN_RANK        = "_qualBracketDesignRank"
QUAL_BRACKET_DESIGN_CONDITION   = "_qualBracketDesignCondition"
QUAL_BRACKET_RIDGE              = "_qualBracketRidge"

# ---------------------------------------------------------------------------
# Dataset/model evaluation shared by bracket fitting and validation
# ---------------------------------------------------------------------------
def extractOffShellBasePoints(
    batch: torch.Tensor,
    eqn: Equation,
    device: torch.device
) -> torch.Tensor:
    """
    Extract off-shell base-space points from the paired symmetry dataset.

    Lie-algebra closure is a statement about point fields on E, not about their
    restriction to one solution graph.  The bracket is therefore evaluated at
    ``evalOrder=0`` on the perturbed/off-shell member of every data pair.
    """

    batch       = du.undoIdxDimension(batch)
    _, offShell = du.splitIntoOrig_Pert(
        batch,
        eqn.originalJS.D,
        hasIdxDim=False
    )
    BSD = eqn.jetSpace.BSD
    return (
        offShell[:, :BSD].to(device).detach().clone().requires_grad_(True)
    )

def generatorPairs(numGens: int) -> Tuple[Tuple[int, int], ...]:
    """Return the canonical lexicographic ordering of unordered pairs."""

    return tuple(
        (i, j)
        for i in range(numGens)
        for j in range(i + 1, numGens)
    )

def evaluateBracketBatch(
    model: Generators, 
    points: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate the recovered basis and every pairwise bracket on one batch.

    Returns
    -------
    design:
        Shape (B*BSD, G).  Each column is one recovered generator.
    brackets:
        Shape (B*BSD, K) with K=G*(G-1)/2 and pair ordering given by
        ``generatorPairs(G).
    """

    numGens = len(model)
    if not points.requires_grad:
        raise RuntimeError("Bracket evaluation points must have requires_grad=True.")

    with torch.enable_grad():
        # Generate every v_k only once.  bracket(...) can then reuse these
        # cached graphs for all pairs; forcing another evaluation inside every
        # bracket would be substantially more expensive.
        responses = model(
            points,
            evalOrder=0,
            isEnforceGen=True
        ).detach()  # (G, B, BSD)

        bracketGroups = []
        for i in range(numGens - 1):
            others = [model[j] for j in range(i + 1, numGens)]
            bracketGroups.append(
                model[i].bracket(
                    others,
                    points=points,
                    evalOrder=0,
                    isEnforceGen=False,
                )
            )  # (G-i-1, B, BSD)

        bracketValues = torch.cat(bracketGroups, dim=0) # (K, B, BSD), K = total # of brackets

    design   = responses.permute(1, 2, 0).contiguous().view(-1, numGens) # (B*BSD, G)
    brackets = (
        bracketValues.detach()
        .permute(1, 2, 0)
        .contiguous()
        .view(-1, bracketValues.shape[0])
    ) # (B*BSD, K)

    # VectorField caches can otherwise retain the higher-order autograd graph
    # created by bracket(...).
    model.invalidateLastEval()
    return design, brackets


def iterBracketBatches(
    loader: DataLoader,
    model: Generators,
    eqn: Equation,
    device: torch.device,
    logFile: TextIOBase,
    phase: str,
    logStep: int
) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    """Stream design/bracket matrices without materializing the full dataset."""

    numBatches = len(loader)
    for batchIndex, batch in enumerate(loader, start=1):
        points = extractOffShellBasePoints(batch, eqn, device) # (B, BSD)
        # Save 'evaluateBracketBatch's function state for the next call
        yield evaluateBracketBatch(model, points)

        if logStep > 0 and batchIndex % logStep == 0:
            tu.writeLog(
                logFile,
                f"  {phase}: batch [{batchIndex}/{numBatches}]",
            )


# ---------------------------------------------------------------------------
# Global bracket fit
# ---------------------------------------------------------------------------
def accumulateNormalEquationStats(
    stats: NormalEquationStats | None,
    design: torch.Tensor,
    brackets: torch.Tensor
) -> NormalEquationStats:
    """Accumulate sufficient statistics for every bracket simultaneously."""

    if design.ndim != 2 or brackets.ndim != 2:
        raise ValueError("design and brackets must both be rank-2 tensors.")
    if design.shape[0] != brackets.shape[0]:
        raise ValueError(
            "design/bracket row mismatch: "
            f"{design.shape[0]} != {brackets.shape[0]}."
        )

    if stats is None:
        stats = NormalEquationStats(
            gram=design.new_zeros((design.shape[1], design.shape[1])),
            cross=design.new_zeros((design.shape[1], brackets.shape[1])),
            bracketSquare=design.new_zeros((brackets.shape[1],)),
            numRows=0
        )

    stats.gram          += design.T @ design
    stats.cross         += design.T @ brackets
    stats.bracketSquare += brackets.square().sum(dim=0)
    stats.numRows       += int(design.shape[0])
    return stats

def fitGlobalStructureCoefficients(stats: NormalEquationStats, args) -> BracketFit:
    """Solve all global constant-coefficient bracket fits from streaming stats."""

    if stats.numRows < 1:
        raise RuntimeError("The bracket fitting dataset is empty.")

    numGens   = stats.gram.shape[0]
    dtypeInfo = torch.finfo(stats.gram.dtype)
    tiny      = dtypeInfo.tiny

    eigVals    = torch.linalg.eigvalsh(stats.gram)
    largest    = eigVals[-1].clamp_min(tiny)
    rankRelTol = args.trainTest_bracketRankRelTol
    positive   = eigVals > rankRelTol * largest
    designRank = int(positive.sum().item())
    if designRank < numGens:
        raise RuntimeError(
            "The sampled recovered-generator response matrix is rank deficient: "
            f"rank={designRank}, expected={numGens}.  Lie-algebra structure "
            "coefficients are therefore not identifiable in this basis."
        )

    smallest        = eigVals[positive].min().clamp_min(tiny)
    designCondition = torch.sqrt(largest / smallest)

    ridgeRel  = args.trainTest_bracketRidgeRel
    gramScale = stats.gram.diagonal().mean().clamp_min(tiny)
    ridge     = stats.gram.new_tensor(ridgeRel) * gramScale
    system    = stats.gram + ridge * torch.eye(
        numGens,
        device=stats.gram.device,
        dtype=stats.gram.dtype
    )
    coefficients = torch.linalg.solve(system, stats.cross)  # (G, K)

    fittedCross  = (coefficients * stats.cross).sum(dim=0)
    fittedSquare = (
        coefficients * (stats.gram @ coefficients)
    ).sum(dim=0)
    residualSquare = (
        stats.bracketSquare - 2.0 * fittedCross + fittedSquare
    ).clamp_min(0.0)

    fitAbsRMS   = torch.sqrt(residualSquare / float(stats.numRows))
    fitRelError = torch.sqrt(residualSquare / stats.bracketSquare.clamp_min(tiny))

    return BracketFit(
        coefficients=coefficients,
        fitAbsRMS=fitAbsRMS,
        fitRelError=fitRelError,
        designRank=designRank,
        designCondition=designCondition,
        ridge=ridge
    )

def fitBrackets(context: TestContext) -> Tuple[BracketFit, Tuple[Tuple[int, int], ...]]:
    """Fit global structure coefficients on the off-shell fitting dataset."""

    pairs   = generatorPairs(len(context.model))
    stats   = None
    logStep = int(getattr(context.args, "trainTest_logStep", 0))

    for design, brackets in iterBracketBatches(
        context.data.fitLoader,
        context.model,
        context.eqn,
        context.device,
        context.logFile,
        phase="Lie-bracket fit",
        logStep=logStep
    ):
        stats = accumulateNormalEquationStats(stats, design, brackets)

    if stats is None:
        raise RuntimeError("The bracket fitting dataset produced no batches.")
    return fitGlobalStructureCoefficients(stats, context.args), pairs


# ---------------------------------------------------------------------------
# Held-out closure evaluation and reporting
# ---------------------------------------------------------------------------
def evaluateHeldOutClosure(
    context: TestContext, 
    fit: BracketFit
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate fixed fitted coefficients on disjoint off-shell samples."""

    numPairs = fit.coefficients.shape[1]
    logStep  = int(getattr(context.args, "trainTest_logStep", 0))

    residualSquare  = fit.coefficients.new_zeros((numPairs,))
    bracketSquare   = fit.coefficients.new_zeros((numPairs,))
    generatorSquare = fit.coefficients.new_zeros(())
    numRows         = 0

    for design, brackets in iterBracketBatches(
        context.data.validLoader,
        context.model,
        context.eqn,
        context.device,
        context.logFile,
        phase="Lie-bracket validation",
        logStep=logStep
    ):
        residual         = brackets - design @ fit.coefficients
        residualSquare  += residual.square().sum(dim=0)
        bracketSquare   += brackets.square().sum(dim=0)
        generatorSquare += design.square().sum()
        numRows         += int(design.shape[0])

    if numRows < 1:
        raise RuntimeError("The Lie-bracket validation dataset is empty.")

    dtypeInfo    = torch.finfo(fit.coefficients.dtype)
    tiny         = dtypeInfo.tiny
    absRMS       = torch.sqrt(residualSquare / float(numRows))
    bracketRMS   = torch.sqrt(bracketSquare / float(numRows))
    relError     = torch.sqrt(residualSquare / bracketSquare.clamp_min(tiny))
    generatorRMS = torch.sqrt(generatorSquare / float(numRows * fit.coefficients.shape[0]))

    zeroRelTol    = context.args.trainTest_bracketZeroRelTol
    zeroThreshold = generatorRMS * zeroRelTol
    zeroMask      = bracketRMS <= zeroThreshold

    return absRMS, relError, bracketRMS, zeroMask, generatorRMS, zeroThreshold


def buildStructureTensor(
    coefficients: torch.Tensor,
    pairs: Sequence[Tuple[int, int]],
) -> torch.Tensor:
    """Expand fitted pair coefficients into antisymmetric C[i,j,k]."""

    numGens   = coefficients.shape[0]
    structure = coefficients.new_zeros((numGens, numGens, numGens))
    for pairIndex, (i, j) in enumerate(pairs):
        structure[i, j, :] = coefficients[:, pairIndex]
        structure[j, i, :] = -coefficients[:, pairIndex]
    return structure


def pairVectorToSymmetricMatrix(
    values: torch.Tensor,
    pairs: Sequence[Tuple[int, int]],
    numGens: int,
    diagonal: float = 0.0,
) -> torch.Tensor:
    """Convert a K-vector in pair order into a symmetric G-by-G matrix."""

    matrix = values.new_full((numGens, numGens), float("nan"))
    matrix.diagonal().fill_(diagonal)
    for pairIndex, (i, j) in enumerate(pairs):
        matrix[i, j] = values[pairIndex]
        matrix[j, i] = values[pairIndex]
    return matrix


def summarizeFinite(values: torch.Tensor) -> Tuple[float, float]:
    """Return median and maximum, or NaN when the selected set is empty."""

    if values.numel() < 1:
        return float("nan"), float("nan")
    return float(values.median().item()), float(values.max().item())


def logBracketClosure(context: TestContext, result: BracketClosureResult) -> None:
    """Write a manuscript-oriented pairwise closure report."""

    nonzeroRel          = result.validRelError[~result.validZeroMask]
    zeroAbs             = result.validAbsRMS[result.validZeroMask]
    relMedian, relMax   = summarizeFinite(nonzeroRel)
    zeroMedian, zeroMax = summarizeFinite(zeroAbs)
    coeffPrintTol       = context.args.trainTest_bracketCoeffPrintTol

    lines = [
        "*" * 72,
        "Lie-bracket closure accuracy",
        f"\t-generators              : {len(context.model)}",
        f"\t-unordered pairs         : {len(result.pairs)}",
        f"\t-fit batches             : {len(context.data.fitLoader)}",
        f"\t-validation batches      : {len(context.data.validLoader)}",
        f"\t-design rank             : {result.fit.designRank}",
        f"\t-design condition        : {result.fit.designCondition.item():.6e}",
        f"\t-fitted ridge            : {result.fit.ridge.item():.6e}",
        f"\t-generator RMS           : {result.generatorRMS.item():.6e}",
        f"\t-zero-bracket threshold  : {result.zeroThreshold.item():.6e}",
        f"\t-nonzero relative median : {relMedian:.6e}",
        f"\t-nonzero relative max    : {relMax:.6e}",
        f"\t-zero absolute-RMS median: {zeroMedian:.6e}",
        f"\t-zero absolute-RMS max   : {zeroMax:.6e}",
        "-" * 72
    ]

    for pairIndex, (i, j) in enumerate(result.pairs):
        isZero          = bool(result.validZeroMask[pairIndex].item())
        fitRelativeText = (
            "N/A (numerically zero bracket)"
            if isZero
            else f"{result.fit.fitRelError[pairIndex].item():.6e}"
        )
        validRelativeText = (
            "N/A (numerically zero bracket)"
            if isZero
            else f"{result.validRelError[pairIndex].item():.6e}"
        )
        coeff = result.fit.coefficients[:, pairIndex]
        visibleTerms = [
            f"c{k+1}={value.item():+.6e}"
            for k, value in enumerate(coeff)
            if abs(value.item()) > coeffPrintTol
        ]
        coefficientText = ", ".join(visibleTerms) if visibleTerms else "all below print tolerance"
        lines.extend([
            f"  [v_{i+1}, v_{j+1}]",
            f"\t-bracket RMS        : {result.validBracketRMS[pairIndex].item():.6e}",
            f"\t-fit absolute RMS   : {result.fit.fitAbsRMS[pairIndex].item():.6e}",
            f"\t-fit relative error : {fitRelativeText}",
            f"\t-valid absolute RMS : {result.validAbsRMS[pairIndex].item():.6e}",
            f"\t-valid relative err : {validRelativeText}",
            f"\t-fitted coefficients: {coefficientText}"
        ])

    lines.append("*" * 72)
    tu.writeLog(context.logFile, "\n".join(lines))


def recordBracketClosure(context: TestContext, result: BracketClosureResult) -> None:
    """
    Store full tensors needed for tables, heatmaps, and later analysis.

    Relative-error diagonals are NaN because [v_i,v_i]=0 gives an undefined
    0/0 ratio.  The corresponding zero-bracket-mask diagonal is therefore True.
    """

    numGens     = len(context.model)
    pairIndices = torch.tensor(result.pairs, dtype=torch.long)

    validRelForMatrix = result.validRelError.clone()
    validRelForMatrix[result.validZeroMask] = float("nan")
    fitRelForMatrix = result.fit.fitRelError.clone()
    fitRelForMatrix[result.validZeroMask] = float("nan")

    bk = context.bookKeeping
    bk.addEntry(QUAL_BRACKET_PAIR_INDICES, pairIndices)
    bk.addEntry(QUAL_BRACKET_STRUCTURE_CONST, result.structureConstants)
    bk.addEntry(
        QUAL_BRACKET_FIT_ABS_RMS,
        pairVectorToSymmetricMatrix(result.fit.fitAbsRMS, result.pairs, numGens),
    )
    bk.addEntry(
        QUAL_BRACKET_FIT_REL_ERR,
        pairVectorToSymmetricMatrix(
            fitRelForMatrix,
            result.pairs,
            numGens,
            diagonal=float("nan"),
        ),
    )
    bk.addEntry(
        QUAL_BRACKET_VALID_ABS_RMS,
        pairVectorToSymmetricMatrix(result.validAbsRMS, result.pairs, numGens),
    )
    bk.addEntry(
        QUAL_BRACKET_VALID_REL_ERR,
        pairVectorToSymmetricMatrix(
            validRelForMatrix,
            result.pairs,
            numGens,
            diagonal=float("nan"),
        ),
    )
    bk.addEntry(
        QUAL_BRACKET_VALID_BRACKET_RMS,
        pairVectorToSymmetricMatrix(result.validBracketRMS, result.pairs, numGens),
    )
    bk.addEntry(
        QUAL_BRACKET_VALID_ZERO_MASK,
        pairVectorToSymmetricMatrix(
            result.validZeroMask.to(result.validAbsRMS.dtype),
            result.pairs,
            numGens,
            diagonal=1.0,
        ).to(torch.bool)
    )
    bk.addEntry(QUAL_BRACKET_GENERATOR_RMS, result.generatorRMS)
    bk.addEntry(QUAL_BRACKET_ZERO_THRESHOLD, result.zeroThreshold)
    bk.addEntry(QUAL_BRACKET_DESIGN_RANK, result.fit.designRank)
    bk.addEntry(QUAL_BRACKET_DESIGN_CONDITION, result.fit.designCondition)
    bk.addEntry(QUAL_BRACKET_RIDGE, result.fit.ridge)


def testLieBracketClosure(context: TestContext) -> BracketClosureResult:
    """Run the complete fit/held-out-validation Lie-bracket closure test."""

    numGens = int(context.args.model_savedNumGens)
    if numGens < 2:
        raise ValueError(
            "Lie-bracket closure requires at least two recovered generators; "
            f"model_savedNumGens={numGens}."
        )

    validFileName = getattr(context.args, "data_validFileName", "")
    if not validFileName:
        raise ValueError(
            "Lie-bracket closure requires 'data_validFileName' so globally fitted "
            "structure coefficients can be checked on disjoint samples."
        )

    tu.writeLog(context.logFile, "Starting quality test: Lie-bracket closure")
    fit, pairs = fitBrackets(context)
    (
        validAbsRMS,
        validRelError,
        validBracketRMS,
        validZeroMask,
        generatorRMS,
        zeroThreshold
    ) = evaluateHeldOutClosure(context, fit)

    result = BracketClosureResult(
        pairs=pairs,
        structureConstants=buildStructureTensor(fit.coefficients, pairs),
        fit=fit,
        validAbsRMS=validAbsRMS,
        validRelError=validRelError,
        validBracketRMS=validBracketRMS,
        validZeroMask=validZeroMask,
        generatorRMS=generatorRMS,
        zeroThreshold=zeroThreshold
    )
    logBracketClosure(context, result)
    recordBracketClosure(context, result)
    return result

class QualTest(enum.Enum):
    """Quality tests currently available under ``TestMode.QUAL_TEST``."""

    LIE_BRACKET_CLOSURE = "lieBracketClosure"

QualTestRunner = Callable[[TestContext], object]

QUAL_TEST_REGISTRY: Mapping[str, QualTestRunner] = {
    QualTest.LIE_BRACKET_CLOSURE.value: testLieBracketClosure
}

# ##########################################################################
# ######################## Run Different Test-Modes ########################
# ##########################################################################
def runQualityTests(context: TestContext) -> None:
    """Run every selected quality test through the shared context."""

    for name in QUAL_TEST_REGISTRY.keys():
        QUAL_TEST_REGISTRY[name](context)

# #####################################################################
# ############################ Entry-Point ############################
# #####################################################################
TEST_MODE_REGISTRY: Dict[TestMode, Callable[[TestContext], None]] = {
    TestMode.QUAL_TEST: runQualityTests
}

def singleNodeTest(rank, args, backend) -> None:
    """Set up shared resources once and dispatch the configured test group."""
    # ############################# #
    # Initialize the process
    # ############################# #
    # torch.autograd.set_detect_anomaly(True)
    device = torch.device(
        f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    )
    if device.type == 'cpu':
        tu.initDistProc(rank, 1, backend='gloo')
    else:
        tu.initDistProc(rank, 1, backend=backend)
    tu.setRandomSeeds(args.trainTest_randomSeed)

    paths                = setupPaths(args)
    logFile, bookKeeping = setupLogAndBookKeeping(paths)
    start                = datetime.now()

    try:
        # ############################# #
        # Create TestContext
        # ############################# #
        eqn      = setupEquation(args)
        data     = setupData(args, eqn, paths)
        model    = loadRecoveredModel(args, eqn, device, paths)
        testMode = TestMode(args.trainTest_testMode)
        context  = TestContext(
            args=args,
            device=device,
            eqn=eqn,
            data=data,
            model=model,
            logFile=logFile,
            bookKeeping=bookKeeping
        )
        # ############################# #
        # Run the testbed
        # ############################# #
        tu.writeLog(
            logFile,
            (
                f"Starting test group    : {testMode.value}:\n"
                f"\t-device              : {device}\n"
                f"\t-recovered generators: {len(model)}\n"
                f"\t-fit samples         : {len(data.fitLoader.dataset)}\n"
                f"\t-validation samples  : {len(data.validLoader.dataset)}"
            )
        )
        TEST_MODE_REGISTRY[testMode](context)
        # ############################# #
        # Finalize the testbed
        # ############################# #
        if len(bookKeeping) > 0:
            tu.writeLog(logFile, f"Saving test results to: {paths.bkFileName}")
            bookKeeping.save(paths.bkFileName)

        tu.writeLog(
            logFile,
            f"Test group {testMode.value} completed in {datetime.now() - start}.",
        )
    finally:
        logFile.close()
        dist.destroy_process_group()

def main(args):
    # Set env variables for processeses to communicate
    os.environ['MASTER_ADDR'] = args.dist_masterAddress
    os.environ['MASTER_PORT'] = args.dist_masterPort
    mp.spawn(
        singleNodeTest, 
        nprocs=1, 
        args=(args, args.dist_backend)
    )

if __name__ == '__main__':
    # Prepare configuration
    trainTestParser = ConfigMgr(parserDescr="Parser for testing-model-management")
    trainTestParser.addConfig(EqnConf())
    trainTestParser.addConfig(DataConf())
    trainTestParser.addConfig(ModelConf())
    trainTestParser.addConfig(TrainTestConf())
    args = trainTestParser.prepInpArgs()
    print("*** Config options for Testing-Model Management:", flush=True)
    print(str(trainTestParser))
    configFileName = os.path.join(
        args.mainDir, 
        args.trainTest_saveDir, 
        args.trainTest_configFile
    )
    print(f"Config file is saved into {configFileName}")
    trainTestParser.saveConfig(configFileName)
    main(args)

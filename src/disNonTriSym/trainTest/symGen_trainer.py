import copy
import warnings
import math
import os
import re
import tempfile
import psutil
import gc
from typing import List, Dict, Callable, Iterable, Optional
import torch
import torch.nn as nn
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from disNonTriSym.eqn.equation import Equation
from disNonTriSym.config import model_conf as mc
from disNonTriSym.data import data_utils as du
from disNonTriSym.data.base_dataset import BaseDataset
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.generators import Generators, SymGenType
from disNonTriSym.utils import benchmark_utils as bu
from disNonTriSym.trainTest.symGen_dataset import SymGenDataset
from disNonTriSym.trainTest.exceptions import DiscoveryExhausted, DiscoveryRecoveryFailure
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode
from disNonTriSym.trainTest.symmetry_optimizer import (
    SymmetryOptimizer, 
    SYM_OPTIM_GRP_COST, 
    BK_CR_NUM_SATIS
)
from disNonTriSym.trainTest.sym_optim_kan_dict import SymOptimKANDict
from disNonTriSym.trainTest.rank_stabilization_preflight import RankStabilizationPreflight
from disNonTriSym.trainTest.trainer import Trainer, MASTER_PROC
from disNonTriSym.trainTest import trainTest_utils as tu

# Additional cost values to book-keep
D_VALID_COST = "_discoveryValidationCost"

# Full-validation metrics used only to compare admissible checkpoints.
DOD_SYM_RAW_RMS = "symRawRMS"
DOD_NTR_TAIL    = "ntrTail"

class DODQualifier(object):
    """
    Decision-On-Discovery (DOD) qualifier for scalar costs/constraints.

    - Keeps a dict of the latest tensors by name.
    - Each time you add a value, it compares it with the previously stored one
      using `cmp(old, new)`. If True, increments an internal counter.
    """

    def __init__(
        self, 
        names: Iterable[str], 
        device: torch.device, 
        cmp: Callable[[torch.Tensor, torch.Tensor], bool]=None, 
    ) -> None:
        self._values  = {str(n): None for n in names}
        self._cmp     = cmp
        self._counter = 0
        self._device  = device
        self._nextCnd = {str(n): None for n in names}

    @property
    def counter(self) -> int:
        return self._counter

    @property
    def values(self) -> Dict[str, Optional[torch.Tensor]]:
        return self._values

    @property
    def nextCndValues(self) -> Dict[str, Optional[torch.Tensor]]:
        return self._nextCnd

    def addCC(
        self,
        name: str,
        cc: torch.Tensor,
        cmp: Callable[[torch.Tensor, torch.Tensor], bool] = None, 
        inc: int = 1
    ) -> None:
        """
        Add (or update) a scalar tensor cost/constraint.

        Parameters
        ----------
        name: Key name (must exist in the initialized name set).
        cc: Tensor to be compared with the existing one
        cmp: Comparison function called as 'cmp(old, new) -> bool'. 
            If it returns True, internal counter is incremented.
        inc: Optional increment >= 1 to give a different weight for 'cc'.

        Notes
        -----
        - On first insert for a name (old is None), no comparison is needed and
          the counter is incremented so the first admissible candidate can be
          accepted.
        - Every new value is staged in nextCndValues.  Stored reference values
          are replaced only when updateDODSuccess() is called after the complete
          candidate passes the checkpoint-replacement decision.
        """
        if name not in self._values:
            raise KeyError(
                f"Unknown cost/constraint name '{name}'. "
                f"Known names: {list(self._values.keys())}"
            )

        oldVal = self._values[name]
        newVal = cc

        if not (oldVal is None):
            if cmp is None:
                cmp = self._cmp
            if cmp(oldVal, newVal):
                self._counter += inc
        else:
            self._counter += inc

        # Stage every metric of the current candidate, not only the improved
        # ones.  If this candidate is saved, updateDODSuccess() must record a
        # metric set that belongs to that same checkpoint.
        self._nextCnd[name] = newVal

    def resetCounter(self) -> None:
        self._counter = 0

    def updateDODSuccess(self) -> None:
        for n, v in self._nextCnd.items():
            self._values[n] = v

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "values": copy.deepcopy(self._values)
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool=True) -> None:
        cKeys = self._values.keys()
        sKeys = state["values"].keys()

        missingKeys    = cKeys - sKeys
        unexpectedKeys = sKeys - cKeys

        if strict and (missingKeys or unexpectedKeys):
            raise KeyError(
                f"State dict mismatch. Missing keys: {missingKeys}; "
                f"Unexpected keys: {unexpectedKeys}"
            )

        # Restore only common keys
        commonKeys = cKeys & sKeys
        for key in commonKeys:
            val = state["values"][key]
            self._values[key] = None if val is None else val.to(self._device)

        # Reset counter
        self.resetCounter()


class SymGenTrainer(Trainer): # TODO: Change its name into SymGenDisTrainer
    """
    Trains the model that discovers non-trivial, contact-preserving symmetry generators.
    # TODO: Make it compatible with multi-processing env.
    """
    # ####################################################### #
    # #########################Setup######################### # 
    # ####################################################### #
    def __init__(
        self, 
        args, 
        device: torch.device=torch.device('cpu'), 
        rank: int=MASTER_PROC, 
        worldSize: int=1
    ):
        super().__init__(args, device, rank=rank, worldSize=worldSize)
        originalJS = getattr(self._eqn, "originalJS", self._eqn.jetSpace)
        self._isFirstOrderODE = originalJS.numInd == 1 and originalJS.order == 1
        self._eqnRank             = self._findEqnRank()
        self._isRestored          = False
        self._discoveryStopStatus = None

        assert (
            (self.lastSavedModel is None and args.model_savedNumGens < 1) or 
            (not(self.lastSavedModel is None) and args.model_savedNumGens > 0)
        ), \
        (
            "!!If 'model_savedNumGens' > 0, then 'trainTest_checkPntRestore' cannot be empty "
            "or vice-versa!!"
        )

        if args.model_savedNumGens < 1:
            self._curOrbitDim = 0
        else:
            self._curOrbitDim = args.model_savedNumGens

        # Excluded equations and resumed sessions do not construct a fresh-run preflight.
        self._rsp = None
        if not self._isFirstOrderODE and self.lastSavedModel is None:
            self._rsp = RankStabilizationPreflight(
                self._eqn,
                self._dataLoader.dataset,
                self._device,
                lambda gridSize: SymGenTrainer.setupSymGenModel(
                    self._args,
                    self._eqn,
                    self._device,
                    1,
                    rank=self._rank,
                    kanGridSize=gridSize
                ),
                startGridSize=args.trainTest_rspStartGridSize,
                numLevels=args.trainTest_rspNumLevels,
                nominalGridSize=args.model_kanGridSize,
                infNumSamples=args.trainTest_infAnchorSamples,
                rowChunkSize=args.trainTest_rspRowChunkSize
            )

    def _createDataset(self, sampleFolder: str) -> BaseDataset:
        return SymGenDataset(
            eqn=self._eqn,
            accTol=self._args.data_accTol, 
            sampleFolder=sampleFolder, 
            fileName=self._args.data_fileName, 
            isPadForDistSmplr=True if self._worldSize > 1 else False, 
            padDim=self._args.data_padDim
        )

    def _createValDataset(self, sampleFolder: str) -> BaseDataset:
        return SymGenDataset(
            eqn=self._eqn,
            accTol=self._args.data_accTol, 
            sampleFolder=sampleFolder, 
            fileName=self._args.data_validFileName, 
            isPadForDistSmplr=True if self._worldSize > 1 else False, 
            padDim=self._args.data_padDim
        )

    @staticmethod
    def setupSymGenModel(
        args, 
        eqn: Equation, 
        device: torch.device, 
        numGens: int, 
        rescaleParam: torch.Tensor=None, 
        rank: int=MASTER_PROC,
        kanGridSize: int=None
    ):
        """@brief Build production generators with authoritative equation flags.
        @param kanGridSize Optional temporary override; never mutates args.
        @return Real Generators model; omitted override preserves nominal setup.
        """
        if rank == MASTER_PROC:
            print(f'\t-Setup SymmetryGenerator Model...', flush=True)
        model = Generators(
            args.model_name, 
            mc.ModelMode(args.model_mode), 
            eqn.jetSpace, 
            args.model_widths, 
            nonLins=args.model_nonLins, 
            hasBias=args.model_hasBias, 
            outHasBias=args.model_outHasBias, 
            epsNrm=args.model_epsNrm, 
            rescaleParam=rescaleParam,
            kanCalibrationPreset=args.model_kanCalibrationPreset,
            kanTargetDomain=args.model_kanTargetDomain,
            kanTargetSpacing=args.model_kanTargetSpacing,
            kanGridSize=args.model_kanGridSize if kanGridSize is None else kanGridSize,
            kanSplineOrder=args.model_kanSplineOrder,
            kanFeatureOrder=args.model_kanFeatureOrder,
            eqn=eqn
        )
        # Note, you cannot change the model after you wrap it with DDP, so add it 
        # now, before 'mu.loadModel' wraps it with DDP.
        model.addNewSymmetryGenerator(
            numGensToAdd=numGens, 
            symGenType=SymGenType.BASIC_SYM_GEN # TODO: Make it config
        )
        model = model.to(device) # Move after adding all generators

        return model

    def _initCurrentGenParams(self, model: Generators, isOrthoParam: bool=True):
        numGens       = len(model)
        isNoOrthoInit = numGens < 2 or not isOrthoParam
        # Initialize only the current generator under training. Moreover, 
        # if orthogonal-initialization is requested, then tell the initializer 
        # not to finalize/freeze any 'ComponentModule' instance, until the 
        # orthogonal-initialization takes place. Otherwise, freeze the model as is.
        model.initGenerators(
            genIdxList=[numGens-1], 
            isFinCmpModList=[isNoOrthoInit]
        )
        if isNoOrthoInit:
            return model
        # Do orthogonal parameter projection 'AFTER' loading the model
        module = model.module if isinstance(model, DDP) else model
        module.orthoInitGenerator(numGens-1)

    def _setupOptimizer(
        self, 
        model: nn.Module, 
        optimMode: OptimMode, 
        baseNumEpochs: int, 
        numEpochs: int, 
        numSteps: int, 
    ):
        if self._rank == MASTER_PROC:
            print(f'\t-Setup Optimizer...', flush=True)
        finalDivFactor = [
            float(math.floor(divFac * (numEpochs / float(baseNumEpochs)) + 0.5))
            for divFac in self._args.trainTest_finalDivFactor
        ]
        optimizer = SymOptimKANDict(
            self._eqn, 
            model, 
            numEpochs, 
            numSteps, 
            valSteps=self.valNumBatches, 
            optimMode=optimMode, 
            optims=self._args.trainTest_optims, 
            learningRate=self._args.trainTest_learningRate, 
            hasScheduler=self._args.trainTest_hasScheduler, 
            pctStart=self._args.trainTest_pctStart, 
            divFactor=self._args.trainTest_divFactor, 
            finalDivFactor=finalDivFactor, 
            isScalingOn=self._args.trainTest_isScalingOn, 
            isParetoOn=[False], # TODO: Make it configurable
            paretoWarmup=[int(numEpochs * 0.1)], # [int(numEpochs * 0.1)], [-1],
            schVerbose=self._args.trainTest_schVerbose, 
            initT=self._args.trainTest_initT, 
            smoothing=self._args.trainTest_smoothing, 
            isSimpleBenchmarkOn=self._args.trainTest_isSimpleBenchmarkOn, 
            device=self._device,
            bookKeeping=self._bk,
            rowChunkSize=self._args.trainTest_kanRowChunkSize,
            minBlockRMS=self._args.trainTest_kanMinBlockRMS,
            ntrRatioThreshold=self._args.trainTest_kanNTRRatioThreshold,
            ntrQuantile=self._args.trainTest_kanNTRQuantile,
            gammaStart=self._args.trainTest_kanGammaStart,
            gammaFinal=self._args.trainTest_kanGammaFinal,
            speedTargetRMS=self._args.trainTest_kanSpeedTargetRMS,
            speedTailFraction=self._args.trainTest_kanSpeedTailFraction,
            speedRhoMax=self._args.trainTest_kanSpeedRhoMax,
            speedSpikeWeight=self._args.trainTest_kanSpeedSpikeWeight,
            initMaxTries=self._args.trainTest_kanInitMaxTries,
            adamBetas=self._args.trainTest_adamBetas,
            weightDecay=self._args.trainTest_weightDecay,
            ntrWeight=self._args.trainTest_kanNTRWeight,
            normMinWeight=self._args.trainTest_kanMinNormWeight,
            ntrGateSlope=self._args.trainTest_kanNTRGateSlope,
            ntrGateFactor=self._args.trainTest_kanNTRGateFactor,
            initVisibleRMS=self._args.trainTest_kanInitVisibleRMS
        )
        return optimizer

    # ################################################## #
    # ###########Intrinsic Symmetry Discovery########### #
    # ################################################## #
    def _doInitializeTraining(self):
        self._logFile.write(
            f"The training of symmetry generators for {self._eqn.name} is starting...\n"
        )
        self._logFile.flush()

    def _doTrain(self):
        if self._isFirstOrderODE:
            reason = "First-order ODEs are outside the supported RSP/completeness workflow."
            print(reason, flush=True)
            self._recordDiscoveryStop("framework applicability", reason)
            return

        # This predicate precedes all checkpoint RNG restoration and discovery setup.
        if self.lastSavedModel is None:
            result  = self._rsp.run()
            message = result.logSummary()
            print(message, flush=True)
            if self._rank == MASTER_PROC:
                self._logFile.write(message + "\n")
                for gridSize, diagnostic in zip(result.gridSizes, result.diagnostics):
                    self._logFile.write(f"  RSP grid {gridSize}: {diagnostic}\n")
                self._logFile.flush()
            if not result.passed:
                self._recordDiscoveryStop("RSP " + result.status, result.reason)
                return
        elif self._rank == MASTER_PROC:
            self._logFile.write("RSP skipped: checkpoint continuation.\n")
            self._logFile.flush()

        upToDim = self._args.model_upToDim

        if self._rank == MASTER_PROC:
            dimSigma = self._eqn.jetSpace.D - self._eqnRank
            self._logFile.write(
                f"\t-dimSigma: {dimSigma}\n"
                f"\t-upToDim: {upToDim}\n"
            )
            self._logFile.flush()

        # Start training for discovery
        failed = False
        while (
            not failed and 
            (
                upToDim < 1 or 
                self._curOrbitDim < upToDim
            )
        ):
            lastAcceptedDim = self._curOrbitDim
            try:
                (
                    costNames, 
                    cnstNames, 
                    maxClipNrm
                )      = self._initDiscovery()
                failed = self._discover(
                    costNames, 
                    cnstNames, 
                    maxClipNrm
                )
                self._endDiscovery(failed)
            except DiscoveryExhausted as exc:
                self._curOrbitDim = lastAcceptedDim
                print("=" * 50, flush=True)
                print("Clean exhaustion of represented novelty.", flush=True)
                print(str(exc), flush=True)
                print("=" * 50, flush=True)
                self._recordDiscoveryStop("clean exhaustion", exc)
                break
            except DiscoveryRecoveryFailure as exc:
                self._curOrbitDim = lastAcceptedDim
                print("=" * 50, flush=True)
                print("Recovery failure; represented novelty may remain.", flush=True)
                print(str(exc), flush=True)
                print("=" * 50, flush=True)
                self._recordDiscoveryStop("recovery failure", exc)
                break

    def _recordDiscoveryStop(self, status, exc):
        self._discoveryStopStatus = status
        if self._rank == MASTER_PROC:
            self._logFile.write(f"  Discovery stopped: {status}. {exc}\n")
            self._logFile.flush()

    def _doFinalizeTraining(self, start, end):
        if (self._discoveryStopStatus == "framework applicability" or
            self._discoveryStopStatus and self._discoveryStopStatus.startswith("RSP ")):
            self._logFile.write(
                f"Sequential discovery did not start: {self._discoveryStopStatus}; elapsed {end-start}\n")
            self._logFile.flush()
            return
        self._logFile.write(
            f"The training of symmetry generators for {self._eqn.name} is completed in "
            f"{end-start}\n"
        )
        self._logFile.flush()

    def _discoveryCheckPointFiles(self, checkPntDir, selectedNumGens, isLoadOnlyModel):
        """
        @brief Preflight a discovery restore without changing continuation state.
        @param checkPntDir Checkpoint name or absolute directory.
        @param selectedNumGens One-based selected generator count.
        @param isLoadOnlyModel Whether only model and RNG are required.
        @return Resolved paths, or None for a conventional intermediate checkpoint.
        @throws ValueError For invalid format, selection or model key/shape coverage.
        @throws FileNotFoundError For missing required sequential files.
        @note Schema construction is isolated from all captured RNG streams.
        """
        directory  = os.path.realpath(os.path.join(self._savedCheckDir, checkPntDir))
        markerFile = os.path.join(directory, "sequential_best.pth")
        if not os.path.exists(markerFile) and re.fullmatch(
            r"interm_.+_gen#[1-9][0-9]*_[0-9]+", os.path.basename(directory)
        ):
            return None
        if not os.path.isfile(markerFile):
            raise FileNotFoundError(f"Sequential best checkpoint missing marker: {markerFile}")
        marker = torch.load(markerFile, map_location="cpu", weights_only=False)
        if (
            not isinstance(marker, dict) or
            marker.get("format") != "symgen-sequential-best-v1" or
            type(marker.get("numGens")) is not int or marker["numGens"] < 1
        ):
            raise ValueError(f"Malformed sequential best marker: {markerFile}")
        if not 1 <= selectedNumGens <= marker["numGens"]:
            raise ValueError(
                f"Sequential best selection {selectedNumGens} outside 1..{marker['numGens']}: {directory}"
            )
        files = {"model": os.path.join(directory, "model.pth")}
        for name in ("rng", "optimizer", "trainer", "bk"):
            files[name] = os.path.join(directory, f"{name}_gen#{selectedNumGens}.pth")
        required = ("model", "rng") if isLoadOnlyModel else tuple(files)
        missing  = [files[name] for name in required if not os.path.isfile(files[name])]
        if missing:
            raise FileNotFoundError(
                f"Sequential best gen#{selectedNumGens} ({'model-only' if isLoadOnlyModel else 'full'}) "
                f"missing required files: {missing}"
            )
        saved = torch.load(files["model"], map_location="cpu", weights_only=True)
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid sequential model state dictionary: {files['model']}")
        # Probe the configured schema without advancing initialization streams.
        rngState = tu.captureRngState()
        try:
            probe = self.setupSymGenModel(
                self._args, 
                self._eqn, 
                torch.device('cpu'), 
                selectedNumGens, 
                rank=self._rank
            )
            expected = probe.state_dict()
        finally:
            tu.restoreRngState(rngState)
        pattern      = re.compile(Generators.symGenStateDictPattern(list(range(selectedNumGens))))
        expected     = {k: v for k, v in expected.items() if pattern.match(k)}
        selected     = {k: v for k, v in saved.items() if pattern.match(k)}
        missing      = set(expected) - set(selected)
        unexpected   = set(selected) - set(expected)
        incompatible = [
            k for k in expected.keys() & selected.keys()
            if not isinstance(selected[k], torch.Tensor) or selected[k].shape != expected[k].shape
        ]
        if not expected or missing or unexpected or incompatible:
            raise ValueError(
                f"Sequential best gen#{selectedNumGens} model schema mismatch in {files['model']}: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}, shapes={incompatible}"
            )
        return files

    def _restoreDiscoveryCheckPoint(self, files, optimizer, regexp, isLoadOnlyModel):
        """
        @brief Load preflighted sequential state into existing parameter/BK objects.
        @param files Selected checkpoint paths from _discoveryCheckPointFiles.
        @param optimizer Current session optimizer sharing self._bk.
        @param regexp Selected zero-based model prefix expression.
        @param isLoadOnlyModel Skip optimizer, trainer and BK when True.
        @return The same optimizer, with its model/state restored.
        @note RNG restoration belongs to _initDiscovery and is not repeated here.
        """
        model = Trainer.loadModel(
            optimizer.model, 
            self._device, 
            modelFile=files["model"], 
            regexp=regexp,
            rank=self._rank, 
            worldSize=self._worldSize
        )
        optimizer.updateModel(model)
        if not isLoadOnlyModel:
            optimizer.load_state_dict(torch.load(files["optimizer"], weights_only=False), strict=True)
            self.load_state_dict(torch.load(files["trainer"], weights_only=False), strict=True)
            self._bk.load(files["bk"])
        return optimizer

    @torch.no_grad()
    def _saveTheBestChkPnt(self, optimizer, epoch, suffix=''):
        """
        @brief Rename/update the cumulative sequential archive, retaining earlier state.
        @param optimizer Current discovery optimizer.
        @param epoch Completed epoch used in the existing checkpoint directory name.
        @param suffix Existing optional checkpoint name suffix.
        @throws RuntimeError For missing history or failed archive rename.
        @throws FileExistsError For a distinct existing destination.
        @note Auxiliary filenames use one-based generator numbers; marker commits last.
        """
        name = (
            f'{self._modelPrefix}_{suffix}_{epoch}' if suffix
            else f'{self._modelPrefix}_{epoch}'
        )
        if self._rank == MASTER_PROC:
            current = self._curOrbitDim
            if len(optimizer.module) != current:
                raise ValueError("Sequential best model/current generator count mismatch")
            destination = os.path.realpath(os.path.join(self._savedCheckDir, name))
            source = (
                os.path.realpath(os.path.join(self._savedCheckDir, self.lastSavedModel))
                if self.lastSavedModel else None
            )
            archive = source and os.path.isfile(os.path.join(source, "sequential_best.pth"))
            if source != destination and os.path.lexists(destination):
                raise FileExistsError(f"Sequential best destination already exists: {destination}")
            boundary = getattr(self, "_bestRetainedBoundary", current - 1)
            if source and not archive:
                if not re.fullmatch(r"interm_.+_gen#[1-9][0-9]*_[0-9]+", os.path.basename(source)):
                    raise RuntimeError(f"Sequential best archive missing marker: {source}")
                if current > 1:
                    raise RuntimeError(
                        f"Cannot promote intermediate checkpoint: missing generator-specific "
                        f"history through gen#{current-1}: {source}"
                    )
            if not archive and current > 1:
                raise RuntimeError(f"Sequential best requires predecessor history through gen#{current-1}")
            if archive:
                marker = torch.load(
                    os.path.join(source, "sequential_best.pth"),
                    map_location="cpu", weights_only=False
                )
                if (not isinstance(marker, dict) or marker.get("format") != "symgen-sequential-best-v1"
                        or type(marker.get("numGens")) is not int or marker["numGens"] < max(1, boundary)):
                    raise ValueError(f"Malformed/incomplete sequential best marker: {source}")
                missing = [os.path.join(source, f"{kind}_gen#{gen}.pth")
                           for gen in range(1, marker["numGens"] + 1)
                           for kind in ("rng", "optimizer", "trainer", "bk")
                           if not os.path.isfile(os.path.join(source, f"{kind}_gen#{gen}.pth"))]
                if not os.path.isfile(os.path.join(source, "model.pth")) or missing:
                    raise FileNotFoundError(f"Incomplete sequential best archive {source}: {missing}")
            # Serialize before moving/pruning; exceptions leave the old archive intact.
            with tempfile.TemporaryDirectory(prefix='.sequential-best-', dir=self._savedCheckDir) as staging:
                torch.save(tu.captureRngState(), os.path.join(staging, f"rng_gen#{current}.pth"))
                torch.save(copy.deepcopy(optimizer.module.state_dict()), os.path.join(staging, "model.pth"))
                torch.save(copy.deepcopy(optimizer.state_dict()), os.path.join(staging, f"optimizer_gen#{current}.pth"))
                torch.save(copy.deepcopy(self.state_dict()), os.path.join(staging, f"trainer_gen#{current}.pth"))
                self._bk.save(os.path.join(staging, f"bk_gen#{current}.pth"))
                torch.save(
                    {"format": "symgen-sequential-best-v1", "numGens": current}, 
                    os.path.join(staging, "sequential_best.pth")
                )
                if archive and source != destination:
                    try:
                        os.rename(source, destination)
                    except OSError as exc:
                        raise RuntimeError(f"Cannot rename sequential best {source} to {destination}: {exc}") from exc
                elif not archive:
                    os.mkdir(destination)
                self._lastSavedModel = name
                if archive:
                    for filename in os.listdir(destination):
                        match = re.fullmatch(r"(?:rng|optimizer|trainer|bk)_gen#([1-9][0-9]*)\.pth", filename)
                        if match and int(match[1]) > boundary:
                            os.remove(os.path.join(destination, filename))
                for filename in (
                    "model.pth", 
                    *(f"{kind}_gen#{current}.pth" for kind in ("rng", "optimizer", "trainer", "bk")), 
                    "sequential_best.pth"
                ):
                    os.replace(os.path.join(staging, filename), os.path.join(destination, filename))
            self._bestRetainedBoundary = current
            self._logFile.write(f'  Saving the best checkpnt into: {name}...\n  Saving completed!\n')
            self._logFile.flush()
        if self._worldSize > 1:
            if self._rank == MASTER_PROC:
                tu.broadcastStr(self._rank, val=name, masterProc=MASTER_PROC, device=self._device)
            else:
                self._lastSavedModel = tu.broadcastStr(self._rank, masterProc=MASTER_PROC, device=self._device)

    def _initDiscovery(self):
        """
        Handles beginning of the training phase for the next symmetry generator.
        """
        resumeUnfinished = (
            bool(self.lastSavedModel) and not self._isRestored and
            self._args.model_isSavedGenUnderTr
        )
        isLoadOnlyModel = not resumeUnfinished
        selectedNumGens = self._curOrbitDim
        files           = None
        if self.lastSavedModel:
            files = self._discoveryCheckPointFiles(self.lastSavedModel, selectedNumGens, isLoadOnlyModel)

        # Dispose of the previous optimizer before replacing its shared book keeper.
        try:
            del self._optimizer
        except AttributeError:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        self._bk = BookKeeping()
        if not resumeUnfinished:
            self._curOrbitDim += 1
        self._bestRetainedBoundary = self._curOrbitDim - 1
        regexp = (
            Generators.symGenStateDictPattern(list(range(selectedNumGens)))
            if self.lastSavedModel else None
        )
        # New modules must consume the selected saved RNG stream, not process-start state.
        if files is not None and isLoadOnlyModel:
            tu.restoreRngState(torch.load(files["rng"], weights_only=False))
        # Create the model instance to be trained
        curModel = SymGenTrainer.setupSymGenModel(
            self._args, 
            self._eqn, 
            self._device, 
            self._curOrbitDim, 
            rank=self._rank
        ) # The original model

        # 2-) Set up the optimizer
        numEpochs       = self._args.trainTest_dEpoches
        numEpochs       = numEpochs + self._args.trainTest_epochIncrementPerGenerator * (self._curOrbitDim - 1)
        self._optimizer = self._setupOptimizer(
            curModel, 
            OptimMode.TRAINING, 
            self._args.trainTest_dEpoches, 
            numEpochs, 
            numEpochs * self.numBatches
        )

        # 3-) DOD qualifier is also part of the restoration process. Instantiate it.
        self._dodQual = DODQualifier(
            [DOD_SYM_RAW_RMS, DOD_NTR_TAIL],
            self._device
        )

        # 4-) If there is a checkpnt to be restored, then restore it once in the beginning. 
        # However, if the last generator in the restored model still has an unfinished training session,  
        # then make a full-restoration. Otherwise; just restore the model and continue with training 
        # of the next generator in line.
        if self.lastSavedModel:
            if files is None:
                # Conventional intermediates retain their existing restoration ordering.
                self._optimizer = self._restoreCheckPoint(
                    self.lastSavedModel, 
                    self._optimizer, 
                    regexp=regexp,
                    isLoadOnlyModel=isLoadOnlyModel
                )
            else:
                if resumeUnfinished:
                    tu.restoreRngState(torch.load(files["rng"], weights_only=False))
                self._optimizer = self._restoreDiscoveryCheckPoint(
                    files, 
                    self._optimizer, 
                    regexp, 
                    isLoadOnlyModel
                )

        # 5-) Finalize objects involved in training session
        # If the last generator in the restored 'checkpnt' was still under training at the 
        # time of 'checkpnt' saving, then do not initialize any parameter and use the restored ones.
        # Otherwise; orthogonalize parameters of the generator, that will be trained, w.r.t. 
        # the previous generators' parameters.
        if not resumeUnfinished:
            self._initCurrentGenParams(self._optimizer.module, isOrthoParam=False)
        # Pre-evaluate "already-discovered" generators for faster-cache access
        self._optimizer.addCache(OptimMode.TRAINING, self._dataLoader)
        self._optimizer.addCache(OptimMode.VALIDATION, self._valDataLoader)
        # Anchor samples should be added for proper objective evaluations in 'SymmetryOptimizer'
        self._optimizer.generateAnchorDataset(
            self._dataLoader, 
            validDL=self._valDataLoader, 
            liNumSmpl=self._args.trainTest_liAnchorSamples,
            infNumSmpl=self._args.trainTest_infAnchorSamples
        )

        # 6-) Prepare other variables for training and logging
        costNames  = list(self._optimizer.costFuncs.keys())
        cnstNames  = list(self._optimizer.constraints.keys())
        maxClipNrm = min(
            self._args.trainTest_gradClipStart + self._args.trainTest_gradClipIncrement * (self._curOrbitDim-1),
            self._args.trainTest_gradClipMax
        )

        # 7-) Log discovery info
        if self._rank == MASTER_PROC:
            self._logFile.write(
                f"{'*'*50}\n"
                f"  Starting discovery for SymGen#{self._curOrbitDim}...\n"
                f"\t-numEpochs: {numEpochs}\n"
                f"\t-costNames: {costNames}\n"
                f"\t-cnstNames: {cnstNames}\n"
                f"\t-maxClipNrm: {maxClipNrm}\n"
            )
            self._logFile.flush()

        # 8-) Since 'self.lastSavedModel' will be set, even if it was initially not; right after 
        # a single generator is successfully trained, we don't want a full-blown checkpnt 
        # restoration afterwards.
        self._isRestored   = True
        self._hasCandModel = False

        return (costNames, cnstNames, maxClipNrm)

    def _saveIntermediateCheckPnts(self, epoch: int):
        """
        Save specified checkpnts for specified generators in the configuration file.

        @notes No need to check for "rank == MASTER_PROC", because '_makeCheckPoint' 
            routine already does it.
        """
        checkPntList    = self._args.trainTest_checkPntList
        checkPntGenList = self._args.trainTest_checkPntGenList

        if ( 
            not checkPntList or 
            not (epoch in checkPntList) or 
            (checkPntGenList and not (self._curOrbitDim in checkPntGenList))
        ):
            return
        checkPntDir = f'interm_{self._modelPrefix}_gen#{self._curOrbitDim}_{epoch}'
        self._makeCheckPoint(checkPntDir, self._optimizer)

    def _validateDiscovery(self, valCost: torch.Tensor, costNames: List[str], cnstNames: List[str]):
        """
        TODO: Add distributed env support to synchronize
        """
        self._logFile.write(
            f"{'-'*50}\n"
            f"Starting validation for generator discovery...\n"
        )
        self._logFile.flush()
        # Run the validation loop
        newValCost = self._validationLoop(self._optimizer, D_VALID_COST, costNames, cnstNames)
        avgCost    = self._aggAvgTrainingValidCost(costNames, cnstNames)
        msg  = "+"*50 + "\n"
        msg += "Aggregated average cost:\n"
        for n, c in avgCost.items():
            msg += f"\t-{n}: {c}\n"
        self._logFile.write(msg)
        self._logFile.flush()
        valCost.fill_(newValCost.item())
        self._logFile.write(
            f"Avg validation cost: {newValCost.item()}\n"
            f"Validation is completed!\n"
            f"{'-'*50}\n"
        )
        self._logFile.flush()
        # It is user's responsibility to clear validation stats on the optimizer
        self._optimizer.resetOptimStats(optimMode=OptimMode.VALIDATION)

    def _isEarlyDiscovery(self):
        numSatisName   = Optimizer.getObjBKName(OptimMode.TRAINING, BK_CR_NUM_SATIS)
        totalNumSatis  = self._bk.getEntry(numSatisName)[-1]
        numSatisName   = Optimizer.getObjBKName(OptimMode.VALIDATION, BK_CR_NUM_SATIS)
        totalNumSatis += self._bk.getEntry(numSatisName)[-1]
        if totalNumSatis == self._numSamples + self._valNumSamples:
            print(f"  +An early training detected for gen#{self._curOrbitDim}!")
            return True
        return False

    def _validationDiscoveryMetrics(self):
        """Principal criteria on complete on-shell and off-shell validation sets."""
        if self._valDataLoader is None:
            raise RuntimeError("Discovery acceptance requires a validation dataset.")
        optimizer = self._optimizer
        gen = optimizer.module[self._curOrbitDim - 1]
        BSD = self._eqn.jetSpace.BSD
        speeds, ratios = [], []
        offSquare = residualSquare = 0.0
        count = 0
        for batch in self._valDataLoader:
            batch   = du.undoDistPadding(batch, dim=0).to(self._device)
            pair    = du.undoIdxDimension(batch)
            on, off = du.splitIntoOrig_Pert(pair, self._eqn.jetSpace.D, hasIdxDim=False)
            with torch.enable_grad():
                v        = gen(on, evalOrder=optimizer._detOrder(), isEnforceGen=True)
                baseOff  = gen(off, evalOrder=0, isEnforceGen=True)
                jac      = self._eqn.jacobian(on, createGraph=False)
                residual = torch.einsum("bd,bed->be", v, jac)
                block    = optimizer._blkNrmEMA.blkNorm(
                    v, mode="on", scaleOverrides=optimizer._infScales,
                    updateStream=None, isDetach=True,
                )
                ratio = optimizer._Qv(v[:, :BSD], on).norm(dim=-1) / (block + 1e-12)
            offSquare += float(baseOff.detach().square().sum())
            residualSquare += float(residual.detach().square().sum())
            count += on.shape[0]
            speeds.append(v[:, :BSD].detach().norm(dim=-1))
            ratios.append(ratio.detach())
        if count == 0:
            raise RuntimeError("The validation dataset is empty.")
        speed = torch.cat(speeds)
        ratio = torch.cat(ratios)
        tail  = speed.quantile(0.99) / speed.quantile(0.50).clamp_min(1e-12)
        return {
            "visibility": math.sqrt(offSquare / count),
            "speedTail": float(tail),
            "symRawRMS": math.sqrt(residualSquare / count),
            "ntrTail": float(ratio.quantile(optimizer._kanNTRQuantile)),
        }

    def _decisionOnDiscovery(self):
        metrics = self._validationDiscoveryMetrics()
        bounds  = {
            "visibility": (self._optimizer._kanVisibleTol, ">"),
            "speedTail": (self._optimizer.kanSpeedRhoMax, "<"),
            "symRawRMS": (self._args.trainTest_symRawRMSAcceptance, "<"),
            "ntrTail": (self._optimizer._tauNTR, ">"),
        }
        for name, (threshold, relation) in bounds.items():
            value = metrics[name]
            if (
                not math.isfinite(value) or 
                not (value > threshold if relation == ">" else value < threshold)
            ):
                print(f"  +Failure mode ({name}): {value:.4e} must be {relation} {threshold:.4e}")
                return (False, False)

        # The absolute bounds above decide admissibility.  The qualifier below
        # has a separate role: among admissible candidates, replace the saved
        # checkpoint only when the current one is genuinely better.

        newSym = torch.tensor(
            metrics[DOD_SYM_RAW_RMS], device=self._device, dtype=torch.float64
        )
        newNTR = torch.tensor(
            metrics[DOD_NTR_TAIL], device=self._device, dtype=torch.float64
        )

        if self._hasCandModel:
            self._dodQual.resetCounter()

        self._dodQual.addCC(
            DOD_SYM_RAW_RMS,
            newSym,
            cmp=lambda old, new: new < self._args.trainTest_symCheckpointImproveFactor * old,
        )
        self._dodQual.addCC(
            DOD_NTR_TAIL,
            newNTR,
            cmp=lambda old, new: new > self._args.trainTest_ntrCheckpointImproveFactor * old,
        )

        if self._hasCandModel and self._dodQual.counter < 1:
            print("  +Failure mode (dodQual):")
            print(
                f"\t-lastSaved   : {self._dodQual.values}\n"
                f"\t-CurrentCand : {self._dodQual.nextCndValues}"
            )
            return (False, False)

        # The first admissible candidate is saved unconditionally.  For later
        # saves, the comparison above has already established improvement.
        self._dodQual.updateDODSuccess()

        print(f"  +Validation discovery criteria passed: {metrics}")
        print(f"  +Saving the model at epoch#{self._optimizer.epoch-1}...")
        self._saveTheBestChkPnt(
            self._optimizer, self._optimizer.epoch - 1,
            suffix=f"symGen{self._curOrbitDim}"
        )
        self._hasCandModel = True

        if self._isEarlyDiscovery():
            return (True, True)
        return (True, False)

    def _gatherExecCnst(self):
        execIdxList = self._optimizer.getExecCnstIdxList(SYM_OPTIM_GRP_COST)
        if len(execIdxList) < 1:
            return None
        # Gather all raw constraint values
        cnstVals = []
        cnNames  = list(self._optimizer.constraints.keys())
        for i in execIdxList:
            n = Optimizer.getObjBKName(OptimMode.TRAINING, cnNames[i])
            v = self._bk.getEntry(n)[-1] # Scalar
            cnstVals.append(v)
        cnstVals = torch.stack(cnstVals).to(self._device)
        return cnstVals

    def _discover(self, costNames, cnstNames, maxClipNrm):
        valCost                   = torch.tensor(float('inf')).to(self._device)
        totalTimeExec             = 0.
        epoch                     = self._optimizer.epoch # Index start at 1
        numEpochs                 = self._optimizer.numEpochs
        isSavedOnce               = False
        isPOSuccess               = False
        self._optimizer.optimMode = OptimMode.TRAINING

        # If there is a checkpnt save before the training begins, then save it
        self._saveIntermediateCheckPnts(0)

        # ----------------- Training loop -----------------
        while epoch <= numEpochs:
            if (
                self._sampler is not None and 
                isinstance(self._sampler, DistributedSampler)
            ):
                self._sampler.set_epoch(self._smplrEpoch)
                self._smplrEpoch += 1

            if self._optimizer.isParetoActive(SYM_OPTIM_GRP_COST):
                print(f"+Pareto optimization for epoch#{epoch}:", flush=True)
            else:
                print(f"+Regular optimization for epoch#{epoch}:", flush=True)

            # 2-) Training
            for i, z in enumerate(self._dataLoader):
                # Prepare input data
                z = du.undoDistPadding(z, dim=0).to(self._device) # (B, D+1)
                # a-) Execute cost functions
                (cost, cnst) = du.elimUnproc(self._optimizer(z, isOnlyExec=True))
                finalCost    = torch.concatenate([cost, cnst])
                # b-) Optimize, if there is anything to optimize!
                if finalCost.numel() > 0:
                    self._optimizer.optimizerDict[SYM_OPTIM_GRP_COST].zero_grad()
                    if self._optimizer.isParetoActive(SYM_OPTIM_GRP_COST):
                        cnstVals    = self._gatherExecCnst()
                        paretoOptim = self._optimizer.paretoDict[SYM_OPTIM_GRP_COST]
                        rscCoeffs   = self._optimizer.getExecRscCoeffs(SYM_OPTIM_GRP_COST)
                        if epoch == 1 and self._args.trainTest_isSimpleBenchmarkOn:
                            isPOSuccess, timeExec = bu.simpleFuncBenchmark(
                                lambda: paretoOptim.step(
                                    finalCost, 
                                    cnstVals=cnstVals, 
                                    rescalingCoeffs=rscCoeffs, 
                                    tau=1e-4
                                )
                            )
                            totalTimeExec += timeExec
                        else:
                            isPOSuccess = ( 
                                isPOSuccess | 
                                paretoOptim.step(
                                    finalCost, 
                                    cnstVals=cnstVals, 
                                    rescalingCoeffs=rscCoeffs, 
                                    tau=1e-4
                                )
                            )
                    else:
                        finalCost = finalCost.mean()
                        if epoch == 1 and self._args.trainTest_isSimpleBenchmarkOn:
                            _, timeExec    = bu.simpleFuncBenchmark(lambda: finalCost.backward())
                            totalTimeExec += timeExec
                        else:
                            finalCost.backward()
                    nn.utils.clip_grad_norm_(self._optimizer.module.parameters(), max_norm=maxClipNrm)
                # Regardless of any loss is involved in the training step, one should always call 
                # the following routine for internal state-update pertaining to the optimizer object itself.
                self._optimizer.optimStep(SYM_OPTIM_GRP_COST)
                # c-) Log the step stats
                self._logStep(
                    self._optimizer, 
                    self._args.trainTest_logStep, 
                    self._numBatches, 
                    i+1, 
                    costNames, 
                    cnstNames, 
                    numEpochs=numEpochs, 
                    epoch=epoch
                )

            # 3-) End of the epoch
            print(
                f"+Current cpu-memory consumption: "
                f"{psutil.Process(os.getpid()).memory_info().rss / 1024**3:.4f} GB"
            )
            if self._optimizer.isParetoActive(SYM_OPTIM_GRP_COST):
                # If ParetoOptimizer fails for the entire training dataset, then early stop the training. 
                # Otherwise; reset the flag.
                if not isPOSuccess:
                    with warnings.catch_warnings():
                        warnings.simplefilter("always") # Print every time it is executed
                        warnings.warn(f"!!Pareto optimizer failed to generate any meaningful parameter update!!")
                    break
                isPOSuccess = False
                self._optimizer.paretoDict[SYM_OPTIM_GRP_COST].resetNoGradCnt()
            # Benchmarking per cost/constraint
            if epoch == 1 and self._args.trainTest_isSimpleBenchmarkOn:
                print(
                    f"** Average time to execute full-backward for SymGen{self._curOrbitDim}: " 
                    f"{bu.formatTime(totalTimeExec / self._numBatches)}", 
                    flush=True
                )
            # Validation
            if epoch % self._args.trainTest_validStep == 0:
                self._optimizer.optimMode = OptimMode.VALIDATION
                self._validateDiscovery(valCost, costNames, cnstNames)
                self._optimizer.optimMode = OptimMode.TRAINING
            # !!Always call after validation is completed and the mode is set back to TRAINING!!
            self._optimizer.endEpoch(logFile=self._logFile)
            # (Almost) all decision-on-discovery criteria values are saved after calling 'endEpoch'
            if epoch % self._args.trainTest_validStep == 0:
                # TODO: Make them all config
                isSaved, isEarlyDis = self._decisionOnDiscovery()
                isSavedOnce = isSavedOnce or isSaved
                # !!Finish the training early and continue with the next one!!
                if isEarlyDis:
                    break
            # If there is an intermediate checkpnt save for the current epoch, then save it
            self._saveIntermediateCheckPnts(epoch)

            # 4-) Prepare for the next epoch
            gc.collect()
            torch.cuda.empty_cache()
            epoch = self._optimizer.epoch

            print("*-"*50, flush=True)
        # End of discovery
        if not isSavedOnce:
            raise DiscoveryRecoveryFailure(
                self._curOrbitDim,
                "No trained candidate passed every validation acceptance criterion "
                "within the optimization budget."
            )
        return False

    def _endDiscovery(self, failed):
        """
        Handles end of the training phase for the current symmetry generator.
        """
        # Finalize discovery for the current symmetry generator
        if failed:
            if self._rank == MASTER_PROC:
                self._logFile.write(
                    f"  Failed to find any symmetry! Not saving the model.\n"
                    f"{'*'*50}\n"
                )
                self._logFile.flush()
            self._curOrbitDim -= 1
        elif self._rank == MASTER_PROC:
            self._logFile.write(
                f"  The SymmetryGenerator#{self._curOrbitDim} is successfully discovered!\n"
                f"{'*'*50}\n"
            )
            self._logFile.flush()

    # ################################################################# #
    # ######### torch-style state saving/restoring utilities ########## #
    # ################################################################# #
    def _extra_state_dict(self) -> dict:
        # Its super class has no overridden '_extra_state_dict'. No need to call and 
        # update that dictionary.
        return {
            "curOrbitDim": int(self._curOrbitDim), 
            "dodQual": self._dodQual.state_dict(),
            "discoveryStopStatus": self._discoveryStopStatus
        }

    def _load_extra_state_dict(self, state: dict, strict: bool = True) -> None:
        # Its super class has no overridden '_load_extra_state_dict'. No need to load 
        # the extra state for the super class.
        curOrbitDim = state["curOrbitDim"]
        if self._curOrbitDim != curOrbitDim:
            raise ValueError(
                "SymGenTrainer curOrbitDim mismatch: "
                f"saved={curOrbitDim}, current={self._curOrbitDim}"
            )

        if strict and not ("dodQual" in state):
            raise KeyError("Missing object state: 'dodQual'")

        if "dodQual" in state:
            # Older checkpoints used training/validation bookkeeping names in
            # DODQualifier.  Load common keys only; a legacy checkpoint will
            # establish the new full-validation reference at its first save.
            self._dodQual.load_state_dict(state["dodQual"], strict=False)

        if "discoveryStopStatus" in state:
            self._discoveryStopStatus = state["discoveryStopStatus"]
            if not (self._discoveryStopStatus is None):
                raise RuntimeError(
                    "The training for the current checkpoint was already completed with stopping status: "
                    f"{self._discoveryStopStatus}!"
                )

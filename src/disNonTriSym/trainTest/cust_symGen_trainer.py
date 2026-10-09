"""
@file cust_symGen_trainer.py
@brief Trainer for testing whether a foreknown VectorField lies in the global
       constant-coefficient span of already-discovered generators.

This trainer is intentionally much smaller than SymGenTrainer.  It does not
run discovery.  It

    1. loads an already-discovered Generators checkpoint,
    2. builds a CustSymGenerator whose only trainable parameter is the global
       coefficient vector c,
    3. builds a foreknown target VectorField through vecFieldFac(...), and
    4. solves the global least-squares projection on the selected anchor/data
       loader.

The decisive mathematical test is the least-squares diagnostic reported by
CustSymGenOptimizer.solveLeastSquares(...).  The ordinary Optimizer/Trainer
objective path remains available mostly for validation/bookkeeping.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from disNonTriSym.config import model_conf as mc
from disNonTriSym.data.base_dataset import BaseDataset
from disNonTriSym.data import data_utils as du
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.cust_symGen import CustSymGenerator
from disNonTriSym.model.generators import Generators
from disNonTriSym.model.vector_field import VectorField
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode
from disNonTriSym.trainTest.symGen_dataset import SymGenDataset
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.trainTest.trainer import Trainer, MASTER_PROC
from disNonTriSym.trainTest.cust_symGen_optim import (
    CustSymGenOptimizer,
    CUST_SYMGEN_OPTIM_GRP_COST,
    J_SPAN_FIT,
    D_REL_RMS,
    D_COS_SIM,
    D_ABS_RMS,
    D_TARGET_RMS,
    D_APPROX_RMS,
    D_COEFF_NRM
)
from disNonTriSym.utils.vec_field_mapping import vecFieldFac


CUST_SYMGEN_VALID_COST = "_custSymGenValidationCost"


class CustSymGenTrainer(Trainer):
    """
    Constant-span test trainer for a foreknown analytic/custom generator.

    Configuration naming convention respected here:
        - data_*       : dataset/data-loader options inherited from Trainer
        - model_*      : CustSymGenerator/model-state options
        - trainTest_*  : optimizer/testing/checkpoint/logging options

    Notes:
        - Distributed execution is deliberately unsupported for now.  The main
          operation assembles one global least-squares system, so multi-rank
          execution would require explicit gathering/reduction of A and b.
        - The discovered Generators checkpoint is loaded separately from this
          trainer's own CustSymGenerator checkpoint.  Therefore, the base
          Trainer._lastSavedModel field is reset after construction so that a
          newly saved custom-span checkpoint never deletes or overwrites the
          discovered-basis checkpoint.
    """

    # ####################################################### #
    # ######################### Setup ####################### #
    # ####################################################### #
    def __init__(
        self,
        args,
        device: torch.device=torch.device("cpu"),
        rank: int=MASTER_PROC,
        worldSize: int=1
    ):
        if worldSize != 1:
            raise NotImplementedError(
                "CustSymGenTrainer currently supports only worldSize=1.  "
                "The global least-squares system would need explicit "
                "cross-rank assembly/reduction for distributed execution."
            )

        super().__init__(args, device, rank=rank, worldSize=worldSize)

        self._discoveredCheckPntRestore = args.trainTest_checkPntRestore
        self._lastSavedModel            = None
        self._isSuccess                 = False
        self._lastTrainDiag             = None
        self._lastValidCost             = None
        self._lastValidDiag             = None

        if (
            not (args.data_custSymGen_maxBatches is None) and 
            args.data_custSymGen_maxBatches > 0
        ):
            self._maxLSTSQBatches = args.data_custSymGen_maxBatches
        else:
            self._maxLSTSQBatches = None

        self._checkConfig()

        self._targetGenerator = self._setupTargetGenerator(args, device)
        self._discoveredGens  = self._setupDiscoveredGenerators(args, self._eqn, device)
        self._custSymGen      = self._setupCustSymGenModel(
            args,
            self._eqn,
            self._discoveredGens,
            device
        )
        self._optimizer = self._setupOptimizer(self._custSymGen)

    # ####################################################### #
    # ###################### Data setup ##################### #
    # ####################################################### #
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

    # ####################################################### #
    # ################### Construction helpers ############## #
    # ####################################################### #
    def _checkConfig(self):
        if self._args.model_savedNumGens < 1:
            raise ValueError(
                "CustSymGenTrainer requires an already-discovered basis.  "
                "Please set model_savedNumGens > 0."
            )
        if not self._args.trainTest_checkPntRestore:
            raise ValueError(
                "CustSymGenTrainer requires trainTest_checkPntRestore to point "
                "to the checkpoint folder containing the discovered generators."
            )
        if not (
            self._args.trainTest_custSymGen_fitOriginal or
            self._args.trainTest_custSymGen_fitPerturbed
        ):
            raise ValueError(
                "At least one of trainTest_custSymGen_fitOriginal or "
                "trainTest_custSymGen_fitPerturbed must be True."
            )
        if self._args.model_isSavedGenUnderTr and self._rank == MASTER_PROC:
            print(
                "  +Warning: model_isSavedGenUnderTr=True.  CustSymGenTrainer "
                "will still load model_savedNumGens generators as the frozen "
                "basis; make sure this is intended.",
                flush=True,
            )

    @staticmethod
    def _splitVecFieldName(vecFieldName: str) -> Tuple[str, str]:
        try:
            moduleName, fieldName = vecFieldName.rsplit(".", 1)
        except ValueError as exc:
            raise ValueError(
                "model_custSymGen_vecFieldName must have the form "
                "'<moduleName>.<vectorFieldName>', e.g. "
                "'waveEqn2D_nonTrivVecFi.inversion_X'."
            ) from exc
        if not moduleName or not fieldName:
            raise ValueError(
                "model_custSymGen_vecFieldName must contain non-empty "
                "module and vector-field names."
            )
        return moduleName, fieldName

    def _setupTargetGenerator(self, args, device: torch.device) -> VectorField:
        if self._rank == MASTER_PROC:
            print("\t-Setup target VectorField...", flush=True)
        moduleName, fieldName = CustSymGenTrainer._splitVecFieldName(
            args.model_custSymGen_vecFieldName
        )
        targetGenerator = vecFieldFac(moduleName, fieldName).to(device)
        mu.putInMode(targetGenerator, mc.ModelMode.TESTING)
        return targetGenerator

    def _discoveredModelFile(self, args) -> str:
        return os.path.join(
            self._savedCheckDir,
            args.trainTest_checkPntRestore,
            "model.pth"
        )

    def _setupDiscoveredGenerators(
        self,
        args,
        eqn: Equation,
        device: torch.device
    ) -> Generators:
        if self._rank == MASTER_PROC:
            print("\t-Setup frozen discovered Generators basis...", flush=True)

        numGens    = int(args.model_savedNumGens)
        generators = SymGenTrainer.setupSymGenModel(
            args,
            eqn,
            device,
            numGens,
            rank=self._rank
        )

        modelFile  = self._discoveredModelFile(args)
        regexp     = Generators.symGenStateDictPattern(list(range(numGens)))
        generators = Trainer.loadModel(
            generators,
            device,
            modelFile=modelFile,
            regexp=regexp,
            rank=self._rank,
            worldSize=1
        )
        generators.modelMode = mc.ModelMode.TESTING
        return generators

    def _custSymGenSavedFile(self, args) -> Optional[str]:
        checkPntDir = args.trainTest_custSymGen_checkPntRestore
        if not checkPntDir:
            return None
        savedFile = os.path.join(self._savedCheckDir, checkPntDir, "model.pth")
        if not os.path.isfile(savedFile):
            raise FileNotFoundError(
                f"Could not find CustSymGenerator checkpoint file: {savedFile}"
            )
        return savedFile

    def _setupCustSymGenModel(
        self,
        args,
        eqn: Equation,
        discoveredGenerators: Generators,
        device: torch.device
    ) -> CustSymGenerator:
        if self._rank == MASTER_PROC:
            print("\t-Setup CustSymGenerator model...", flush=True)

        model = CustSymGenerator(
            args.model_custSymGen_name,
            eqn.jetSpace,
            discoveredGenerators
        ).to(device)

        savedFile = self._custSymGenSavedFile(args)
        if savedFile is None:
            return model

        if self._rank == MASTER_PROC:
            print(f"\t-Restoring CustSymGenerator coefficients from {savedFile}...", flush=True)

        if device == torch.device("cpu"):
            saverDevice = device
            mapLocation = device
        else:
            saverDevice = torch.device("cuda:%d" % MASTER_PROC)
            mapLocation = {saverDevice: device}

        model = mu.loadModel(
            savedFile, 
            model, 
            device, 
            mapLocation, 
            isDist=False, 
            printLdW=True if self._rank == MASTER_PROC else False
        )
        return model

    def _setupOptimizer(self, model: nn.Module) -> CustSymGenOptimizer:
        if self._rank == MASTER_PROC:
            print("\t-Setup CustSymGenOptimizer...", flush=True)

        numEpochs = max(1, int(self._args.trainTest_custSymGen_epochs))
        numSteps  = max(1, numEpochs * self.numBatches)
        valSteps  = self.valNumBatches if self._valDataLoader is not None else -1

        optimizer = CustSymGenOptimizer(
            model,
            self._targetGenerator,
            numEpochs,
            numSteps,
            valSteps=valSteps,
            optimMode=OptimMode.TRAINING, # Initial 'OptimMode'
            optims=self._args.trainTest_optims,
            learningRate=self._args.trainTest_learningRate,
            hasScheduler=self._args.trainTest_hasScheduler,
            pctStart=self._args.trainTest_pctStart,
            divFactor=self._args.trainTest_divFactor,
            finalDivFactor=self._args.trainTest_finalDivFactor,
            isScalingOn=self._args.trainTest_isScalingOn,
            isParetoOn=[False], # TODO: Make it config
            paretoWarmup=[-1], # TODO: Make it config
            schVerbose=self._args.trainTest_schVerbose,
            initT=self._args.trainTest_initT,
            smoothing=self._args.trainTest_smoothing,
            isSimpleBenchmarkOn=self._args.trainTest_isSimpleBenchmarkOn,
            device=self._device,
            bookKeeping=self._bk,
            evalOrder=self._args.model_custSymGen_evalOrder,
            fitOriginal=self._args.trainTest_custSymGen_fitOriginal,
            fitPerturbed=self._args.trainTest_custSymGen_fitPerturbed,
            basisIsSymbolic=self._args.model_custSymGen_basisIsSymbolic, 
            isUnnormalized=self._args.model_custSymGen_isUnnormalized,
            eps=self._args.trainTest_custSymGen_eps,
            lstsqRCond=self._args.trainTest_custSymGen_lstsqRCond,
            svdRelTol=self._args.trainTest_custSymGen_svdRelTol,
            ridge=self._args.trainTest_custSymGen_ridge,
            adamBetas=self._args.trainTest_adamBetas,
            weightDecay=self._args.trainTest_weightDecay
        )
        return optimizer

    # ####################################################### #
    # ###################### Diagnostics #################### #
    # ####################################################### #
    @staticmethod
    def _scalarForLog(value) -> str:
        if value is None:
            return "None"
        if torch.is_tensor(value):
            if value.numel() == 1:
                return f"{value.detach().cpu().item():.12e}"
            return str(value.detach().cpu().tolist())
        if isinstance(value, float):
            return f"{value:.12e}"
        return str(value)

    @staticmethod
    def _sanitizeName(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_#.+-]+", "_", name.replace(".", "x"))

    def _formatLSTSDiagnostics(self, diag: Dict[str, torch.Tensor], title: str) -> str:
        coeff = diag.get("coeff", None)
        coeffLines = ""
        if torch.is_tensor(coeff):
            coeffCPU    = coeff.detach().cpu().reshape(-1)
            coeffLines += f"\t-coeff shape: {tuple(coeffCPU.shape)}\n"
            coeffLines += f"\t-coeff: {coeffCPU.tolist()}\n"

        msg  = f"{title}\n"
        msg += f"\t-relRMS: {CustSymGenTrainer._scalarForLog(diag.get('relRMS'))}\n"
        msg += f"\t-cosSim: {CustSymGenTrainer._scalarForLog(diag.get('cosSim'))}\n"
        msg += f"\t-absRMS: {CustSymGenTrainer._scalarForLog(diag.get('absRMS'))}\n"
        msg += f"\t-targetRMS: {CustSymGenTrainer._scalarForLog(diag.get('targetRMS'))}\n"
        msg += f"\t-approxRMS: {CustSymGenTrainer._scalarForLog(diag.get('approxRMS'))}\n"
        msg += f"\t-coeffNorm: {CustSymGenTrainer._scalarForLog(diag.get('coeffNorm'))}\n"
        msg += f"\t-rank: {CustSymGenTrainer._scalarForLog(diag.get('rank'))}\n"
        msg += f"\t-conditionNumber: {CustSymGenTrainer._scalarForLog(diag.get('conditionNumber'))}\n"
        msg += f"\t-numRows/numCols: {CustSymGenTrainer._scalarForLog(diag.get('numRows'))} / "
        msg += f"{CustSymGenTrainer._scalarForLog(diag.get('numCols'))}\n"
        msg += f"\t-ridge: {CustSymGenTrainer._scalarForLog(diag.get('ridge'))}\n"
        msg += coeffLines
        return msg

    def _validateFittedSpan(self, costNames: List[str], cnstNames: List[str]):
        if self._valDataLoader is None:
            return None

        self._logFile.write(
            f"{'-'*50}\n"
            f"Starting validation for CustSymGenerator span fit...\n"
        )
        self._logFile.flush()

        oldMode                   = self._optimizer.optimMode
        self._optimizer.optimMode = OptimMode.VALIDATION

        valCost = self._validationLoop(
            self._optimizer, 
            CUST_SYMGEN_VALID_COST, 
            costNames, 
            cnstNames
        )

        validDiag = self._optimizer.evaluateLeastSquares(
            self._valDataLoader
        )
        self._logFile.write(
            self._formatLSTSDiagnostics(
                validDiag,
                "Global diagnostics on held-out validation data:"
            )
        )
        self._logFile.flush()

        # WARNING: Reset the mode after calls to all validation related routines, b/c the 
        # cache queried for discovered generators is determined by the 'optimMode'
        self._optimizer.resetOptimStats(optimMode=OptimMode.VALIDATION)
        self._optimizer.optimMode = oldMode

        return valCost, validDiag

    def _saveCustSymGenCheckPoint(self, optimizer: CustSymGenOptimizer):
        if self._rank != MASTER_PROC:
            return

        targetName  = CustSymGenTrainer._sanitizeName(self._args.model_custSymGen_vecFieldName)
        prefix      = CustSymGenTrainer._sanitizeName(self._modelPrefix)
        checkPntDir = f"{prefix}_{targetName}"

        self._logFile.write(f"  Saving CustSymGenerator checkpoint into: {checkPntDir}...\n")
        self._logFile.flush()
        self._makeCheckPoint(checkPntDir, optimizer)
        self._lastSavedModel = checkPntDir
        self._logFile.write("  Saving completed!\n")
        self._logFile.flush()

    # ######################################################### #
    # ###################### Training phase ################### #
    # ######################################################### #
    def _doInitializeTraining(self):
        numLSTSQBatches = (
            self._numBatches if self._maxLSTSQBatches is None 
            else self._maxLSTSQBatches
        )

        # Pre-evaluate discovered generators for faster-cache access
        self._optimizer.addCache(OptimMode.TRAINING, self._dataLoader)
        if self._valDataLoader is not None:
            self._optimizer.addCache(OptimMode.VALIDATION, self._valDataLoader)

        # Log training statistics
        self._logFile.write(
            f"The constant-span test for target VectorField "
            f"{self._targetGenerator.name} is starting...\n"
            f"\t-discoveredCheckPntRestore: {self._discoveredCheckPntRestore}\n"
            f"\t-model_savedNumGens: {self._args.model_savedNumGens}\n"
            f"\t-evalOrder: {self._args.model_custSymGen_evalOrder}\n"
            f"\t-fitOriginal: {self._args.trainTest_custSymGen_fitOriginal}\n"
            f"\t-fitPerturbed: {self._args.trainTest_custSymGen_fitPerturbed}\n"
            f"\t-isUnnormalized: {self._args.model_custSymGen_isUnnormalized}\n"
            f"\t-ridge: {self._args.trainTest_custSymGen_ridge}\n"
            f"\t-numLSTSQBatches: {numLSTSQBatches}\n"
        )
        self._logFile.flush()

    def _doTrain(self):
        costNames = list(self._optimizer.costFuncs.keys())
        cnstNames = list(self._optimizer.constraints.keys())

        # Put the 'optimizer' in training mode for proper processing of internal data by 'optimizer'
        self._optimizer.optimMode = OptimMode.TRAINING

        print("  +Solving global constant-coefficient least-squares system...", flush=True)

        trainDiag = self._optimizer.solveLeastSquares(
            self._dataLoader, 
            maxBatches=self._maxLSTSQBatches, 
            setCoeff=True,
            forceCPU=self._args.trainTest_custSymGen_forceCPU
        )
        self._lastTrainDiag = trainDiag

        msg = self._formatLSTSDiagnostics(
            trainDiag,
            "Global least-squares diagnostics on training/anchor data:"
        )
        self._logFile.write(msg + "\n")
        self._logFile.flush()
        (
            self._lastValidCost, 
            self._lastValidDiag
        ) = self._validateFittedSpan(costNames, cnstNames)

        # Call it to notify the 'optimizer' to clean/reset its internal state; 
        # regardless of our 'irregular' training mode.
        self._optimizer.endEpoch(logFile=self._logFile)

        relRMS          = trainDiag["relRMS"].detach().item()
        self._isSuccess = bool(relRMS < self._args.trainTest_custSymGen_tolHalt)
        if self._isSuccess:
            self._saveCustSymGenCheckPoint(self._optimizer)

    def _doFinalizeTraining(self, start: datetime, end: datetime):
        status = "SUCCESS" if self._isSuccess else "NOT below tolerance"
        self._logFile.write(
            f"The constant-span test for target VectorField {self._targetGenerator.name} "
            f"is completed in {end-start}.\n"
            f"\t-status: {status}\n"
            f"\t-tolHalt: {self._args.trainTest_custSymGen_tolHalt}\n"
        )
        if self._lastSavedModel:
            self._logFile.write(f"\t-savedCheckPnt: {self._lastSavedModel}\n")
        self._logFile.flush()

    # ################################################################# #
    # ######### torch-style state saving/restoring utilities ########## #
    # ################################################################# #
    def _extra_state_dict(self) -> dict:
        return {
            "discoveredCheckPntRestore": self._discoveredCheckPntRestore,
            "isSuccess": bool(self._isSuccess),
            "lastSavedModel": self._lastSavedModel,
        }

    def _load_extra_state_dict(self, state: dict, strict: bool = True) -> None:
        if strict:
            for key in ["discoveredCheckPntRestore", "isSuccess", "lastSavedModel"]:
                if key not in state:
                    raise KeyError(f"Missing CustSymGenTrainer state key: {key}")

        if "discoveredCheckPntRestore" in state:
            self._discoveredCheckPntRestore = state["discoveredCheckPntRestore"]
        if "isSuccess" in state:
            self._isSuccess = bool(state["isSuccess"])
        if "lastSavedModel" in state:
            self._lastSavedModel = state["lastSavedModel"]

    # ######################################################### #
    # #################### Public properties ################## #
    # ######################################################### #
    @property
    def targetGenerator(self) -> VectorField:
        return self._targetGenerator

    @property
    def discoveredGenerators(self) -> Generators:
        return self._discoveredGens

    @property
    def custSymGen(self) -> CustSymGenerator:
        return self._custSymGen

    @property
    def optimizer(self) -> CustSymGenOptimizer:
        return self._optimizer

    @property
    def lastTrainDiagnostics(self):
        return self._lastTrainDiag

import copy
import os
import shutil
from datetime import datetime
from abc import ABC, abstractmethod
from typing import List
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from disNonTriSym.eqn.eqn_mapping import EQN_MAPPING
from disNonTriSym.data.base_dataset import BaseDataset
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.data import data_utils as du
from disNonTriSym.model import model_utils as mu
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode
from disNonTriSym.trainTest import trainTest_utils as tu

MASTER_PROC = 0

class Trainer(ABC):
    """
    Trains the custom one-parameter model against a target canonical symmetry generator.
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
        self._args      = args
        self._device    = device
        self._rank      = rank
        self._worldSize = worldSize
        if rank == MASTER_PROC:
            print("-"*50)
            print(
                f"  +Device: {device}\n"
                f"  +World Size: {worldSize}"
            )
            print("-"*50)
        # 1-) Prepare essentials
        (
            self._saveDir,
            self._savedCheckDir, 
            sampleFolder, 
            logFileName, 
            self._modelPrefix
        ) = self._setupPaths(args)
        (self._logFile, self._bk) = self._setupLogAndBK(logFileName)
        # Prepare the equation object that will be 'singleton' across the 
        # entire training process
        self._eqn = EQN_MAPPING[args.eqn_eqnName](args)
        # 2-) Set up dataloader object
        (
            self._sampler, 
            self._dataLoader, 
            self._valDataLoader
        ) = self._setupDataGenerator(args, sampleFolder)
        # 3-) Class fields that could be used internally
        self._lastSavedModel = None
        if args.trainTest_checkPntRestore:
            self._lastSavedModel = args.trainTest_checkPntRestore
        self._numBatches = len(self._dataLoader)
        self._numSamples = len(self._dataLoader.dataset)
        self._smplrEpoch = 0
        if self._valDataLoader:
            self._valNumBatches = len(self._valDataLoader)
            self._valNumSamples = len(self._valDataLoader.dataset)

    def _setupPaths(self, args):
        if self._rank == MASTER_PROC:
            print(f'\t-Setup Paths...', flush=True)

        saveDir       = os.path.join(args.mainDir, args.trainTest_saveDir)
        savedCheckDir = os.path.join(args.mainDir, args.trainTest_checkPntDir)
        sampleFolder  = os.path.join(args.mainDir, args.data_sampleFolder)
        logFileName   = os.path.join(saveDir, args.trainTest_logFile)
        modelPrefix   = args.model_prefix

        if self._rank == MASTER_PROC:
            os.makedirs(saveDir, exist_ok=True)
            os.makedirs(savedCheckDir, exist_ok=True)

        return (
            saveDir,
            savedCheckDir,
            sampleFolder,
            logFileName,
            modelPrefix
        )

    def _setupLogAndBK(self, logFileName: str):
        if self._rank == MASTER_PROC:
            print(f'\t-Setup Log and BookKeeping...', flush=True)
            logFile = open(logFileName, 'w')
        else:
            logFile = None
        bk = BookKeeping()
        return (logFile, bk)

    @abstractmethod
    def _createDataset(self, sampleFolder: str) -> BaseDataset:
        raise NotImplementedError("'_createDataset' method should be overridden by subclasses")

    @abstractmethod
    def _createValDataset(self, sampleFolder: str) -> BaseDataset:
        raise NotImplementedError("'_createValDataset' method should be overridden by subclasses")

    def _setupDataGenerator(self, args, sampleFolder: str):
        if self._rank == MASTER_PROC:
            print(f'\t-Setup DataGenerator...', flush=True)
        dataset = self._createDataset(sampleFolder)
        sampler, dataLoader = BaseDataset.createDataLoader(
            dataset, 
            args.data_batchSize, 
            shuffle=args.data_shuffle, 
            rank=self._rank, 
            worldSize=self._worldSize,
            dropLast=args.data_dropLast
        )
        if args.data_validFileName:
            valDataset       = self._createValDataset(sampleFolder)
            _, valDataLoader = BaseDataset.createDataLoader(
                valDataset, 
                args.data_batchSize, 
                shuffle=False, 
                rank=self._rank, 
                worldSize=self._worldSize, 
                dropLast=args.data_dropLast
            )
        else:
            valDataLoader = None
        return (sampler, dataLoader, valDataLoader)
    # ################################################# #
    # #####################Helpers##################### #
    # ################################################# #
    def _logCC(
        self, 
        msg: str, 
        logSteps: int, 
        optimizer: Optimizer, 
        costNames: List[str], 
        cnstNames: List[str]
    ):
        optimMode = optimizer.optimMode
        for co in costNames:
            co = Optimizer.getObjBKName(optimMode, co)
            v  = self._bk.getEntry(co)
            if v is None:
                continue
            v    = v[-logSteps:]
            zIdx = v == 0.
            if torch.all(zIdx):
                msg += f"\t-{co}: N/A \n"
            else:
                v    = v[zIdx.logical_not()]
                msg += f"\t-{co}: {v.mean().item()}\n"
        for ct in cnstNames:
            cn  = Optimizer.getObjBKName(optimMode, ct)
            cnl = Optimizer.getObjBKName(
                optimMode, 
                ct, 
                isScaled=optimizer.isScalingOnForCC(ct) and optimMode == OptimMode.TRAINING, 
                isPenalized=True
            )
            v = self._bk.getEntry(cn)
            if v is None:
                continue
            v    = v[-logSteps:]
            vl   = self._bk.getEntry(cnl)
            vl   = vl[-logSteps:]
            zIdx = v == 0.
            if torch.all(zIdx):
                msg += f"\t-{cn}: N/A \n"
            else:
                v    = v[zIdx.logical_not()]
                vl   = vl[zIdx.logical_not()]
                msg += f"\t-{cn}: {v.mean().item()} / {vl.mean().item()}\n"
        return msg

    def _logStep(
        self, 
        optimizer: Optimizer, 
        logSteps: int, 
        numBatches: int, 
        step: int, 
        costNames: List[str], 
        cnstNames: List[str], 
        numEpochs: int= -1, 
        epoch: int= -1
    ):
        """
        @note If 'optimizer.optimizerDict[optimGrpName].step()' is not called for any 'optimGrp', then 
            this will print out nothing for 'OptimMode.TRAINING'.
        """
        (costs, numSteps) = optimizer.getNonZeroOptimStats()
        if not (
            self._rank == MASTER_PROC and 
            logSteps > 0 and 
            step % logSteps == 0 and 
            numSteps.numel() > 0 
        ):
            return
        optimMode = optimizer.optimMode
        avgCost   = (costs / numSteps).mean()
        if optimMode != OptimMode.TRAINING:
            msg  = f"Step [{step}/{numBatches}]: "
        else:
            msg  = f"Epoch-[{epoch}/{numEpochs}], Step [{step}/{numBatches}]: "
        msg += f"  Avg cost: {avgCost}\n"
        msg  = self._logCC(
            msg, 
            logSteps, 
            optimizer, 
            costNames, 
            cnstNames
        )
        self._logFile.write(msg+"\n")
        self._logFile.flush()    

    def _aggAvgTrainingValidCost(self, costNames: List[str], cnstNames: List[str]):
        """
        Aggregates average training and validation costs since the last validation 
        process. It uses the "pure form" of every cost and constraint for the training 
        phase.
        # TODO: Do the training cost reduction across all processes, if #proc > 1.
        @note Call only after the validation phase is completed.
        """
        lastNumSamples = self._args.trainTest_validStep * self._numBatches
        ccDict         = {}
        for i, cn in enumerate(costNames+cnstNames):
            bkName = Optimizer.getObjBKName(OptimMode.TRAINING, cn)
            cc     = self._bk.getEntry(bkName)
            if cc is None: # Could be empty due to no-execution of that cost/const
                ccDict[cn] = torch.tensor(0., device=self._device)
            cc   = cc[-lastNumSamples:]
            zIdx = cc <= 0.
            if torch.all(zIdx):
                ccDict[cn] = torch.tensor(0., device=self._device)
            else:
                cc         = cc[zIdx.logical_not()]
                ccDict[cn] = cc.mean().item()

            bkName = Optimizer.getObjBKName(OptimMode.VALIDATION, cn)
            cc     = self._bk.getEntry(bkName)[-self._valNumBatches:]
            zIdx   = cc <= 0.
            if not torch.all(zIdx):
                cc         = cc[zIdx.logical_not()]
                ccDict[cn] = (ccDict[cn] + cc.mean()).item() / 2.0

        return ccDict

    def _findEqnRank(self):
        """
        Calculates the rank of the differential equation system. Call it after this 
        class' constructor is called!
        Returns:
            (int): Rank of the differential equation system only if it is of maximal rank
        @note Could be used only if the dataset contains prolonged graph of a solution
        """
        z = next(iter(self._dataLoader))
        z = du.undoDistPadding(z, dim=0)
        z = du.elimUnproc(z).to(self._device) # (B, D)
        (_, isMaximal, rank) = self._eqn.rank(z) # (bool, (B))
        if not isMaximal:
            raise RuntimeError(
                f"Please eliminate samples, where the solution manifold is" 
                f"not of maximal rank"
            )
        return rank[0].item()

    def _saveTheBestChkPnt(self, optimizer: Optimizer, epoch: int, suffix: str=''):
        if self._rank == MASTER_PROC:
            # Remove the last saved checkpnt
            # The base Trainer replaces the complete previous best-checkpoint directory.
            # Sequential symmetry discovery requires cumulative/per-generator checkpoint
            # retention and therefore overrides this method in SymGenTrainer.
            if self._lastSavedModel:
                checkPntDir = os.path.join(self._savedCheckDir, self._lastSavedModel)
                if os.path.exists(checkPntDir):
                    shutil.rmtree(checkPntDir)
            # Prepare the new checkpnt name
            if suffix:
                lastSavedModel = f'{self._modelPrefix}_{suffix}_{epoch}'
            else:
                lastSavedModel = f'{self._modelPrefix}_{epoch}'
            # Save the checkpnt
            self._logFile.write(f'  Saving the best checkpnt into: {lastSavedModel}...\n')
            self._logFile.flush()
            self._makeCheckPoint(lastSavedModel, optimizer)
            self._lastSavedModel = lastSavedModel
            self._logFile.write(f'  Saving completed!\n')
            self._logFile.flush()
            # Broadcast the name to othe processes
            tu.broadcastStr(
                self._rank, 
                val=lastSavedModel, 
                masterProc=MASTER_PROC, 
                device=self._device
            )
        else:
            self._lastSavedModel = tu.broadcastStr(
                self._rank, 
                masterProc=MASTER_PROC, 
                device=self._device
            )

    @staticmethod
    def loadModel(
        model: nn.Module, 
        device: torch.device, 
        modelFile: str=None, 
        regexp: str=None, 
        rank: int=MASTER_PROC, 
        worldSize: int=1
    ):
        if not modelFile:
            if worldSize > 1:
                ###################################################
                # Note that; DDP does not handle forward and      #
                # backward hooks properly. However, in the case   #
                # of a SINGLE GPU per process, hooks are handled  #
                # as expected:                                    #
                # https://github.com/pytorch/pytorch/issues/35191 #
                ###################################################
                # Note, you cannot change the model after you wrap it with DDP
                model = DDP(
                    model, 
                    device_ids=[rank], # single GPU per process
                    output_device=None # By default equal to 'rank'
                )
            return model

        if device == torch.device('cpu'):
            saverDevice = device
            mapLocation = device
        else:
            saverDevice = torch.device('cuda:%d' % MASTER_PROC)
            mapLocation = { saverDevice : device }

        model = mu.loadModel(
            modelFile,
            model, 
            device, 
            mapLocation, 
            isDist=worldSize > 1, 
            regexp=regexp, 
            printLdW=True if rank == MASTER_PROC else False
        )

        return model

    # ########################################################## #
    # ######################Training phase###################### #
    # ########################################################## #
    def _doInitializeTraining(self):
        pass

    def _initializeTraining(self):
        # Prepare the main loop
        self._doInitializeTraining()
        # Record the 'start' date
        start = datetime.now()
        return start

    def train(self):
        if self._rank == MASTER_PROC:
            start = self._initializeTraining()
        self._doTrain()
        if self._rank == MASTER_PROC:
            self._finalizeTraining(start)

    def _validationLoop(
        self, 
        optimizer: Optimizer, 
        validCostName: str, 
        costNames: List[str], 
        cnstNames: List[str]
    ):
        """
        The common validation loop for any type of training.
        TODO: Add distributed env support to synchronize.
        """
        assert (
            optimizer.optimMode == OptimMode.VALIDATION
        ), "Optimizer should be set to validation mode before calling _validationLoop"
        for i, z in enumerate(self._valDataLoader):
            # Remove unnecessary padding for DistributedSampler 
            # and eliminate data filtration
            z = du.undoDistPadding(z, dim=0).to(self._device) # (B, D+1)
            optimizer(z)
            self._logStep(
                optimizer, 
                self._args.trainTest_valLogStep, 
                self._valNumBatches, 
                i+1, 
                costNames, 
                cnstNames, 
            )
        (costs, numSteps) = optimizer.getNonZeroOptimStats()
        if numSteps.numel() > 0:
            valCost = (costs / numSteps).mean()
        else:
            raise ValueError("!!Validation does not produce any cost/cnst!!")
        self._bk.addRunningEntry(validCostName, valCost)
        return valCost

    @abstractmethod
    def _doTrain(self):
        raise NotImplementedError("'_doTrain' method should be overridden by subclasses")

    def _finalizeTraining(self, start):
        # First record the  'end' time
        end = datetime.now()
        # Finalize the training
        self._doFinalizeTraining(start, end)

    def _doFinalizeTraining(self, start, end):
        pass

    # ########################################################## #
    # #####################Class Properties##################### #
    # ########################################################## #
    @property
    def lastSavedModel(self):
        return self._lastSavedModel

    @property
    def numBatches(self):
        return self._numBatches

    @property
    def valNumBatches(self):
        return self._valNumBatches

    @property
    def smplrEpoch(self):
        return self._smplrEpoch

    # ################################################################## #
    # ############# checkpoint saving/restoring utilities ############## #
    # ################################################################## #
    @torch.no_grad()
    def _makeCheckPoint(self, checkPntDir: str, optimizer: Optimizer):
        if self._rank != MASTER_PROC:
            return

        # Sub-folder absolute path to save the current checkpoint
        print(f"  +Saving a checkpnt into folder: {checkPntDir}...", flush=True)
        checkPntDir = os.path.join(self._savedCheckDir, checkPntDir)
        os.makedirs(checkPntDir, exist_ok=True)

        # 1-) Capture random generator state
        rngState = tu.captureRngState()
        torch.save(rngState, os.path.join(checkPntDir, "rng.pth"))

        # 2-) Capture model state
        mu.saveModel(optimizer.model, os.path.join(checkPntDir, "model.pth"))

        # 3-) Capture optimizer state
        optimState = optimizer.state_dict()
        optimDict  = copy.deepcopy(optimState)
        torch.save(optimDict, os.path.join(checkPntDir, "optimizer.pth"))

        # 4-) Capture trainer state
        trainerState = self.state_dict()
        trainerDict  = copy.deepcopy(trainerState)
        torch.save(trainerDict, os.path.join(checkPntDir, "trainer.pth"))

        # 5-) Capture bookkeeping state
        self._bk.save(os.path.join(checkPntDir, "bk.pth"))

    @torch.no_grad()
    def _restoreCheckPoint(
        self,
        checkPntDir: str,
        optimizer: Optimizer,
        regexp: str = None, 
        isLoadOnlyModel: bool=False
    ):
        if self._rank == MASTER_PROC:
            print(f"  +Restoring a checkpnt from folder: {checkPntDir}...", flush=True)

        checkPntDir = os.path.join(self._savedCheckDir, checkPntDir)

        # 1-) Restore random generator state; even if 'isLoadOnlyModel' is set to True, 
        # b/c user will want to initialize its modules with the RNG's last state, right 
        # before checkpnt-saving occurs.
        rngState = torch.load(os.path.join(checkPntDir, "rng.pth"), weights_only=False)
        tu.restoreRngState(rngState)

        # 2-) Restore model state into the optimizer's current model object
        model = Trainer.loadModel(
            optimizer.model,
            self._device,
            modelFile=os.path.join(checkPntDir, "model.pth"),
            regexp=regexp,
            rank=self._rank,
            worldSize=self._worldSize
        )
        optimizer.updateModel(model)

        if isLoadOnlyModel:
            return optimizer

        # 3-) Restore optimizer state
        optimState = torch.load(os.path.join(checkPntDir, "optimizer.pth"), weights_only=False)
        optimizer.load_state_dict(optimState, strict=True)

        # 4-) Restore trainer state
        trainerState = torch.load(os.path.join(checkPntDir, "trainer.pth"), weights_only=False)
        self.load_state_dict(trainerState, strict=True)

        # 5-) Restore bookkeeping state
        self._bk.load(os.path.join(checkPntDir, "bk.pth"))

        return optimizer

    # ################################################################# #
    # ######### torch-style state saving/restoring utilities ########## #
    # ################################################################# #
    def _extra_state_dict(self) -> dict:
        """
        Hook for subclass-specific trainer state.
        """
        return {}

    def _load_extra_state_dict(self, state: dict, strict: bool = True) -> None:
        """
        Hook for restoring subclass-specific trainer state.
        """
        return None

    @torch.no_grad()
    def state_dict(self) -> dict:
        state = {
            "smplrEpoch": int(self._smplrEpoch), 

            "extra": self._extra_state_dict()
        }
        return state

    @torch.no_grad()
    def load_state_dict(self, state: dict, strict: bool = True) -> None:

        self._smplrEpoch = int(state["smplrEpoch"])

        self._load_extra_state_dict(
            state.get("extra", {}),
            strict=strict
        )

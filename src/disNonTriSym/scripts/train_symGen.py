import enum
import os
import torch
import torch.multiprocessing as mp
import torch.distributed as dist

from disNonTriSym.config.config_mgr import ConfigMgr
from disNonTriSym.config.eqn_conf import EqnConf
from disNonTriSym.config.data_conf import DataConf
from disNonTriSym.config.model_conf import ModelConf
from disNonTriSym.config.trainTest_conf import TrainTestConf, TrainMode
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.trainTest.cust_symGen_trainer import CustSymGenTrainer
from disNonTriSym.trainTest import trainTest_utils as tu


def singleNodeTrain(rank, args, worldSize, backend):
    """
    Training in a single node multi-processing env.
    """
    # torch.autograd.set_detect_anomaly(True)
    device = torch.device(
        f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    )
    if device.type == 'cpu':
        tu.initDistProc(rank, worldSize, backend='gloo')
    else:
        tu.initDistProc(rank, worldSize, backend=backend)
    tu.setRandomSeeds(args.trainTest_randomSeed) # Use the same seed across all processes
    # torch.use_deterministic_algorithms(True)
    try:
        trainMode = TrainMode(args.trainTest_trainMode) # Will throw-exception on invalid value
        # Create the trainer
        if trainMode == TrainMode.SYMGEN_TRAIN:
            trainer = SymGenTrainer(
                args, 
                device=device, 
                rank=rank, 
                worldSize=1 # TODO: Replace with 'worldSize', when supported
            )
        elif trainMode == TrainMode.CUST_SYMGEN_TRAIN:
            # TODO: No distributed system is supported in the current implementation.
            trainer = CustSymGenTrainer(
                args, 
                device=device, 
                rank=rank, 
                worldSize=1
            )
        # Train
        trainer.train()
    finally:
        dist.destroy_process_group()

def main(args):
    # Set env variables for processeses to communicate
    os.environ['MASTER_ADDR'] = args.dist_masterAddress
    os.environ['MASTER_PORT'] = args.dist_masterPort
    mp.spawn(
        singleNodeTrain, 
        nprocs=args.dist_worldSize, 
        args=(args, args.dist_worldSize, args.dist_backend)
    )

if __name__ == '__main__':
    # Prepare configuration
    trainTestParser = ConfigMgr(parserDescr="Parser for training-models-management")
    trainTestParser.addConfig(EqnConf())
    trainTestParser.addConfig(DataConf())
    trainTestParser.addConfig(ModelConf())
    trainTestParser.addConfig(TrainTestConf())
    args = trainTestParser.prepInpArgs()
    print("*** Config options for Training-Models Management:", flush=True)
    print(str(trainTestParser))
    configFileName = os.path.join(
        args.mainDir, 
        args.trainTest_saveDir, 
        args.trainTest_configFile
    )
    print(f"Config file is saved into {configFileName}")
    trainTestParser.saveConfig(configFileName)
    main(args)

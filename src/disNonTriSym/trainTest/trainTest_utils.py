from io import TextIOBase
import numpy as np
import random
import torch
import torch.distributed as dist


def setRandomSeeds(randomSeed=0):
    torch.manual_seed(randomSeed)
    torch.cuda.manual_seed_all(randomSeed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    np.random.seed(randomSeed)
    random.seed(randomSeed)

def captureRngState():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": None,
    }

    if torch.cuda.is_available():
        state["torch_cuda"] = [
            s.clone() for s in torch.cuda.get_rng_state_all()
        ]

    return state

def restoreRngState(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if (
        torch.cuda.is_available()
        and state["torch_cuda"] is not None
    ):
        torch.cuda.set_rng_state_all(state["torch_cuda"])

    print("  +RNG state is successfully restored!")

def strToTensor(inp, device):
    asciiRep  = [ord(c) for c in inp]
    strTensor = torch.tensor(asciiRep, dtype=torch.int32)
    return strTensor.to(device)

def tensorToStr(strTensor):
    asciiRep = strTensor.to('cpu')
    inp      = ''.join(chr(i) for i in asciiRep.tolist())
    return inp

def broadcastStr(
    proc: int, 
    val: str='', 
    masterProc: int=0, 
    device: torch.device=torch.device('cpu')
):
    if proc == masterProc:
        strTensor = strToTensor(val, device)
        strLen    = torch.tensor(strTensor.size(0), dtype=torch.int32).to(device)
        dist.broadcast(strLen, masterProc)
        dist.broadcast(strTensor, masterProc)
    else:
        strLen = torch.tensor(0, dtype=torch.int32).to(device)
        dist.broadcast(strLen, masterProc)
        if strLen.item() > 0:
            strTensor = torch.zeros(
                strLen.item(), 
                dtype=torch.int32
            ).to(device)
            dist.broadcast(strTensor, masterProc)
            val = tensorToStr(strTensor)
            return val
        else:
            raise ValueError(f"Process#{proc} cannot receive the string!")

def initDistProc(rank, worldSize, backend='nccl'):

    dist.init_process_group(
        backend=backend, 
        init_method='env://', 
        world_size=worldSize, 
        rank=rank
    )
    # Set default floating-point precision
    torch.set_default_dtype(torch.double)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32       = False
    torch.set_printoptions(
        precision=4, 
        sci_mode=True
    )

def writeLog(logFile: TextIOBase, message: str) -> None:
    logFile.write(message)
    if not message.endswith("\n"):
        logFile.write("\n")
    logFile.flush()

from dataclasses import dataclass, field
from typing import List
import numpy as np
import torch
from torch.utils.data import DataLoader

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.data import data_utils as du
from disNonTriSym.model.vector_field import VectorField


@dataclass
class CacheArg:
    cacheID: int = field(
        default  = -1, 
        metadata = {
            "help": "Requested cache id"
        }
    )
    activeIdxList: torch.Tensor = field(
        default  = None, 
        metadata = {
            "help": "Requested sample idx list"
        }
    )

class CachedVectorField(VectorField):
    def __init__(
        self, 
        name: str, 
        jetSpace: JetSpace, 
        rescaleParam: torch.Tensor=None
    ):
        super().__init__(name, jetSpace, rescaleParam)
        self._cacheDict  = {}
        self._cacheOrder = {}
        self._cachePos   = {}

    def forward(
        self, 
        points: torch.Tensor, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        cacheArg: CacheArg=None, 
        **kwargs
    ):
        if cacheArg is None or not self.hasCache(cacheArg.cacheID):
            return super().forward(
                points, 
                evalOrder=evalOrder, 
                isEnforceGen=isEnforceGen, 
                isComputePrCndNum=isComputePrCndNum, 
                isUnnormalized=isUnnormalized, 
                cacheArg=cacheArg, 
                **kwargs
            ) # (B, D)
        # Read from the cache
        evalOrder = self.jetSpace.order if evalOrder < 0 else evalOrder
        assert self._cacheOrder[cacheArg.cacheID] >= evalOrder, \
        (
            f"'evalOrder' cannot be greater than 'cacheOrder': \n"
            f"  cacheOrder / evalOrder: {self._cacheOrder[cacheArg.cacheID]} / {evalOrder}"
        )
        assert not (cacheArg.activeIdxList is None), \
        (
            "'activeIdxList' of the cache argument cannot be empty!"
        )

        cache    = self._cacheDict[cacheArg.cacheID]  # (S, D)
        cachePos = self._cachePos[cacheArg.cacheID]   # (maxID+1,)
        activeIdxList = cacheArg.activeIdxList.to(
            device=cachePos.device,
            dtype=torch.long
        )
        cacheIdx = cachePos[activeIdxList]            # (B, )
        assert (cacheIdx >= 0).all(), \
        (
            "Some requested active indices are missing from the cache!"
        )
        result = cache[cacheIdx, ...]                 # (B, D)

        if evalOrder == self._cacheOrder[cacheArg.cacheID]:
            return result
        else:
            D_o    = np.sum(self.jetSpace.numCoords[0:evalOrder+2])
            result = result[..., 0:D_o]
            return result

    # ####################################################################### #
    # ##############################Caching-API############################## #
    # ####################################################################### #
    def addCache(
        self, 
        cacheID: int, 
        dataLoader: DataLoader, 
        isUnnormalized: bool=False, 
        device: torch.device=torch.device('cpu')
    ):
        assert not cacheID in self._cacheDict, \
        (
            f"CacheID#{cacheID} already exists!"
        )
        msg = (
            f"Caching vector field '{self.name}'...\n"
            f"  -Cache ID                : {cacheID}\n"
            f"  -Evaluation order        : {self.jetSpace.order}\n"
            f"  -Total number of samples : {len(dataLoader.dataset)}"
        )
        print(msg, flush=True)
        cache     = []
        idxList   = []
        for batch in dataLoader:
            points = batch[0] if isinstance(batch, (tuple, list)) else batch
            # Evaluate prolonged symmetry generators at the sample dataset
            points = du.undoDistPadding(points, dim=0).to(device) # (B, D+1)
            idx    = points[:, 0] # (B,)
            points = du.undoIdxDimension(points) # (B, D)
            # We might have both original and perturbed datasets
            result = self(points, evalOrder=self.jetSpace.order, isUnnormalized=isUnnormalized) # (B, D)
            # Add result to the cache dictionary
            cache.append(result.detach()) # (B, D)
            idxList.append(idx) # (B,)
        self._cacheDict[cacheID]  = torch.concatenate(cache, dim=0) # (S, D)
        self._cacheOrder[cacheID] = self.jetSpace.order
        # Build idx in order to access cached items in the order requested by incoming 'batch'
        idxList = torch.concatenate(idxList, dim=0).to(torch.long) # (S,)
        assert torch.unique(idxList).numel() == idxList.numel(), \
        (
            "Cache idxList contains duplicate sample indices!"
        )
        self._cachePos[cacheID] = du.buildIdx(idxList)
        print("-" * 50)

    def removeCache(self, cacheID: int=None):
        if cacheID is None:
            self._cacheDict.clear()
            self._cacheOrder.clear()
            self._cachePos.clear()
        else:
            self._cacheDict.pop(cacheID, None)
            self._cacheOrder.pop(cacheID, None)
            self._cachePos.pop(cacheID, None)

    def hasCache(self, cacheID: int):
        return cacheID in self._cacheDict

    def cacheOrder(self, cacheID: int):
        return self._cacheOrder[cacheID]

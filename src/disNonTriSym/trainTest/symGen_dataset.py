import enum
from functools import wraps
import numpy as np
import torch

from disNonTriSym.eqn.equation import Equation
from disNonTriSym.data import data_utils as du
from disNonTriSym.data.base_dataset import BaseDataset


class SymGenDataType(enum.Enum):
    ORIGINAL = 'Original'
    NOISY    = 'Noisy'

class SymGenDataset(BaseDataset):
    """
    A dataset class for training and testing symmetry generators.

    Attributes:
        _accTol (float): Acceptance tolerance for a sample to be used. If it is 
            set to zero, then there is no sample-filtration (default: 0.).
        _eqn (disNonTriSym.eqn.equation.Equation): If _accTol > 0., then this equation is 
            used to calculate the accuracy of sample points.
    """
    def __init__(
        self, 
        eqn: Equation, 
        accTol: float=0.0, 
        sampleFolder='', 
        fileName='', 
        inputSrc=None, 
        isPadForDistSmplr=True, 
        padDim=0, 
        worldSize=1, 
        transforms=None, 
        subsetIdx=None
    ):
        assert accTol >= 0., \
        (
            f"Tolerance for data accuracy cannot be less than 0., but {accTol} is received!"
        )
        super().__init__(
            sampleFolder=sampleFolder, 
            fileName=fileName, 
            inputSrc=inputSrc, 
            isPadForDistSmplr=isPadForDistSmplr, 
            padDim=padDim, 
            worldSize=worldSize, 
            transforms=transforms, 
            subsetIdx=subsetIdx
        )
        self._accTol = accTol
        self._eqn    = eqn
        self._filterDataset(worldSize, padDim)

    def _obtainUnPaddedNoIdx(self, dataType=SymGenDataType.ORIGINAL):
        if self.isPadForDistSmplr:
            unPadded = self._inputData[0:self.origDataSize, :]
        else:
            unPadded = self._inputData

        unPaddedNoIdx = du.undoIdxDimension(unPadded)
        (orig, noisy) = du.splitIntoOrig_Pert(unPaddedNoIdx, self._eqn.originalJS.D, hasIdxDim=False)
        if dataType == SymGenDataType.ORIGINAL:
            return (unPadded, orig)
        else:
            return (unPadded, noisy)

    def _filterDataset(self, worldSize, padDim):
        isRetrOnStat              = self._eqn.isRetrOn
        self._eqn.isRetrOn        = False
        (unPadded, unPaddedNoIdx) = self._obtainUnPaddedNoIdx()
        # Eliminate samples over threshold
        (_, residual)      = self._eqn(self._transforms(unPaddedNoIdx)) # (S, E)
        residual           = torch.norm(residual, dim=-1, p=2) # (S)
        cmpTest            = residual <= self._accTol
        unPadded           = unPadded[cmpTest, :]
        # Reset indexing only if there are samples violating the condition
        if not torch.all(cmpTest):
            R              = unPadded.shape[0]
            idxList        = np.arange(0, R)
            unPadded[:, 0] = idxList
        self._origDataSize = unPadded.shape[0]
        if self.isPadForDistSmplr:
            self._inputData = BaseDataset.padForDistSmplr(
                unPadded, 
                worldSize, 
                padDim
            )
        else:
            self._inputData = unPadded
        # size = len(self)
        # self._inputData = self._inputData[0:size // 2, ...]
        self._eqn.isRetrOn = isRetrOnStat

    def std(self, dataType=SymGenDataType.ORIGINAL):
        if dataType is None:
            return super().std
        _, dataset = self._obtainUnPaddedNoIdx(dataType=dataType)
        return dataset.std(axis=0)

    def mean(self, dataType=SymGenDataType.ORIGINAL):
        if dataType is None:
            return super().mean
        _, dataset = self._obtainUnPaddedNoIdx(dataType=dataType)
        return dataset.mean(axis=0)

    def min(self, dataType=SymGenDataType.ORIGINAL):
        if dataType is None:
            return super().min
        _, dataset = self._obtainUnPaddedNoIdx(dataType=dataType)
        return np.min(dataset, axis=0)

    def max(self, dataType=SymGenDataType.ORIGINAL):
        if dataType is None:
            return super().max
        _, dataset = self._obtainUnPaddedNoIdx(dataType=dataType)
        return np.max(dataset, axis=0)

    def dims(self, dataType=SymGenDataType.ORIGINAL):
        if dataType is None:
            return super().dims
        _, dataset = self._obtainUnPaddedNoIdx(dataType=dataType)
        return dataset.shape

    @property
    def accTol(self):
        return self._accTol

    @property
    def eqn(self):
        return self._eqn


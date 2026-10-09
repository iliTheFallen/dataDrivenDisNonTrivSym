import torch
import torch.nn as nn

from disNonTriSym.model.vector_field import VectorField

class UnnormalizingWrapper(nn.Module):
    """
    Unnormalize dependent coordinates of a 'VectorField'
    # TODO: Move '_genRescaleParam' (from VectorField) functionality to here!!
    """
    def __init__(self, module: TrainableVecField, std: torch.Tensor):
        """
        std: Standard deviation of the training dataset.
        """
        super().__init__()
        self._module = module
        self._std    = std # (D)
        # Do not unnormalize independent coordinates
        numInd = module.jetSpace.numInd
        self._std[0:numInd] = 1.0

    def forward(self, *args, **kwargs):
        output = self._module(*args, **kwargs)
        if self._module.training: # A flag in nn.Module to indicate whether it is in training mode
            return output
        return output * self._std

    @property
    def module(self):
        return self._module

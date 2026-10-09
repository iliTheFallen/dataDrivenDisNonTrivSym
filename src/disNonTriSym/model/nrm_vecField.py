import torch
import torch.linalg as la

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.cached_vecField import CacheArg, CachedVectorField

class NrmVecField(CachedVectorField):
    def __init__(
        self, 
        name: str, 
        jetSpace: JetSpace, 
        rescaleParam: torch.Tensor=None
    ):
        super().__init__(name, jetSpace, rescaleParam)

    def forward(
        self, 
        points: torch.Tensor, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        cacheArg: CacheArg=None, 
        isUnitNorm: bool=False, 
        **kwargs
    ):
        result = super().forward(
            points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            cacheArg=cacheArg, 
            isUnitNorm=isUnitNorm, 
            **kwargs
        ) # (B, D)
        if isUnitNorm:
            norm   = la.vector_norm(result, ord=2, dim=-1, keepdim=True) + 1e-8 # (B, 1)
            result = result / norm
        return result


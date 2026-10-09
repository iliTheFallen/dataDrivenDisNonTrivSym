from typing import List, Callable
import torch
import torch.nn as nn

from disNonTriSym.config import model_conf as mc
from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.model.vector_field import VectorField

class VectorFieldContainer(nn.Module):
    """
    A collection of VectorField objects.
    TODO: Be careful when implementing the distributed env. with worldSize > 1. 
        Generators' forward method should be called for all types of different actions 
        through DDP's forward method for correct grad-accumulation.
    TODO: isUnitNorm and cache should be here? They are part of a subclass of VectorField 
    """

    def __init__(self, name: str, modelMode: mc.ModelMode, jetSpace: JetSpace):
        super().__init__()
        self._name      = name
        self._modelMode = modelMode
        self._jetSpace  = jetSpace
        # Use nn.ModuleList to register submodules
        self._generators = nn.ModuleList()

    def forward(
        self, 
        points: torch.Tensor, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        """
        Args:
            - points (torch.Tensor): Batch of points to evaluate vector fields.
            - genSubset (List[int]): If a subset of generator indices is given, then 
                the 'forward' call is run only for these generators.
            - evalOrder (int): Some tasks may not need full-prolongation or even no prolongation at all. 
                If it is set to a value < 0, then full-prolongation is done. Otherwise, one may specify 
                a value in [0, _jetSpace.order].
        Returns:
            torch.Tensor: Output collected from all symmetry generators. Shape: (G, B, D).
        """
        if len(self._generators) < 1:
            return torch.empty(
                0, *points.size(), device=points.device, dtype=points.dtype
            )

        if not genSubset:
            result = [
                gen(
                    points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isComputePrCndNum=isComputePrCndNum, 
                    isUnnormalized=isUnnormalized, 
                    **kwargs
                ) 
                for gen in self._generators
            ]
        else:
            result = [
                gen(
                    points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isComputePrCndNum=isComputePrCndNum, 
                    isUnnormalized=isUnnormalized, 
                    **kwargs
                ) 
                for i, gen in enumerate(self._generators)
                if i in genSubset
            ]

        return torch.stack(result, dim=0)

    def invalidateLastEval(self, genSubset: List[int]=None):
        if not genSubset:
            for gen in self._generators:
                gen.invalidateLastEval()
        else:
            for i, gen in enumerate(self._generators):
                if i in genSubset:
                    gen.invalidateLastEval()

    def characteristic(
        self, 
        points: torch.Tensor=None, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        customWhitener: Callable=None, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        """
        Args:
            -points (torch.Tensor): Batch of points to evaluate vector fields.
            -genSubset (List[int]): If a subset of generator indices is given, then 
                the 'actOnEqn' call is run only for these generators.
        """
        if not genSubset:
            result = [
                gen.characteristic(
                    points=points, 
                    isEnforceGen=isEnforceGen, 
                    isUnnormalized=isUnnormalized, 
                    customWhitener=customWhitener, 
                    **kwargs
                ) 
                for gen in self._generators
            ]
        else:
            result = [
                gen.characteristic(
                    points=points, 
                    isEnforceGen=isEnforceGen, 
                    isUnnormalized=isUnnormalized, 
                    customWhitener=customWhitener, 
                    **kwargs
                ) 
                for i, gen in enumerate(self._generators)
                if i in genSubset
            ]
        return torch.stack(result, dim=0) # (G, B, Q)

    def norm(
        self, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        if not genSubset:
            result = [
                gen.norm(
                    points=points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isUnnormalized=isUnnormalized, 
                    **kwargs
                ) 
                for gen in self._generators
            ]
        else:
            result = [
                gen.norm(
                    points=points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isUnnormalized=isUnnormalized, 
                    **kwargs
                ) 
                for i, gen in enumerate(self._generators)
                if i in genSubset
            ]
        return torch.stack(result, dim=0) # (G, B)

    def actOnEqn(
        self, 
        eqn: Equation, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        customWhitener: Callable=None, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        """
        Args:
            -eqn (disNonTriSym.eqn.equation.Equation): 
            -points (torch.Tensor): Batch of points to evaluate vector fields.
            -genSubset (List[int]): If a subset of generator indices is given, then 
                the 'actOnEqn' call is run only for these generators.
            -evalOrder (int): User's should specify 'eqn.originalJS.order', unless they require 
                any higher order for some other reason. 'evalOrder=-1' implies the evaluation order 
                is equal to the order of 'eqn' (default: -1).
        Returns:
            (torch.Tensor, torch.Tensor): The output collected from all symmetry generator instances. 
                          Shape: ((G), (G, B, E)), where G = # of generators.
        """
        evalOrder = evalOrder if evalOrder > eqn.originalJS.order else eqn.originalJS.order
        if not genSubset:
            result = [
                gen.actOnEqn(
                    eqn, 
                    points=points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isComputePrCndNum=isComputePrCndNum, 
                    isUnnormalized=isUnnormalized, 
                    customWhitener=customWhitener, 
                    **kwargs
                ) 
                for gen in self._generators
            ]
        else:
            result = [
                gen.actOnEqn(
                    eqn, 
                    points=points, 
                    evalOrder=evalOrder, 
                    isEnforceGen=isEnforceGen, 
                    isComputePrCndNum=isComputePrCndNum, 
                    isUnnormalized=isUnnormalized, 
                    customWhitener=customWhitener, 
                    **kwargs
                ) 
                for i, gen in enumerate(self._generators)
                if i in genSubset
            ]
        # Collect all results across different symmetry generators
        isRetAc   = [r[0] for r in result]
        actResult = [r[1] for r in result]
        # zRel      = [r[2] for r in result]
        # zIrr      = [r[3] for r in result]
        # denRel    = [r[4] for r in result]
        # denIrr    = [r[5] for r in result]
        return (
            torch.tensor(isRetAc, dtype=torch.bool), 
            torch.stack(actResult, dim=0), 
            # torch.stack(zRel, dim=0), 
            # torch.stack(zIrr, dim=0), 
            # torch.stack(denRel, dim=0), 
            # torch.stack(denIrr, dim=0)
        ) # ((G), (G, B, E), (G, B, D), (G, B, D) (G, B), (G, B))

    def prCndNums(self, genSubset: List[int]=None):
        if not genSubset:
            result = [gen.cacheCndNum for gen in self._generators]
        else:
            result = [
                gen.cacheCndNum
                for i, gen in enumerate(self._generators)
                if i in genSubset
            ]
        return result

    def __getitem__(self, index):
        """
        Allow indexing into the ModuleList of generators.
        """
        if isinstance(index, list) and all(isinstance(i, bool) for i in index):
            return [gen for gen, keep in zip(self._generators, index) if keep]
        elif isinstance(index, list) and all(isinstance(i, int) for i in index):
            return [self._generators[i] for i in index]
        else:
            return self._generators[index]

    def __len__(self):
        """
        Allow usage of len() on the Generators class to get the number of generators.
        """
        return len(self._generators)

    def __iter__(self):
        return iter(self._generators)

    def iterGenerators(self, genSubset: List[int] = None):
        """
        Iterate over all generators or over a selected subset.
        """
        if genSubset is None:
            return iter(self._generators)

        return (self._generators[i] for i in genSubset)

    def addNewGenerator(self, generator: VectorField, index=-1):
        """
        Adds an arbitrary generator of 'VectorField' type to the ModuleList. 'index < 0' 
        causes it be added to the end of 'generators' ModuleList.
        """
        if index < 0:
            self._generators = self._generators.append(generator)
        else:
            self._generators = self._generators.insert(index, generator)

    @property
    def name(self):
        return self._name

    @property
    def jetSpace(self):
        return self._jetSpace

    @property
    def generators(self):
        return self._generators


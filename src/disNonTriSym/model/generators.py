from typing import List, Callable
import enum
import math
from collections import defaultdict
import torch
import torch.nn as nn
import torch.linalg as la

from disNonTriSym.config import model_conf as mc
from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.model.torch_kan.eqn_kan_grid_transfer import getKANDictGridTransferPreset
from disNonTriSym.model.cached_vecField import CacheArg
from disNonTriSym.model.trainable_vecField import TrainableVecField
from disNonTriSym.model.symmetry_generator import SymmetryGenerator
from disNonTriSym.model.vectorField_container import VectorFieldContainer


class SymGenType(enum.Enum):
    BASIC_SYM_GEN = 0

class Generators(VectorFieldContainer):
    """
    A collection of SymmetryGenerator objects.
    TODO: Be careful when implementing the distributed env. with worldSize > 1. 
        Generators' forward method should be called for all types of different actions 
        through DDP's forward method for correct grad-accumulation.
    """
    def __init__(
        self, 
        name: str, 
        modelMode: mc.ModelMode, 
        jetSpace: JetSpace, 
        widths: List[int], 
        nonLins: List[str]=['tanh'], 
        hasBias: bool=True, 
        outHasBias: bool=False, 
        epsNrm: float=1e-8, 
        rescaleParam: torch.Tensor=None,
        kanCalibrationPreset: str=mc.ModelConf.model_kanCalibrationPreset,
        kanTargetDomain=mc.ModelConf().model_kanTargetDomain,
        kanTargetSpacing=mc.ModelConf().model_kanTargetSpacing,
        kanGridSize: int=mc.ModelConf.model_kanGridSize,
        kanSplineOrder: int=mc.ModelConf.model_kanSplineOrder,
        kanFeatureOrder: int=mc.ModelConf.model_kanFeatureOrder,
        eqn: Equation=None
    ):
        """
        @brief Construct generators sharing one configured fixed dictionary.
        @param eqn Authoritative equation metadata forwarded to local generator flags.
        @param kanCalibrationPreset Name of the immutable baseline calibration.
        @param kanTargetDomain Target x,y,t intervals, canonicalized by transfer.
        @param kanTargetSpacing Target spacing for compatibility diagnostics only.
        @param kanGridSize Number of core-grid intervals used by transfer and basis.
        @param kanSplineOrder B-spline order used by transfer and basis.
        @param kanFeatureOrder Dictionary interaction order for new generators.
        @note Configuration selection does not sample data or draw random values.
        """
        if eqn is None:
            raise ValueError("Generators requires authoritative Equation metadata.")
        self._eqn = eqn
        super().__init__(name, modelMode, jetSpace)
        self._widths          = widths
        self._nonLins         = nonLins[0] if len(nonLins) < 2 else nonLins
        self._hasBias         = hasBias
        self._outHasBias      = outHasBias
        self._epsNrm          = epsNrm
        self._rescaleParam    = rescaleParam
        self._kanFeatureOrder = kanFeatureOrder

        # The configured baseline and target metadata define one transferred
        # KANDict grid shared by every subsequently-added SymmetryGenerator.
        # Target spacing remains diagnostic and does not resample data.
        #
        # The new domain is an affine translation of the successful baseline;
        # e.g. for the "wave equation in two spatial dimensions":
        #     x, y: [-0.04, 0.02] -> [0.30, 0.36]
        #     t   : [0.300, 0.306] -> [0.250, 0.256]
        #
        # The number of structured samples is unchanged (101, 101, 11), hence
        # delta_i=6.0e-4 remains compatible with the transferred knot spacing.
        self._kanGridTransfer = getKANDictGridTransferPreset(kanCalibrationPreset)(
            domainRange=kanTargetDomain,
            sampleSpacing=kanTargetSpacing,
            gridSize=kanGridSize,
            splineOrder=kanSplineOrder
        )
        print(self._kanGridTransfer)

    # #################################################################### #
    # ###########################Parameter-Init########################### #
    # #################################################################### #
    def initGenerators(
        self, 
        genIdxList: List[int]=None, 
        isFinCmpModList: List[bool]=None
    ):
        assert (
            (genIdxList is None and isFinCmpModList is None) or 
            (
                genIdxList is not None and 
                isFinCmpModList is not None and 
                len(genIdxList) == len(isFinCmpModList)
            )
        ), "genIdxList and isFinCmpModList should either be empty or have equal length!!"
        if genIdxList is None or len(genIdxList) == 0:
            genIdxList      = list(range(len(self._generators)))
            isFinCmpModList = [True]*len(self._generators)
        for idx, isFin in zip(genIdxList, isFinCmpModList):
            gen = self._generators[idx]
            if isinstance(gen, TrainableVecField):
                gen.applyInit(isFinalizeCmpMod=isFin)

    def _collectLayerwiseBases(self, genIdx: int):
        """
        Returns:
            basis_dict: str -> List[Tensor]
            param_to_name: id(param) -> str
        """
        basisDict   = defaultdict(list)
        paramToName = {}
        for idx, gen in enumerate(self._generators):
            if not isinstance(gen, TrainableVecField):
                continue
            for name, param in gen.named_parameters():
                if idx == genIdx:
                    paramToName[param.data_ptr()] = name
                else:
                    basisDict[name].append(param.detach().clone())
        return basisDict, paramToName

    def orthoInitGenerator(self, genIdx: int, isFinalizeCmpMod: bool=True):
        print(f"\t-Orthogonalizing parameter space of gen#{genIdx+1}...", flush=True)
        (basisDict, paramToName) = self._collectLayerwiseBases(genIdx)
        self._generators[genIdx].applyInit(
            isFinalizeCmpMod=isFinalizeCmpMod, 
            basisDict=basisDict, 
            paramToName=paramToName
        )

    # ###################################################################### #
    # #########################VecField-API-Methods######################### #
    # ###################################################################### #
    def forward(
        self, 
        points: torch.Tensor, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isComputePrCndNum: bool=False, 
        isUnnormalized: bool=False, 
        cacheArg: CacheArg=None, 
        isUnitNorm: bool=False, 
        isLassoGated: bool=True, # TODO: Remove
        isSymbolic: bool=False, # TODO: Remove
        genSubset: List[int]=None, 
        **kwargs
    ):
        return super().forward(
            points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            genSubset=genSubset, 
            cacheArg=cacheArg, 
            isUnitNorm=isUnitNorm, 
            isLassoGated=isLassoGated, 
            isSymbolic=isSymbolic, 
            **kwargs
        )

    def characteristic(
        self, 
        points: torch.Tensor=None, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        customWhitener: Callable=None, 
        cacheArg: CacheArg=None,  
        isUnitNorm: bool=False, 
        isLassoGated: bool=True, 
        isSymbolic: bool=False, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        return super().characteristic(
            points=points, 
            isEnforceGen=isEnforceGen, 
            isUnnormalized=isUnnormalized, 
            customWhitener=customWhitener, 
            genSubset=genSubset, 
            cacheArg=cacheArg, 
            isUnitNorm=isUnitNorm, 
            isLassoGated=isLassoGated, 
            isSymbolic=isSymbolic, 
            **kwargs
        )

    def norm(
        self, 
        points: torch.Tensor=None, 
        evalOrder: int=-1, 
        isEnforceGen: bool=False, 
        isUnnormalized: bool=False, 
        cacheArg: CacheArg=None,  
        isUnitNorm: bool=False, 
        isLassoGated: bool=True, 
        isSymbolic: bool=False, 
        genSubset: List[int]=None, 
        **kwargs
    ):
        return super().norm(
            points=points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isUnnormalized=isUnnormalized, 
            genSubset=genSubset, 
            cacheArg=cacheArg, 
            isUnitNorm=isUnitNorm, 
            isLassoGated=isLassoGated, 
            isSymbolic=isSymbolic, 
            **kwargs
        )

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
        cacheArg: CacheArg=None, 
        isUnitNorm: bool=False, 
        isLassoGated: bool=True, 
        isSymbolic: bool=False, 
        **kwargs
    ):
        return super().actOnEqn(
            eqn, 
            points=points, 
            evalOrder=evalOrder, 
            isEnforceGen=isEnforceGen, 
            isComputePrCndNum=isComputePrCndNum, 
            isUnnormalized=isUnnormalized, 
            customWhitener=customWhitener, 
            genSubset=genSubset, 
            cacheArg=cacheArg, 
            isUnitNorm=isUnitNorm, 
            isLassoGated=isLassoGated, 
            isSymbolic=isSymbolic, 
            **kwargs
        )

    @property
    def modelMode(self):
        """
        Returns: The model mode used to create a new generator. If model modes 
            of all generators are required, then 'getModelModes' should be called with 
            an empty 'genIdx' list.
        """
        return self._modelMode

    @modelMode.setter
    def modelMode(self, modelMode: mc.ModelMode):
        """
        Set this model mode to all generators and is also used to set on the newly  
        created generators.
        """
        self._modelMode = modelMode
        for gen in self._generators:
            if isinstance(gen, TrainableVecField):
                gen.modelMode = modelMode

    def getModelModes(self, genIdx: List[int] = None):
        modelModes = []
        for i, gen in enumerate(self._generators):
            if genIdx and not i in genIdx:
                continue
            if isinstance(gen, TrainableVecField):
                modelModes.append(gen.modelMode)
            else:
                modelModes.append(None)
        return modelModes

    def setModelModes(self, modelMode: mc.ModelMode, genIdx: List[int] = None):
        for i, gen in enumerate(self._generators): 
            if genIdx and not i in genIdx:
                continue
            if isinstance(gen, TrainableVecField):
                gen.modelMode = modelMode

    def compile(self):
        # TODO: Not optimal...
        newGenerators = nn.ModuleList()
        for gen in self._generators:
            if isinstance(gen, TrainableVecField):
                newGenerators = newGenerators.append(gen.compile())
            else:
                newGenerators = newGenerators.append(gen)
        self._generators = newGenerators
        return self

    # ####################################################################### #
    # ##############################API-Methods############################## #
    # ####################################################################### #
    # TODO: Add polynomial linear related arguments
    def addNewSymmetryGenerator(self, numGensToAdd=1, index=-1, symGenType=SymGenType.BASIC_SYM_GEN):
        """
        Adds new generators of 'SymmetryGenerator' type to the ModuleList.
        """
        assert self._widths, \
        (
            f"If adding 'SymmetryGenerator' is planned, 'widths' argument of "
            f"'Generators' instance cannot be empty!"
        )
        numGen = len(self._generators)
        for i in range(numGensToAdd):
            if symGenType == SymGenType.BASIC_SYM_GEN:
                generator = SymmetryGenerator(
                    f"{self._name}_gen{numGen+(i+1)}", 
                    self._jetSpace, 
                    self._widths, 
                    nonLins=self._nonLins, 
                    hasBias=self._hasBias, 
                    outHasBias=self._outHasBias, 
                    epsNrm=self._epsNrm, 
                    isLinearDE=self._eqn.isLinear,
                    isFirstOrderDE=(getattr(self._eqn, "originalJS", self._eqn.jetSpace).order == 1),

                    # TODO: Make all configurable
                    isUsePolynomial=False, 
                    polyDegXi=2, 
                    polyDegA=1, 

                    # KANDict grid metadata is transferred from the
                    # validated baseline.  In the present affine-equivalent mode,
                    # gridSize and splineOrder remain fixed while each physical
                    # grid interval is translated/rescaled with its data domain.
                    kanGridSize=self._kanGridTransfer.gridSize, 
                    kanSplineOrder=self._kanGridTransfer.splineOrder, 
                    kanGridRange=self._kanGridTransfer.gridRange, 
                    kanFeatureOrder=self._kanFeatureOrder,
                    rescaleParam=self._rescaleParam
                )
            else:
                raise ValueError(f"!!{symGenType} is not implemented!!")
            generator.modelMode = self._modelMode
            super().addNewGenerator(generator, index=-1 if index < 0 else index+i)

    @staticmethod
    def symGenStateDictPattern(indices: List[int]):
        idxPattern = "|".join(map(str, indices))
        regexp     = rf"_generators\.(?:{idxPattern})\..*"
        return regexp

    @staticmethod
    def selectedStateDict(stateDict, indices):
        """
        @brief Remap saved generator state into requested-position local indices.
        @param stateDict Cumulative model state; never modified.
        @param indices Ordered, unique non-negative saved indices.
        @return All parameter and buffer entries of the selected generators.
        @throws ValueError For invalid or unavailable saved indices.
        @note Matching uses complete key components, so index 1 cannot match 10.
        """
        grouped = defaultdict(dict)
        for key, value in stateDict.items():
            parts = key.split('.', 2)
            if len(parts) == 3 and parts[0] == '_generators' and parts[1].isdigit():
                grouped[int(parts[1])][parts[2]] = value
        seen     = set()
        selected = {}
        for localIdx, savedIdx in enumerate(indices):
            if isinstance(savedIdx, bool) or not isinstance(savedIdx, int) or savedIdx < 0:
                raise ValueError(f"Checkpoint generator index must be a non-negative integer: {savedIdx!r}")
            if savedIdx in seen:
                raise ValueError(f"Duplicate checkpoint generator index: {savedIdx}")
            if savedIdx not in grouped:
                raise ValueError(f"Checkpoint generator index {savedIdx} is unavailable; available indices: {sorted(grouped)}")
            seen.add(savedIdx)
            for suffix, value in grouped[savedIdx].items():
                selected[f'_generators.{localIdx}.{suffix}'] = value
        return selected

    def _doPrintHierarchy(self, module, prefix=""):
        """
        Recursively print the hierarchy of module keys in a structured way.
        Args:
            module (torch.nn.Module): The module to print the hierarchy of.
            prefix (str): The prefix for the current level (used for recursion).
        """
        for name, submodule in module.named_children():
            print(f"{prefix}{name} ({type(submodule).__name__})")
            self._doPrintHierarchy(submodule, prefix=prefix + "  ")

        for name, param in module.named_parameters(recurse=False):
            print(f"{prefix}{name} - Parameter ({tuple(param.shape)})")

    def printHierarchy(self):
        print(f"{'*'*50}\n")
        for idx, submodule in enumerate(self._generators):
            if not isinstance(submodule, TrainableVecField):
                continue
            print(f"Submodule {idx} - {type(submodule).__name__}")
            self._doPrintHierarchy(submodule, prefix="  ")
        print(f"{'*'*50}\n")


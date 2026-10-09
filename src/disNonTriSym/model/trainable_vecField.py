from typing import List
import math
from collections import Counter
import torch
import torch.nn as nn
import torch.linalg as la
import torch.nn.functional as torch_F

from disNonTriSym.eqn.jet_space import JetSpace
import disNonTriSym.config.model_conf as mc
from disNonTriSym.model.nrm_vecField import NrmVecField
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.torch_kan import KAN


class TrainableVecField(NrmVecField):
    """
    A general class for a vector field parameterized by a neural-net
    """
    def __init__(
        self, 
        name: str, 
        jetSpace: JetSpace, 
        widths: List[int], 
        nonLins='tanh', 
        hasBias=True, 
        outHasBias=False, 
        epsNrm: float=1e-8, 
        rescaleParam: torch.Tensor=None
    ):
        """
        Args:
            name (str): A name to differentiate this symmetry from others
            jetSpace (disNonTriSym.eqn.jet_space.JetSpace): Jet space in where vector field is defined.
            widths (List[int]): Number of perceptrons per hidden layer.
            nonLins (str or List[str]): Smooth non-linearity applied to the output of each hidden layer (default: 'tanh').
            hasBias (bool): Flag indicating whether each hidden layer has 'bias' unit (default: True).
            outHasBias (bool): Flag indicating whether output layer has 'bias' unit (default: False).
            epsNrm (float): Used by weight normalization layer in computing 'g' parameter (default: 1e-8).
        """
        self._widths     = widths
        self._nonLins    = nonLins
        self._hasBias    = hasBias
        self._outHasBias = outHasBias
        self._epsNrm     = epsNrm
        self._numLayers  = len(widths)+1 # +1 = output layer
        self._modelMode  = mc.ModelMode.TRAINING # Default mode
        super().__init__(name, jetSpace, rescaleParam=rescaleParam)
        self.modelMode = mc.ModelMode.TRAINING # Set the default mode on the model

    # ############################################################################## #
    # ###########################Parameter-Init-Framework########################### #
    # ############################################################################## #
    @torch.no_grad()
    def applyInit(self, isFinalizeCmpMod=True, basisDict=None, paramToName=None):
        """
        Initialize layers in accordance with the 'dominant' activation function. 
        Should be called right after this module is constructed.
        """
        if not self.isKAN: # KAN networks have a special initialization
            self._doApplyInit(self._neuralNet, basisDict, paramToName)
        if self.isCompound and isFinalizeCmpMod:
            self._neuralNet.afterInitialization()

    def mostCommonNonLin(self):
        # Determine the most common activation funtion
        if isinstance(self._nonLins, list):
            nonLinCnt           = Counter(self._nonLins)
            mostCommonNonLin, _ = nonLinCnt.most_common(1)[0]
        else:
            mostCommonNonLin = self._nonLins
        return mostCommonNonLin

    def _doApplyInit(self, module, basisDict, paramToName):
        """
            Never override this method, but "applyInit", unless you have a specific reason.
        """
        mostCommonNonLin = self.mostCommonNonLin()
        with torch.no_grad():
            # If relu-like activation, then its type is necessary for initialization
            if mostCommonNonLin == 'relu' or mostCommonNonLin == 'leaky_relu':
                self._reluType = mostCommonNonLin
            # Apply the initialization
            if (
                mostCommonNonLin == 'centeredSigmoid' or 
                mostCommonNonLin == 'sigmoid'
            ):
                module.apply(self._makeInitLecunNormalWithBasis(basisDict, paramToName))
            elif (
                mostCommonNonLin == "contractiveSELU" or 
                mostCommonNonLin == "selu"
            ):
                module.apply(self._makeInitSeluWithBasis(basisDict, paramToName))
            elif (
                mostCommonNonLin == "swish"
            ):
                module.apply(self._makeInitSwishWithBasis(basisDict, paramToName))
            elif (
                mostCommonNonLin == 'scaledShiftedSigmoid' or 
                mostCommonNonLin == 'smoothContractive'
            ):
                module.apply(self._makeInitKaimingLikeScalingWithBasis(basisDict, paramToName))
            elif(
                mostCommonNonLin == 'relu' or 
                mostCommonNonLin == 'leaky_relu'
            ):
                module.apply(self._makeInitKaimingNormalWithBasis(basisDict, paramToName))
            else:
                module.apply(self._makeInitXavierNormalWithBasis(basisDict, paramToName))

    @staticmethod
    def _initInOrthogonalSubspace(
        weight, 
        basisList, 
        std=1.0, 
        orthonormalize=False, 
        svdRtol=1e-6, 
        minNullFraction=0.05, 
        augmentAttempts=3
    ):
        """
        Initialize `weight` inside the nullspace of `basisList` using a Saxe-style orthogonal seed
        projected into that nullspace. If projection fails or nullspace is too small, try augmenting;
        finally fall back to plain orthogonal init.

        Args:
            weight: Tensor (outDim, inDim)
            basisList: List[Tensor] previous weights (same shape as weight)
            std: scale (usually gain/sqrt(fan_in))
            orthonormalize: if True, attempt to orthonormalize rows/cols after projection (will
                            usually break strict nullspace membership)
            svdRtol: singular-value threshold for rank estimation (absolute)
            minNullFraction: if nullDim / D < minNullFraction, consider nullspace "small"
            augmentAttempts: how many random augmentation attempts before final fallback
        """
        device        = weight.device
        outDim, inDim = weight.shape
        D             = outDim * inDim
        # No basis -> exact Saxe init
        if not basisList:
            nn.init.orthogonal_(weight, gain=std)
            return
        # Stack flattened basis (numBasis, D)
        stackedBasis = torch.stack([b.flatten().to(device) for b in basisList], dim=0)
        # SVD with CPU fallback for OOM
        try:
            _, s, vh = la.svd(stackedBasis, full_matrices=True)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "CUDA" in str(e):
                stackedCpu = stackedBasis.cpu()
                _, s, vh   = la.svd(stackedCpu, full_matrices=True)
                vh         = vh.to(device)
                s          = s.to(device)
            else:
                raise
        # Rank estimation
        if s.numel() == 0:
            rank = 0
        else:
            tol  = max(svdRtol, svdRtol * s.max().item())
            rank = int((s > tol).sum().item())
        totalDim = stackedBasis.shape[1]
        if rank >= totalDim:
            # No nullspace -> fallback to classical orthogonal init
            nn.init.orthogonal_(weight, gain=std)
            return
        # Nullspace basis rows: shape (nullDim, D), rows orthonormal
        nullBasisRows = vh[rank:, :]  # (nullDim, D)
        nullDim      = nullBasisRows.shape[0]
        # Heuristic: if nullspace too small relative to ambient dim, consider augmentation
        nullFraction            = nullDim / float(D)
        needAugmentBecauseSmall = nullFraction < minNullFraction
        # 1) Build Saxe seed Q (semi-orthogonal)
        qSeed = torch.empty((outDim, inDim), device=device)
        nn.init.orthogonal_(qSeed)           # semi-orthogonal for rectangular
        qSeed = qSeed * std                  # apply scaling
        # 2) Project seed into nullspace: qProj = N.T @ (N @ q_flat)
        qFlat     = qSeed.flatten()              # (D,)
        coeffs    = nullBasisRows @ qFlat       # (nullDim,)
        qProjFlat = nullBasisRows.T @ coeffs # (D,)
        wNull     = qProjFlat.view(outDim, inDim)  # candidate init in nullspace
        # If projection collapsed or too small, attempt augmentation (mixing random orthogonal seeds)
        def _isBadMatrix(mat, tol=1e-8):
            return mat.norm() < tol or torch.isnan(mat).any() or torch.isinf(mat).any()
        if _isBadMatrix(wNull) or needAugmentBecauseSmall:
            # Try several random seeds, project each, keep the largest-norm projection
            bestW    = wNull
            bestNorm = 0.0 if _isBadMatrix(wNull) else wNull.norm().item()
            for attempt in range(augmentAttempts):
                randSeed = torch.empty((outDim, inDim), device=device)
                nn.init.orthogonal_(randSeed)
                randSeed  = randSeed * std
                rFlat     = randSeed.flatten()
                coeffs    = nullBasisRows @ rFlat
                rProjFlat = nullBasisRows.T @ coeffs
                rProj     = rProjFlat.view(outDim, inDim)
                nrm       = 0.0 if _isBadMatrix(rProj) else rProj.norm().item()
                if nrm > bestNorm + 1e-12:
                    bestNorm = nrm
                    bestW    = rProj
            # If bestW is still tiny, try a mixed strategy: project a linear combination of several seeds
            if _isBadMatrix(bestW) or bestNorm < 1e-8:
                # form K seeds and project their average
                K = max(2, min(8, augmentAttempts * 2))
                comboFlat = torch.zeros(D, device=device)
                for k in range(K):
                    tmp = torch.empty((outDim, inDim), device=device)
                    nn.init.orthogonal_(tmp)
                    tmp = tmp * std
                    comboFlat += tmp.flatten()
                comboFlat /= float(K)
                coeffs = nullBasisRows @ comboFlat
                comboProjFlat = nullBasisRows.T @ coeffs
                comboW = comboProjFlat.view(outDim, inDim)
                if not _isBadMatrix(comboW) and comboW.norm().item() > bestNorm:
                    bestW    = comboW
                    bestNorm = comboW.norm().item()
            # If still unusable, final fallback -> plain orthogonal init
            if _isBadMatrix(bestW) or bestNorm < 1e-8:
                nn.init.orthogonal_(weight, gain=std)
                return
            else:
                wNull = bestW
        # Optional orthonormalize (breaks nullspace membership in general)
        if orthonormalize:
            # Use SVD to project to closest semi-orthogonal matrix (Procrustes)
            try:
                uW, _, vWh = la.svd(wNull, full_matrices=False)
                wOrtho      = (uW @ vWh) * std
                wNull       = wOrtho
            except Exception:
                # if SVD fails for numerical reason, keep wNull as-is
                pass
        # Final safety: normalize rows if tiny numerical scaling issues (keeps nullspace membership)
        with torch.no_grad():
            fro = wNull.norm()
            # if rows are near-zero, normalize to unit row norm then scale by std
            if fro > 1e-8:
                wNull = wNull * (std * math.sqrt(min(outDim, inDim)) / fro)
            weight.copy_(wNull)

    def _getBasisList(self, origParam, basisDict, paramToName, subModIdx=-1):
        if basisDict is None or paramToName is None:
            return None
        key = paramToName.get(origParam.data_ptr(), None)
        if subModIdx < 0:
            return basisDict.get(key)
        basisList = []
        for b in basisDict.get(key):
            basisList.append(b[subModIdx, ...])
        return basisList

    def _getGainParam(
        self, 
        module: nn.Module, 
        subModIdx: int=-1, 
        subModName: str=''
    ):
        if hasattr(module, "_gParam"):
            return module._gParam
        elif isinstance(module, mu.CompoundModule) and module.isInitComp:
            if subModIdx < 0 and subModName:
                return getattr(module, subModName, None)
            elif subModIdx >= 0 and subModName:
                return module.getSubModParam(subModIdx, subModName)
        return None

    def _getRawWeight(
        self, 
        module: nn.Module, 
        subModIdx: int=-1, 
        subModName: str=''
    ):
        if hasattr(module, "weight"):
            return module.weight
        elif isinstance(module, mu.CompoundModule) and module.isInitComp:
            if subModIdx < 0 and subModName:
                return getattr(module, subModName, None)
            elif subModIdx >= 0 and subModName:
                return module.getSubModParam(subModIdx, subModName)
        return None

    def _commonWeightInitFn(self, module, initWFn, basisDict, paramToName):
        rawWeight = self._getRawWeight(module)
        if rawWeight is not None:
            basisList = self._getBasisList(rawWeight, basisDict, paramToName)
            initWFn(rawWeight, basisList)

    def _makeInitSeluWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            std       = math.sqrt(1.0 / rawWeight.size(1))
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.zeros_(module.bias)
        return initFn

    def _makeInitSwishWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            gain  = nn.init.calculate_gain('relu')
            fanIn = rawWeight.size(1)
            std   = gain / math.sqrt(fanIn)
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.zeros_(module.bias)
        return initFn

    def _makeInitKaimingLikeScalingWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            fanIn = rawWeight.size(1)
            std   = 1.0 / math.sqrt(fanIn)
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.uniform_(module.bias, -0.01, 0.01)
        return initFn

    def _makeInitKaimingNormalWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            gain  = nn.init.calculate_gain(self._reluType)
            fanIn = rawWeight.size(1)
            std   = gain / math.sqrt(fanIn)
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.uniform_(module.bias, -0.01, 0.01)
        return initFn

    def _makeInitLecunNormalWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            std = 1.0 / math.sqrt(rawWeight.size(1))
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.uniform_(module.bias, -0.01, 0.01)
        return initFn

    def _makeInitXavierNormalWithBasis(self, basisDict, paramToName):
        def _initWeight(rawWeight, basisList):
            fanIn, fanOut = rawWeight.size(1), rawWeight.size(0)
            std           = math.sqrt(2.0 / (fanIn + fanOut))
            TrainableVecField._initInOrthogonalSubspace(rawWeight, basisList, std=std)

        def initFn(module):
            if not (
                isinstance(module, nn.Linear) or 
                isinstance(module, mu.VmapFriendlyWeightNorm) or 
                isinstance(module, mu.CompoundModule)
            ):
                return
            self._commonWeightInitFn(module, _initWeight, basisDict, paramToName)
            with torch.no_grad():
                gainParam = self._getGainParam(module)
                if gainParam is not None:
                    gainParam.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        return initFn

    def _cmpEval(self, points: torch.Tensor, **kwargs):
        """
        Called by 'VectorField.forward(...)' to get values of the vector field evaluated 
        on the base manifold.
        """
        inpPoints = points[:, 0:self.jetSpace.BSD] # (B, BSD)
        # KAN kwargs processing
        if self.isKAN:
            updateGrid = kwargs['updateGrid'] if 'updateGrid' in kwargs else False
            return self._neuralNet(inpPoints, update_grid=updateGrid)
        return self._neuralNet(inpPoints)

    def _createComponentFunctions(self):
        """
        Creates the callable component functions of the vector field.

        Returns:
            Callable: A function that computes the vector field at given points as well as 
            the FCN representation of this vector field
        """
        self._neuralNet = mu.createFCN(
            self.jetSpace.BSD, 
            self.jetSpace.BSD, 
            self._widths, 
            nonLins=self._nonLins, 
            hasBias=self._hasBias, 
            outHasBias=self._outHasBias, 
            isWeightNorm=True, #TODO: Make it config
            epsNrm=self._epsNrm
        )
        return self._cmpEval

    def compile(self):
        # It seems that 'eager' is the only backend compatible with 'torch.autograd.grad' facility
        self._neuralNet = torch.compile(self._neuralNet, backend='eager')
        return self

    @property
    def isKAN(self):
        return (
            (isinstance(self._neuralNet, mu.CompoundModule) and self._neuralNet.isKAN) or 
            isinstance(self._neuralNet, KAN)
        )

    @property
    def isCompound(self):
        return isinstance(self._neuralNet, mu.CompoundModule)

    @property
    def numLayers(self):
        """
        # of hidden layers + 1 (output layer)
        """
        return self._numLayers

    def getLayer(self, idx: int):
        if idx < 0:
            idx = self._numLayers+idx
        if self.isKAN:
            return self._neuralNet[idx]
        else:
            return self._neuralNet[idx*2]

    @property
    def neuralNet(self):
        return self._neuralNet

    @property
    def modelMode(self):
        return self._modelMode

    @modelMode.setter
    def modelMode(self, modelMode: mc.ModelMode):
        self._modelMode = modelMode
        mu.putInMode(self, modelMode)

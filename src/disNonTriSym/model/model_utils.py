# from typing import Any TODO: Comment it in when isDiff's graph-traversal is fixed
import os
import copy
import re
import warnings
import itertools
import math
from collections import OrderedDict
import numpy as np
from typing import List, Dict, Union
from types import MethodType
import torch
import torch.nn as nn
import torch.nn.functional as torch_F
from torch.func import functional_call, stack_module_state, vmap
from torch.nn.parallel import DistributedDataParallel as DDP
from torchviz import make_dot

from disNonTriSym.config.model_conf import smoothNonLinearities, ModelMode
from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.spectral_norm_fcn import spectral_norm_fc
from disNonTriSym.model.torch_kan import KAN, KANDict


class PolynomialFeatures(nn.Module):
    """
    Fixed polynomial feature map:
        x -> [x^alpha : |alpha| <= degree]

    Args:
        inpDim: input dimension P
        degree: maximum total polynomial degree
        includeBias: include constant monomial 1
        inputShift/inputScale: optional affine normalization:
            x_norm = (x - inputShift) / inputScale
    """
    def __init__(
        self,
        inpDim: int,
        degree: int,
        isIncludeBias: bool=True,
        inputShift: torch.Tensor=None,
        inputScale: torch.Tensor=None,
        eps: float = 1e-12,
    ):
        super().__init__()
        self._inpDim        = inpDim
        self._degree        = degree
        self._isIncludeBias = isIncludeBias
        self._eps           = eps

        exps   = []
        minDeg = 0 if isIncludeBias else 1

        for totalDeg in range(minDeg, degree+1):
            for alpha in itertools.product(range(totalDeg+1), repeat=inpDim):
                if sum(alpha) == totalDeg:
                    exps.append(alpha)

        self.register_buffer(
            "_exponents",
            torch.tensor(exps, dtype=torch.long),
            persistent=False
        )

        if inputShift is None:
            inputShift = torch.zeros(inpDim)
        if inputScale is None:
            inputScale = torch.ones(inpDim)

        self.register_buffer("_inputShift", inputShift.detach().clone().view(1, inpDim))
        self.register_buffer("_inputScale", inputScale.detach().clone().view(1, inpDim))

    @property
    def inpDim(self):
        return self._inpDim

    @property
    def degree(self):
        return self._degree

    @property
    def isIncludeBias(self):
        return self._isIncludeBias

    @property
    def outDim(self):
        return int(self._exponents.shape[0])

    def forward(self, x: torch.Tensor, **kwargs):
        # x: (B, D)
        x = (x - self._inputShift) / (
            self._inputScale.clamp_min(self._eps)
        )
        # (B, 1, D) ** (1, M, D) -> (B, M, D)
        powers = x.unsqueeze(1).pow(self._exponents.unsqueeze(0))
        return powers.prod(dim=-1)  # (B, M)

class PolynomialLinear(nn.Module):
    """
    Linear trainable head on fixed polynomial features.

    Since the polynomial dictionary may include the constant monomial,
    the final Linear layer usually does not need bias.
    """
    def __init__(
        self,
        inpDim: int,
        outDim: int,
        degree: int,
        isIncludeBias: bool=True,
        inputShift: torch.Tensor=None,
        inputScale: torch.Tensor=None,
        outHasBias: bool=False,
        initScale: float=1e-2,
    ):
        super().__init__()
        self._features = PolynomialFeatures(
            inpDim=inpDim,
            degree=degree,
            isIncludeBias=isIncludeBias,
            inputShift=inputShift,
            inputScale=inputScale,
        )
        self._linear    = nn.Linear(self._features.outDim, outDim, bias=outHasBias)
        self._initScale = initScale

    @torch.no_grad()
    def initLinearLayer(self):
        # Small initialization is important. Otherwise polynomial heads can start too large.
        nn.init.normal_(self._linear.weight, mean=0.0, std=self._initScale)
        if self._linear.bias is not None:
            nn.init.zeros_(self._linear.bias)

    @property
    def features(self):
        return self._features

    def forward(self, x: torch.Tensor, **kwargs):
        return self._linear(self._features(x))

class VmapFriendlyWeightNorm(nn.Module):
    def __init__(
        self, 
        layer: nn.Linear, 
        name: str="weight", 
        dim: int=0, 
        eps: float=1e-8
    ):
        super().__init__()
        # "module.apply" can reach this original layer via recursive call for "initialization"
        self._origLayer  = layer
        self._dim        = dim
        self._weightName = name
        self._eps        = eps
        # Initialize gain (scalar if dim=None, vector otherwise)
        weight = getattr(self._origLayer, self._weightName)
        if dim is None:
            self._gParam = nn.Parameter(torch.tensor(1.0))
        else:
            self._gParam = nn.Parameter(torch.ones(weight.shape[0], 1))

    def _computeNormalizedWeight(self):
        weightV = getattr(self._origLayer, self._weightName)
        if self._dim is None:
            norm = weightV.norm(p='fro')
        else:
            normDims = [d for d in range(weightV.dim()) if d != self._dim]
            norm     = weightV.norm(p=2, dim=normDims, keepdim=True)
        return self._gParam * (weightV / (norm + self._eps))

    def forward(self, x):
        weightV = self._computeNormalizedWeight()
        bias    = getattr(self._origLayer, "bias", None)
        return torch_F.linear(x, weightV, bias=bias)

    @property
    def weightName(self):
        return self._weightName


def functionalMethodCall(
    module: nn.Module, 
    methodName: str, 
    params: Dict[str, torch.Tensor], 
    buffers: Dict[str, torch.Tensor], 
    *args, 
    **kwargs
):
    """
    Statelessly call an arbitrary method of a module (not necessarily forward)
    under a temporary parameter/buffer reparameterization.
    Works with PyTorch >= 2.3.
    """
    # Backup original forward
    originalForward = module.forward

    # Temporarily redirect `forward` to the desired method
    method         = getattr(module, methodName).__func__  # unbound!
    module.forward = MethodType(method, module)

    try:
        # Perform functional call using patched forward
        result = functional_call(
            module,
            (params, buffers),
            args=args, 
            kwargs=kwargs
        )
    finally:
        # Restore original forward no matter what
        module.forward = originalForward

    return result

def batchedCall(
    module: nn.Module, 
    methodName: str, 
    params: Dict[str, torch.Tensor], 
    buffers: Dict[str, torch.Tensor], 
    *args, 
    argsMapIdx=(), 
    **kwargs
):
    def f(paramsI, buffersI, *args):
        return functionalMethodCall(module, methodName, paramsI, buffersI, *args, **kwargs)
    return vmap(f, (0, 0) + argsMapIdx)(params, buffers, *args)

def batchedCallManual(
    module: nn.Module, 
    methodName: str, 
    params: Dict[str, torch.Tensor], 
    buffers: Dict[str, torch.Tensor], 
    *args, 
    **kwargs
):
    outs = []
    N    = next(iter(params.values())).shape[0]
    for i in range(N):
        paramsI  = {k: v[i] for k, v in params.items()}
        buffersI = {k: v[i] for k, v in buffers.items()}
        outI     = functionalMethodCall(module, methodName, paramsI, buffersI, *args, **kwargs)
        if outI is not None:
            outs.append(outI)
    return outs

def removeParamsRecursively(module: nn.Module):
    # First process children (depth-first)
    for _, submodule in module.named_children():
        removeParamsRecursively(submodule)
    # Collect parameter names FIRST before deleting
    paramNames = [name for name, _ in module.named_parameters(recurse=False)]
    # Then delete them
    for name in paramNames:
        delattr(module, name)

def removeBuffersRecursively(module: nn.Module):
    # First process children (depth-first)
    for _, submodule in module.named_children():
        removeBuffersRecursively(submodule)
    # Collect buffer names FIRST before deleting
    bufferNames = [name for name, _ in module.named_buffers(recurse=False)]
    # Then delete them
    for name in bufferNames:
        delattr(module, name)

@torch.no_grad()
def transferModuleParams(srcModule: Union[nn.Module, List[nn.Module]], tgtModule: nn.Module):
    if not isinstance(srcModule, list):
        srcModule = [srcModule]
    # Take the average of all source module parameters
    if len(srcModule) > 1:
        srcParams = OrderedDict()
        for src in srcModule:
            for i, param in enumerate(src.parameters()):
                if not i in srcParams.keys():
                    srcParams[i] = param.unsqueeze(0) # (1, numParams)
                else:
                    srcParams[i] = torch.concatenate(
                        [srcParams[i], param.unsqueeze(0)], 
                        dim=0
                    ) # (i+1, numParams)
        srcParams = [p.mean(dim=0) for p in srcParams.values()]
    else:
        srcParams = srcModule[0].parameters()
    # Transfer new parameter values, based-on source modules, to the target parameters
    tgtParams = tgtModule.parameters()    
    for sp, tp in zip(srcParams, tgtParams):
        tp.copy_(sp)

def wrapWithIResNETBlock(neuralNet: List[nn.Module], coeff: float, nPowerIter: int):
    block = []
    for layer in neuralNet:
        if isinstance(layer, nn.Linear):
            block.append(spectral_norm_fc(
                layer, 
                coeff, 
                n_power_iterations=nPowerIter
            ))
        else:
            block.append(layer)
    return block

def iResNETCoeff(eps, tol=1e-3):
    coeff = (np.log(2.)/eps)-tol
    return coeff

def genCompGraph(
    outTensor, 
    paramsDict, 
    showAttrs=True, 
    showSaved=True, 
    fileName='compGraph', 
    folder='../output', 
    fileFormat='pdf'
):
    print(
        'Starting to plot computational graph...', 
        flush=True
    )
    make_dot(
        outTensor, 
        params=paramsDict, 
        show_attrs=showAttrs, 
        show_saved=showSaved
    ).render(
        filename=fileName, 
        directory=folder, 
        format=fileFormat
    )
    print(
        f'Saving computational graph completed!', 
        flush=True
    )

def isDiff(outTensor: torch.Tensor, paramTensor: torch.Tensor):
    """
    Return True if outTensor depends on paramTensor in the autograd graph.
    Robust traversal of grad_fn.next_functions that handles tuples and nodes.
    """
    if not paramTensor.requires_grad:
        return False
    g = torch.autograd.grad(outTensor, paramTensor, allow_unused=True, retain_graph=True)
    return g[0] is not None

def printGraph(fn, depth=0):
    """
    Recursively print the computation graph for a given torch.autograd.Function or leaf tensors.

    Args:
        fn: A torch.autograd.Function or None
        depth: Indentation level for the current operation
    """
    if fn is None:
        return  # Base case: No further graph
    # Print the current function name
    print(" " * depth + f"{type(fn).__name__}", flush=True)
    # Traverse the next functions in the computation graph
    for nextFn, _ in fn.next_functions:
        if nextFn is not None:
            # Recursively print the connected operations
            printGraph(nextFn, depth + 2)

def putInMode(model: nn.Module, modelMode: ModelMode):

    if isinstance(model, DDP):
        model = model.module

    if modelMode == ModelMode.TRAINING:
        model.train()
        model.requires_grad_(True)
    else:
        model.zero_grad()
        model.eval()
        model.requires_grad_(False)

def createKAN(
    inpDim: int, 
    outDim: int,
    widths: List[int], 
    baseNonLin='identity'
):
    # TODO: Make all config.
    hidden = [inpDim] + widths + [outDim]
    kan    = KAN(
        hidden, 
        is_logging=True, 
        # KANLinear arguments
        grid_size=7, 
        spline_order=2, 
        grid_eps=0.02, # fix uniform grid
        # TODO: Check for "enable_coord_transform" and ignore it in the class
        grid_range=[0.0, 1.0],
        scale_spline=1.0, 
        scale_base=1.0, # smaller base so spline captures curvature
        enable_standalone_scale_spline=True, 
        base_activation=nn.Identity, 
        enable_gating=True, 
        gate_hidden_factor=1, 
        enable_coord_transform=True,  # new
        coord_transform_eps=1e-6
    )
    return kan

def createFCN(
    inpDim: int, 
    outDim: int,
    widths: List[int], 
    nonLins='tanh', 
    hasBias=True,
    outHasBias=False, 
    isWeightNorm: bool=True, 
    epsNrm: float=1e-8
):
    """
    Creates a fully-connected neural network. Note that, the output layer is not
    associated with any non-linearity.

    Args:
        inpDim (int): input dimension
        outDim (int): output dimension
        widths (List[int]): number of perceptrons at each layer
        nonLins (str, List[str]): non-linearity applied to the output of each hidden layer.
            If it is of type 'str', then the output of every hidden unit is subject to 
            the same non-linear function (default: 'tanh')
        hasBias (boolean): Should every hidden layer have bias parameters (default: True)
        outHasBias (boolean): Should the output layer have bias parameters (default: False)
        isWeightNorm (boolean): Should wrap every "LinearLayer" with weight_norm (default: True).
    """
    if isinstance(nonLins, str):
        nonLins = [nonLins]*len(widths)
    elif isinstance(nonLins, list):
        assert len(nonLins) == len(widths), \
        (
            f"Number of non-linearity should be equal to the number of "
            f"hidden layers!"
        )
    else:
        raise ValueError("nonLins should either be of type str or List[str]")

    layers = []
    curIn  = inpDim
    for w, n in zip(widths, nonLins):
        if isWeightNorm:
            layer = VmapFriendlyWeightNorm(nn.Linear(curIn, w, bias=hasBias), name='weight', dim=0, eps=epsNrm)
        else:
            layer = nn.Linear(curIn, w, bias=hasBias)
        layers.append(layer)
        layers.append(smoothNonLinearities[n]()) # TODO: negative_slope=0.1, inplace=True Do not forget negative_slope=0.1 here
        curIn = w
    if isWeightNorm:
        outLayer = VmapFriendlyWeightNorm(nn.Linear(curIn, outDim, bias=outHasBias), name='weight', dim=0, eps=epsNrm)
    else:
        outLayer = nn.Linear(curIn, outDim, bias=outHasBias)
    layers.append(outLayer)
    return nn.Sequential(*layers)

def createPolynomialLinear(
    inpDim: int, 
    outDim: int, 
    degree: int, 
    isIncludeBias: bool=True, 
    inputShift: torch.Tensor=None, 
    inputScale: torch.Tensor=None, 
    outHasBias: bool=False, 
    initScale: float=1e-2, 
):
    return PolynomialLinear(
        inpDim=inpDim, 
        outDim=outDim, 
        degree=degree, 
        isIncludeBias=isIncludeBias, 
        inputShift=inputShift, 
        inputScale=inputScale, 
        outHasBias=outHasBias, 
        initScale=initScale,
    )

def createKANDict(
    inpDim: int,
    outDim: int,
    gridSize: int=8,
    splineOrder: int=3,
    gridRange=(-1.0, 1.0),
    featureOrder: int=2,
    coeff: torch.Tensor=None
):
    """
    Creates a KAN-style fixed nonlinear dictionary with linear coefficients.

    Unlike the trainable KAN, this dictionary has no trainable coordinate
    transform, no gating, no spline scaler, and no grid update.  For fixed input
    x, the output is exactly linear in the flattened coefficient vector:

        forward(x).reshape(-1) = responseMatrix(x) @ flatCoeff().

    This is the representation intended for finite-basis/nullspace symmetry
    discovery.
    """
    return KANDict(
        inFeatures=inpDim,
        outFeatures=outDim,
        gridSize=gridSize,
        splineOrder=splineOrder,
        gridRange=gridRange,
        featureOrder=featureOrder,
        coeff=coeff
    )

def D(
    func: torch.Tensor, 
    points: torch.Tensor, 
    x: List[int], 
    fiber: List[int], 
    higherOrderDerivs: torch.Tensor
):
    """
    Compute the total derivative of 'func' with respect to 'x', using the chain rule.

    Args:
    func (torch.Tensor): Functions to differentiate of shape (B, F).
    points (torch.Tensor): Points: A collection of coordinate samples used as input locations 
        for calculating derivatives with respect to the corresponding variables. It should be 
        of shape (B, D).
    x (List[int]): Indices into independent coordinates of size P.
    fiber (List[int]): Indices into fiber coordinates.
    higherOrderDerivs (torch.Tensor): One-higher-order-derivative coordinates of each fiber 
        coordinate. Therefore, it is of shape (B, Fi, P), e.g.:
        'u' and 'u_x' are associated with (u_x, u_y, u_t), (u_{xx}, u_{xy}, u_{xt}), resp., 
        in case of P=3 with coordinate labels 'x', 'y', and 't'.
    Returns:
        (torch.Tensor): Total derivative of 'func' with respect to 'x' of shape (B, F).
    """
    if not (func.requires_grad and points.requires_grad):
        raise RuntimeError(
            "'func' and 'points' must have requires_grad=True for 'total derivation'."
        )
    len(x)
    len(fiber)
    F     = func.size(-1)
    Func  = torch.sum(func, dim=0) # (F)
    df_dz = torch.autograd.grad(
        outputs=Func, # (F) 
        inputs=points, # (B, D) 
        grad_outputs=torch.eye(F).to(points.device),
        create_graph=True, 
        retain_graph=True, 
        allow_unused=True, 
        is_grads_batched=True, 
        materialize_grads=True
    )[0]  # Shape (F, B, D)
    df_dz = df_dz.permute(1, 0, 2).contiguous() # (B, F, D)
    df_dx = df_dz[..., x] # (B, F, P)
    df_du = df_dz[..., fiber] # (B, F, Fi)
    # Compute \\frac{\\partial f}{\\partial u}*u_x:
    df_du_ux = torch.mul(
        df_du.unsqueeze(-1), # (B, F, Fi, 1)
        higherOrderDerivs.unsqueeze(1) # (B, 1, Fi, P)
    ) # (B, F, Fi, P)
    df_du_ux = df_du_ux.sum(dim=2) # (B, F, P)
    return df_dx+df_du_ux # (B, F, P)

def compareStateDicts(a: dict, b: dict, strict: bool = True, atol=0.0, rtol=0.0):
    aKeys = set(a.keys())
    bKeys = set(b.keys())

    missingKeys    = aKeys - bKeys
    unexpectedKeys = bKeys - aKeys

    if strict and (missingKeys or unexpectedKeys):
        raise KeyError(
            f"State dict mismatch. Missing keys: {missingKeys}; "
            f"Unexpected keys: {unexpectedKeys}"
        )

    commonKeys = aKeys & bKeys
    mismatched = []

    for key in commonKeys:
        av = a[key]
        bv = b[key]

        if isinstance(av, torch.Tensor) and isinstance(bv, torch.Tensor):
            same = (
                av.shape == bv.shape and
                av.dtype == bv.dtype and
                torch.allclose(av, bv, atol=atol, rtol=rtol)
            )
        else:
            same = (av == bv)

        if not same:
            mismatched.append(key)

    if strict and mismatched:
        raise ValueError(f"State values differ for keys: {mismatched}")

    return {
        "missingKeys": missingKeys,
        "unexpectedKeys": unexpectedKeys,
        "mismatchedKeys": mismatched,
    }

def saveModel(
    model, 
    modelFile
):
    try:
        if isinstance(model, DDP):
            model = model.module
        modelDict = copy.deepcopy(model.state_dict())
        torch.save(modelDict, modelFile)
    except Exception as e:
        print(f"Error saving the model into {modelFile}: {e}")

def loadModel(
    modelFile,
    model, 
    device,
    mapLocation,
    isDist=True,
    regexp=None,
    printLdW=True
):
    """
    Load distributed/non-distributed models. It allows user to specify a regular expression 
    to load a subset of parameters. For example, if you have a model with a list of parameter names
    '*_paramList.idx.*', then:
        regexp = r''
        for idx in passiveSGs:
            regexp = regexp+r'(.*_paramList.{idx}..*)|'
        regexp = regexp[:-1] # Remove the last "|"
    Args:
        modelFile (str): 'pth' file to restore the saved model via 'saveModel' function.
        model (torch.nn.Model): Model, whose parameters to be loaded.
        device (torch.device): Device to move model to.
        mapLocation (dict): See torch.load for details.
        isDist (bool): Flag indicating whether the model has to be wrapped with 'DistributedDataParallel' 
            object (default: True).
        regexp (str): A regular expression to match a subset of parameters to be loaded 
            (default: None). 
        printLdw (bool): Flag indicating whether to print out loaded weights (default: True).
    """
    try:
        print(f'  +Loading model from {modelFile}...', flush=True)
        trainedDic = torch.load(
            modelFile, 
            map_location=mapLocation, 
            weights_only=True
        )
        stateDic = model.state_dict()
        if regexp:
            pattern    = re.compile(regexp)
            trainedDic = OrderedDict(
                [(k, v) for k, v in trainedDic.items() if pattern.match(k)]
            )
        # Print out keys to be updated -- LdW stands for Loaded weights
        if printLdW:
            weightKeys = ''
            for k, _ in trainedDic.items():
                weightKeys = weightKeys+f'\t  *{k}\n'
            weightKeys = weightKeys[:-1]
            print(f'\t-Loaded weights:\n{weightKeys}', flush=True)
        # Load state dictionary into our model
        stateDic.update(trainedDic)
        model.load_state_dict(stateDic, strict=False)
        if isDist:
            model = DDP(
                model, 
                # For 'cpu' models, both should be set to None.
                # Since we only employ singleNode multi/single 
                # device schemes, 'output_device=None' always.
                device_ids=(
                    None if device == torch.device('cpu') else [device]
                ), 
                output_device=None
            )
        return model
    except Exception as e:
        print(f"Error loading the model from {modelFile}: {e}")
        raise RuntimeError(f"Loading the model failed!")


class CompoundModule(nn.Module):
    """
    A trainable module consisting of N "identical" subnetworks (MLPs),
    bundled into a single module and evaluated in parallel via vmap
    (stack_module_state is executed ONLY ONCE in __init__, not per forward).

    @note: This module cannot be used with modules wrapped by "BatchNorm1d" and/or "iResNETBlock"
    @note: We use the naming convention "_camelStyle" for fields across all modules in "model" 
        package.
    """
    def __init__(self, subModules: List[nn.Module], paramGroups: List[int] = None):
        super().__init__()
        self._numSubMods = len(subModules)
        self._subModules = nn.ModuleList(subModules)
        self._isInitComp = False
        if paramGroups:
            self._paramGroups = paramGroups
        else:
            self._paramGroups = [0, self._numSubMods]
        # Keep a prototype for functional_call
        self._prototype = self._subModules[0]
        # Logger instance per submodule, if any provided
        self._loggers = []
        for layer in subModules:
            if hasattr(layer, "logger"):
                self._loggers.append(layer.logger)
            else:
                self._loggers.append(None)
        # Turn off the logging facility on the prototype
        if hasattr(self._prototype, "is_logging"):
            setattr(self._prototype, "is_logging", False)
        elif hasattr(self._prototype, "isLogging"):
            setattr(self._prototype, "isLogging", False)
        # Fields required outside 'vmap' call; but returned by the "forward" routine
        if self.isKAN:
            self._lastScale = None
        # Construct 'vmap'-functional once
        self._forwardFunc = vmap(self._callFN, (0, 0, None))

    def _callFN(self, params, buffers, xSingle, **kwargs):
        return functional_call(self._prototype, (params, buffers), args=(xSingle,), kwargs=kwargs)

    def afterInitialization(self):
        """
        After initializing submodules, this function should be called to stack the states of 
        these individual models to create a single composite module.
        """
        # Avoid multiple calls to "afterInitialization"
        if self._isInitComp:
            return
        # --- Cache the stacked parameters and buffers once ---
        batchedParams, batchedBuffers = stack_module_state(self._subModules)
        # Register all stacked parameters
        self._grpParams  = []
        self._grpBuffers = []
        for i, grp in enumerate(range(len(self._paramGroups)-1)):
            stIdx     = self._paramGroups[grp]
            enIdx     = self._paramGroups[grp+1]
            suffix    = f"_grp__{i}"
            myParams  = {}
            myBuffers = {}
            for name, tensor in batchedParams.items():
                safeName = name.replace('_', '').replace('.', '_')
                grpP     = tensor[stIdx:enIdx, ...].contiguous()
                grpP     = nn.Parameter(grpP)
                self.register_parameter(safeName+suffix, grpP)
                myParams[name] = grpP
            self._grpParams.append(myParams)
            # Register all stacked buffers (if any)
            for name, tensor in batchedBuffers.items():
                safeName = name.replace('_', '').replace('.', '_')
                grpB     = tensor[stIdx:enIdx, ...].contiguous()
                grpB     = nn.Parameter(grpB)
                self.register_buffer(safeName+suffix, grpB)
                myBuffers[name] = grpB
            self._grpBuffers.append(myBuffers)
        # Detach all params/buffers to avoid them to be returned 
        # by methods, such as "parameters/named_parameters"
        del self._subModules
        removeParamsRecursively(self._prototype)
        removeBuffersRecursively(self._prototype)
        # Signal "initialization complete"
        self._isInitComp = True

    def _concatParamDict(self):
        # returns param dict[str, Tensor] with leading dim N = N_1 + ... + N_g
        if len(self._grpParams) < 2:
            return self._grpParams[0]
        paramsAll = {}
        for name in self._grpParams[0].keys():
            paramsAll[name] = torch.cat(
                [grp[name] for grp in self._grpParams], 
                dim=0
            )
        return paramsAll

    def _concatBufferDict(self):
        # returns buffer dict[str, Tensor] with leading dim N = N_1 + ... + N_g
        if len(self._grpBuffers) < 2:
            return self._grpBuffers[0]
        buffersAll = {}
        for name in self._grpBuffers[0].keys():
            buffersAll[name] = torch.cat(
                [grp[name] for grp in self._grpBuffers], 
                dim=0
            )
        return buffersAll

    def _processInterm(self, interm: tuple):
        if self.isKAN:
            self._lastScale = interm[0] # (N, all_in)

    def _prepKANCall(
        self, 
        x: torch.Tensor, 
        myParams: Dict[str, torch.Tensor], 
        myBuffers: Dict[str, torch.Tensor], 
        **kwargs
    ):
        ###### WARNING: 'update_grid' is not compatible with 'vmap' ######
        if (
            'update_grid' in kwargs and 
            kwargs['update_grid']
        ):
            batchedCallManual(
                self._prototype, 
                'update_grid', 
                myParams, 
                myBuffers, 
                x
            )
            kwargs['update_grid'] = False
        kwargs['is_vmap_call'] = True
        ###### WARNING: 'update_grid' is not compatible with 'vmap' ######
        return kwargs

    def forward(self, x: torch.Tensor, **kwargs):
        """
        x: (batch_dim (B), input_dim (K)) -> returns (batch_dim, num_subnets (N) * output_dim (D))
        (for batched inputs, vmap() *outside* this module)
        """
        myParams  = self._concatParamDict()
        myBuffers = self._concatBufferDict()    
        # Prepare KANs before dispatching call to 'forward'
        if self.isKAN:
            kwargs = self._prepKANCall(x, myParams, myBuffers, **kwargs)
        # Execute 'forward' calls
        B      = x.size(0)
        output = self._forwardFunc(myParams, myBuffers, x, **kwargs) # (N, B, D)
        # Process any intermediate output tensors
        if isinstance(output, tuple):
            result, interm = output[0], output[1:]
            self._processInterm(interm)
        else:
            result = output

        # Return the actual outcome of underlying submodules
        return result.permute(1, 0, 2).contiguous().view(B, -1) # (B, NxD)

    def getSubModParam(self, idx: int, name: str=None):
        if not self._isInitComp:
            raise RuntimeError("CompoundModule has not been initialized yet!")
        # Determine the group it belongs to
        grpIdx = 0
        for g in range(len(self._paramGroups)-1):
            if idx < self._paramGroups[g+1]:
                break
            grpIdx += 1
        myParams  = self._grpParams[grpIdx] # Dict[str, torch.Tensor]
        withinIdx = idx - self._paramGroups[grpIdx]
        # Extract submodule parameter with name
        if name:
            param = myParams[name] # torch.Tensor
            return param[withinIdx, ...]
        # Extract all submodule parameters
        subModParamDict = {}
        for n, p in myParams.items():
            subModParamDict[n] = p[withinIdx, ...]
        return subModParamDict

    def getGrpParam(self, grpIdx: int, name: str=None):
        if not self._isInitComp:
            raise RuntimeError("CompoundModule has not been initialized yet!")
        # Extract group parameters with name
        if name:
            return self._grpParams[grpIdx][name] # torch.Tensor
        return self._grpParams[grpIdx] # Dict[str, torch.Tensor]

    def saveLog(self, filePath: str):
        fileName, ext = filePath.split(".")
        for i, logger in enumerate(self._loggers):
            if logger is None: # Replacement for "is_logging" / "isLogging"
                continue
            filePath      = f"{fileName}_sub#{i+1}.{ext}"
            if hasattr(logger, "save_log"):
                logger.save_log(filePath)
            else:
                logger.saveLog(filePath)

    def getLogEntry(self, entry: str):
        logSubMods = []
        for i, logger in enumerate(self._loggers):
            if logger is None: # Replacement for "is_logging" / "isLogging"
                logSubMods.append(None)
                continue
            if hasattr(logger, "get_log_entry"):
                logSubMods.append(logger.get_log_entry(entry))
            else:
                logSubMods.append(logger.getLogEntry(entry))
        return logSubMods

    def regLoss(self, **kwargs):
        if isinstance(self._prototype, KAN):
            return self._kanRegLoss(**kwargs)
        else:
            warnings.warn(f"{type(self._prototype)} has no regularization support")
            return 0.
    # ########################### #
    # B-splines-based KAN-related #
    # ########################### #
    def updateGrid(self, x: torch.Tensor, margin=1e-4):
        if not self.isKAN:
            warnings.warn(f"{type(self._prototype)} has no grid-update facility")
        myParams  = self._concatParamDict()
        myBuffers = self._concatBufferDict()    
        batchedCallManual(
            self._prototype, 
            'update_grid', 
            myParams, 
            myBuffers, 
            x
        )

    def _kanRegLoss(self, isDisableLogging=False, **kwargs):
        myParams  = self._concatParamDict()
        myBuffers = self._concatBufferDict()    
        (
            regLoss, # (N)
            # Logging info
            loss, # (N, L)
            lastScale, # (N, all_in)
            coefL1, # (N, L)
            coefDiff, # (N, L)
            entropy,  # (N, L)
            baseL1 # (N, L)
        ) = batchedCall(
            self._prototype, 
            'regularization_loss', 
            myParams, 
            myBuffers, 
            self._lastScale, # (N, all_in)
            argsMapIdx=(0, ), # For (_lastScale, )
            is_disable_logging=isDisableLogging, 
            is_vmap_call=True, 
            **kwargs
        )
        # Logging regularization info
        if not isDisableLogging:
            for i, logger in enumerate(self._loggers):
                if logger is None: # Replacement for "is_logging" / "isLogging"
                    continue
                logger.add_log_entry(
                    loss[i, :], 
                    lastScale[i, :], 
                    coefL1[i, :], 
                    coefDiff[i, :], 
                    entropy[i, :], 
                    baseL1[i, :]
                )
        return regLoss.mean()
    # ########################### #
    # B-splines-based KAN-related #
    # ########################### #

    @property
    def prototype(self):
        return self._prototype

    @property
    def numSubMods(self):
        return self._numSubMods

    @property
    def paramGroups(self):
        return self._paramGroups

    @property
    def isInitComp(self):
        return self._isInitComp

    @property
    def myParamNames(self):
        if not self._isInitComp:
            raise RuntimeError("CompoundModule has not been initialized yet!")
        return self._grpParams[0].keys()

    @property
    def myBufferNames(self):
        if not self._isInitComp:
            raise RuntimeError("CompoundModule has not been initialized yet!")
        return self._grpBuffers[0].keys()

    @property
    def isKAN(self):
        return isinstance(self._prototype, KAN)


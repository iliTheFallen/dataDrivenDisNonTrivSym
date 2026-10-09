import math
import numpy as np
import os
from typing import List, Union
from tqdm import tqdm
from multiprocessing import Pool
import torch


from disNonTriSym.eqn.equation import Equation
from disNonTriSym.eqn.eqn_mapping import EQN_MAPPING
from disNonTriSym.config import model_conf as mc
from disNonTriSym.config.config_mgr import ConfigMgr
from disNonTriSym.config.eqn_conf import EqnConf
from disNonTriSym.config.data_gen_conf import DataGenConf, DataGenerationMode
from disNonTriSym.data.gen import istarmap  # Patch the pool object with istarmap
from disNonTriSym.data import data_utils as du
from disNonTriSym.model import model_utils as mu
from disNonTriSym.model.vector_field import VectorField
from disNonTriSym.model.generators import Generators, SymGenType
from disNonTriSym.model.cust_symGen import CustSymGenerator
from disNonTriSym.trainTest.trainer import MASTER_PROC
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.utils.vec_field_mapping import vecFieldFac

# ###########################################################################
# #################### Equation Shell Dataset Generation ####################
# ###########################################################################
def _rndEqnShell(
    args, 
    saveDir, 
    domain: np.ndarray, 
    numSmpl: int, 
    projectTol: float, 
    projectMaxIter: float, 
    projectBatchSize: float, 
    fiberScale: float
):
    from disNonTriSym.data.gen.random_eqnShell_generator import RandomEqnShellGenerator

    rndEqnShellDataGen = RandomEqnShellGenerator(
        EQN_MAPPING[args.eqn_eqnName](args), 
        domain,
        numSmpl,
        numCores=args.datagen_numCores, 
        file=os.path.join(saveDir, args.datagen_file), 
        isPerturbedSamples=args.datagen_isPerturbedSamples, 
        perturbedEps=args.datagen_perturbedEps, 
        shellProjectTol=args.datagen_eqnShell_projectTol, 
        shellProjectMaxIter=args.datagen_eqnShell_projectMaxIter, 
        shellProjectBatchSize=args.datagen_eqnShell_projectBatchSize, 
        shellFiberScale=args.datagen_eqnShell_fiberScale,
        perturbThreshold=args.datagen_perturbThreshold,
        perturbMaxAttempts=args.datagen_perturbMaxAttempts,
        perturbBatchSize=args.datagen_perturbBatchSize
    )

    return rndEqnShellDataGen

# Add all functions defined above to the following dictionary
EQN_SHELLS = {
    "RandomEqnShellGenerator" : _rndEqnShell
}

def _prepareConfigEquationShell(args):
    domainSt = np.asarray(args.datagen_domainSt, dtype=np.double)
    domainEn = np.asarray(args.datagen_domainEn, dtype=np.double)
    domain   = np.stack([domainSt, domainEn], axis=-1) # (P, 2)
    numSmpl  = np.asarray(args.datagen_numSmpl, dtype=int)
    # Commone fields for all "Equation Shell" dataset generation
    projectTol       = args.datagen_eqnShell_projectTol
    projectMaxIter   = args.datagen_eqnShell_projectMaxIter
    projectBatchSize = args.datagen_eqnShell_projectBatchSize
    fiberScale       = args.datagen_eqnShell_fiberScale
    print(
        f"\t-projTol / projMaxIter / projBS / fiberScale: "
        f"{args.datagen_eqnShell_projectTol} / {args.datagen_eqnShell_projectMaxIter} / "
        f"{args.datagen_eqnShell_projectBatchSize} / {args.datagen_eqnShell_fiberScale}"
    )
    return (
        domain, numSmpl, 
        projectTol, projectMaxIter, projectBatchSize, fiberScale
    )

# ###########################################################################
# #################### Solution Graph Dataset Generation ####################
# ###########################################################################
IC_FUNCS = {
    "ZeroFunc": du.ZeroFunc, 
    "Heaviside": du.Heaviside, 
    "MVN": du.MVN
}

def _WaveEqn2DWithNoExtFnU0(
    args, 
    saveDir, 
    domain, 
    srcDomain, 
    numSmpl, 
    meanVec, 
    varVec
):
    from disNonTriSym.data.gen.waveEqn2D_withNoExtFnU0 import WaveEqn2DWithNoExtFnU0
    ut0Name   = args.datagen_icFuncs[0]
    funcArgs  = []
    domainTol = float(args.datagen_domainTol)
    # Since every function is zero-outside the srcDomain, we prepare the limits 
    # to be passed to the Heaviside-based functions
    limLo = np.asarray(
        [
            srcDomain[0, 0]-domainTol, # x-start
            srcDomain[1, 0]-domainTol # y-start
        ],
        dtype=np.double
    ) # (2)
    limHi = np.asarray(
        [
            srcDomain[0, 1]+domainTol, # x-end
            srcDomain[1, 1]+domainTol # y-end
        ],
        dtype=np.double
    ) # (2)
    lims = np.stack([limLo, limHi], axis=0) # (2, 2)
    print(f'\t-Domain limits: {lims}', flush=True)
    funcArgs.append(lims)
    if ut0Name == "MVN":
        if not args.datagen_meanVec:
            meanVec = (limLo+limHi)/2.0
        else:
            meanVec = args.datagen_meanVec
        if not args.datagen_varVec:
            varVec = ((limHi-limLo)/2.0)**2
        else:
            varVec = args.datagen_varVec
        covVec = np.eye(2, dtype=np.double)
        covVec[0, 0] = varVec[0]
        covVec[1, 1] = varVec[1]
        funcArgs.append(meanVec)
        funcArgs.append(covVec)
        print(f'\t-meanVec / covVec: {meanVec}/{covVec}', flush=True)
    waveEqn2DDataGen = WaveEqn2DWithNoExtFnU0(
        EQN_MAPPING[args.eqn_eqnName](args), 
        domain,
        numSmpl,
        IC_FUNCS[ut0Name](*funcArgs), 
        E=args.datagen_domExt, 
        srcDomain=srcDomain,
        numCores=args.datagen_numCores, 
        file=os.path.join(saveDir, args.datagen_file), 
        isNormalizedDSGen=args.datagen_isNormalizedDSGen, 
        normalizedDSSuffix=args.datagen_normalizedDSSuffix, 
        normalizedDSStatsSuffix=args.datagen_normalizedDSStatsSuffix, 
        isPerturbedSamples=args.datagen_isPerturbedSamples, 
        perturbedEps=args.datagen_perturbedEps,
        perturbThreshold=args.datagen_perturbThreshold,
        perturbMaxAttempts=args.datagen_perturbMaxAttempts,
        perturbBatchSize=args.datagen_perturbBatchSize
    )
    print(f'\t-Boundary Tolerance: {waveEqn2DDataGen.boundTol}', flush=True)
    return waveEqn2DDataGen

def _WaveEqn2DSepOfVars(
    args, 
    saveDir, 
    domain, 
    srcDomain, 
    numSmpl, 
    meanVec, 
    varVec
):
    from disNonTriSym.data.gen.waveEqn2D_sepOfVars import WaveEqn2DSepOfVars
    waveEqn2DDataGen = WaveEqn2DSepOfVars(
        EQN_MAPPING[args.eqn_eqnName](args), 
        domain, 
        numSmpl, 
        E=args.datagen_domExt, 
        numCores=args.datagen_numCores, 
        file=os.path.join(saveDir, args.datagen_file), 
        isNormalizedDSGen=args.datagen_isNormalizedDSGen, 
        normalizedDSSuffix=args.datagen_normalizedDSSuffix, 
        normalizedDSStatsSuffix=args.datagen_normalizedDSStatsSuffix, 
        isPerturbedSamples=args.datagen_isPerturbedSamples, 
        perturbedEps=args.datagen_perturbedEps, 
        k=args.datagen_waveEqn2D_k, 
        l=args.datagen_waveEqn2D_l,
        perturbThreshold=args.datagen_perturbThreshold,
        perturbMaxAttempts=args.datagen_perturbMaxAttempts,
        perturbBatchSize=args.datagen_perturbBatchSize
    )
    print(
        f"\t-k / l / omega: {waveEqn2DDataGen.k} / {waveEqn2DDataGen.l} / "
        f"{waveEqn2DDataGen.omega}"
    )
    return waveEqn2DDataGen

# Add all functions defined above to the following dictionary
EQUATIONS = {
    "WaveEqn2DWithNoExtFnU0" : _WaveEqn2DWithNoExtFnU0, 
    "WaveEqn2DSepOfVars"     : _WaveEqn2DSepOfVars
}

def _prepareConfigSolutionGraph(args):
    domainSt = np.asarray(args.datagen_domainSt, dtype=np.double)
    domainEn = np.asarray(args.datagen_domainEn, dtype=np.double)
    domain   = np.stack([domainSt, domainEn], axis=-1) # (P, 2)
    if args.datagen_srcDomainSt and args.datagen_srcDomainEn:
        srcDomainSt = np.asarray(args.datagen_srcDomainSt, dtype=np.double)
        srcDomainEn = np.asarray(args.datagen_srcDomainEn, dtype=np.double)
        srcDomain   = np.stack([srcDomainSt, srcDomainEn], axis=-1)
    else:
        srcDomain = None
    numSmpl = np.asarray(args.datagen_numSmpl, dtype=int)
    meanVec = np.asarray(args.datagen_meanVec, dtype=np.double)
    varVec  = np.asarray(args.datagen_varVec, dtype=np.double)
    return (domain, srcDomain, numSmpl, meanVec, varVec)

# ###################################################################
# ################# Vector Field Dataset Generation #################
# ###################################################################
def _setupDiscoveredGenerators(
    args,
    device: torch.device, 
    eqn: Equation, 
    numGens: int, 
    modelFileName: str, 
    checkPntGenList: list
) -> Generators:
    """@brief Load selected saved generators into a compact evaluation model.
    @param checkPntGenList Ordered saved indices; empty uses range(numGens).
    @return Strictly restored generators in requested order with saved identity.
    @note Checkpoint contents and the caller's CPU RNG state are preserved.
    """
    print("  +Setup generators...", flush=True)
    # Empty selection retains the configured discovered prefix.
    savedIndices = list(checkPntGenList) if checkPntGenList else list(range(numGens))
    trainedDic = torch.load(modelFileName, map_location=device, weights_only=True)
    selectedDic = Generators.selectedStateDict(trainedDic, savedIndices)
    # Model construction may initialize parameters randomly; evaluation loading
    # must not advance the caller's RNG stream.
    with torch.random.fork_rng(devices=[]):
        generators = SymGenTrainer.setupSymGenModel(
            args, eqn, device, len(savedIndices), rank=MASTER_PROC
        )
    print(f"  +Loading saved generators in output order: {savedIndices}", flush=True)
    generators.load_state_dict(selectedDic, strict=True)
    for savedIdx, generator in zip(savedIndices, generators):
        generator._savedGeneratorIndex = savedIdx
    generators.modelMode = mc.ModelMode.TESTING

    return generators

def _setupCustSymGenModel(
    args, 
    device: torch.device, 
    eqn: Equation, 
    discoveredGenerators: Generators, 
    custSymGenFileName: str
) -> CustSymGenerator:

    print("  +Setup CustSymGenerator model...", flush=True)
    custSymGen = CustSymGenerator(
        args.model_custSymGen_name, 
        eqn.jetSpace, 
        discoveredGenerators
    )

    print(
        "  +Restoring CustSymGenerator coefficients...", 
        flush=True
    )
    mapLocation = device
    custSymGen  = mu.loadModel(
        custSymGenFileName, 
        custSymGen, 
        device, 
        mapLocation, 
        isDist=False, 
        printLdW=True
    )
    custSymGen.modelMode = mc.ModelMode.TESTING

    return custSymGen

def _createVecFi(
    args, 
    moduleName: str, 
    vecFiName: str, 
    eqn: Equation, 
    numGens: int, 
    modelFileName: str, 
    checkPntGenList: list, 
    custSymGenFileName: str
) -> Union[Generators, VectorField]:
    """
    If both configuration options are set, then prioritize the model-restoration
    """
    if modelFileName is None:
        # I-) Vec field / Integ curve generation for analytic vector fields from 'vector field factory'
        return vecFieldFac(moduleName, vecFiName)

    # Custom coefficients refer to the complete ordered discovered prefix.
    device     = torch.device('cpu')
    generators = _setupDiscoveredGenerators(
        args, 
        device, 
        eqn, 
        numGens, 
        modelFileName, 
        checkPntGenList if custSymGenFileName is None else None
    )
    if custSymGenFileName is None:
        # II-) Vec field / Integ curve generation for discovered-symmetry generators
        return generators

    # III-) Vec field / Integ curve generation for custom symmetry generator (approximator)
    custSymGen = _setupCustSymGenModel(
        args, 
        device, 
        eqn, 
        generators, 
        custSymGenFileName
    )
    return custSymGen

def _doGenIntegCurves(
    vecField: VectorField, 
    fixedValues: np.ndarray, 
    numSteps: int, 
    evalOrder: int, 
    subspace: List[int], 
    timeInterval: np.ndarray, 
    startingPoints: np.ndarray
):
    evalOrderEff = vecField.jetSpace.order if evalOrder < 0 else evalOrder
    ncCum        = np.cumsum(vecField.jetSpace.numCoords)
    D            = int(ncCum[evalOrderEff + 1])

    fixedValues = fixedValues[:D]

    subspace = np.asarray(subspace, dtype=int)
    assert np.all(subspace < D), (
        f"Requested integral-curve subspace {subspace.tolist()} but "
        f"evalOrder={evalOrder} gives state dimension D={D}."
    )

    I = startingPoints.shape[0]

    fixedIndices     = np.delete(np.arange(D), subspace)
    fixedValuesToUse = fixedValues[fixedIndices]
    fixedValuesToUse = np.tile(
        np.expand_dims(fixedValuesToUse, axis=0), 
        (I, 1)
    ) # (I, D-2)

    stPoints                  = np.zeros((I, D), dtype=np.double)
    stPoints[:, subspace]     = startingPoints
    stPoints[:, fixedIndices] = fixedValuesToUse

    eps0     = float(timeInterval[0])
    eps1     = float(timeInterval[1])
    stepSize = abs(eps1 - eps0) / float(numSteps - 1)

    curvesList = []
    badCnt     = 0

    for k in range(stPoints.shape[0]):
        stPoint_k = stPoints[k:k+1, :]

        try:
            v0     = vecField(stPoint_k, evalOrder=evalOrder)
            v0Norm = torch.linalg.vector_norm(v0, dim=-1).item()
            vecField.invalidateLastEval()

            if not np.isfinite(v0Norm):
                raise FloatingPointError(f"Non-finite initial vector-field norm: {v0Norm}")

            if v0Norm < 1.0e-12:
                print(
                    "  +Nearly stationary starting point:\n"
                    f"\t-subspace: {subspace.tolist()}\n"
                    f"\t-k: {k}\n"
                    f"\t-startingPoint: {stPoint_k.squeeze(0).tolist()}\n"
                    f"\t-||V(p)||: {v0Norm:.4e}",
                    flush=True
                )

            # Generate integral curves of shape (I, steps, D) and of type torch.Tensor
            curve_k = vecField.generateIntegralCurves(
                timeInterval,
                stPoint_k,
                steps=numSteps,
                evalOrder=evalOrder,
                method="dopri5",
                isUnitNorm=False
            ) # (1, steps, D)

            if not torch.isfinite(curve_k).all():
                raise FloatingPointError("Non-finite values in generated integral curve.")

            curvesList.append(curve_k.cpu().detach().numpy())

        except Exception as e:
            badCnt += 1

            print(
                "  !Skipping failed integral curve:\n"
                f"\t-subspace: {subspace.tolist()}\n"
                f"\t-k: {k}\n"
                f"\t-startingPoint: {stPoint_k.squeeze(0).tolist()}\n"
                f"\t-timeInterval: {timeInterval.tolist()}\n"
                f"\t-error: {repr(e)}",
                flush=True
            )

            # Preserve array shape. Matplotlib will not draw NaN curves.
            nanCurve = np.full(
                (1, numSteps, D),
                np.nan,
                dtype=np.double
            )
            curvesList.append(nanCurve)

    curves = np.concatenate(curvesList, axis=0) # (I, steps, D)

    if badCnt > 0:
        print(
            f"  !Skipped {badCnt}/{stPoints.shape[0]} integral curves "
            f"for subspace {subspace.tolist()}.",
            flush=True
        )

    return curves

def _doGenVecFiDataset(
    vecField: VectorField, 
    evalOrder: int, 
    batch: Union[torch.Tensor, np.ndarray]
):
    evalOrderEff = vecField.jetSpace.order if evalOrder < 0 else evalOrder
    out          = vecField(batch, evalOrder=evalOrderEff) # (B, D_o)
    return out.cpu().detach().numpy()

def _generateVecFieldDataset(
    args, 
    vecFiFile: str, 
    integCurFile: str, 
    moduleName: str, 
    vecFiName: str, 
    domain: np.ndarray, 
    numSmpl: np.ndarray, 
    smplRng: np.ndarray, 
    numStart: np.ndarray, 
    fixedValues: np.ndarray, 
    timeIntervals: np.ndarray, 
    modelFileName: str, 
    checkPntGenList: list, 
    custSymGenFileName: str
):
    evalOrder = (
        args.model_evalOrder if custSymGenFileName is None 
        else args.model_custSymGen_evalOrder
    )
    numGens = args.model_savedNumGens

    # ###################################################### #
    # Create the vector field object, in the following       #
    # order of priority:                                     # 
    # 1-) A discovered generator loaded from a checkpoint    #
    # 2-) An existing vector field exposed by 'vecFieldFac'. #
    # ###################################################### #
    eqn       = EQN_MAPPING[args.eqn_eqnName](args)
    vecFields = _createVecFi(
        args, 
        moduleName, 
        vecFiName, 
        eqn, 
        numGens, 
        modelFileName, 
        checkPntGenList, 
        custSymGenFileName
    )
    vecFields = [vecFields] if isinstance(vecFields, VectorField) else vecFields

    # ##################################################### #
    # I-) Generate the dataset for the vector field itself. #
    # ##################################################### #
    if not args.datagen_isSkipVecFiGen:
        print("  +Generating vector field dataset...", flush=True)
        batchSize = args.datagen_batchSize
        smplList  = []
        for rng, ns in zip(domain, numSmpl):
            smpl = np.linspace(rng[0], rng[1], ns)
            smplList.append(smpl)
        domainMesh = du.generateMesh(smplList) # (S, P+Q)
        # Split dataset into smaller batches
        chunks    = []
        numChunks = math.ceil(domainMesh.shape[0]/float(batchSize))
        for i in range(numChunks):
            stIdx = i*batchSize
            enIdx = (
                (i+1)*batchSize if (i+1)*batchSize < domainMesh.shape[0]
                else domainMesh.shape[0]
            )
            chunks.append(domainMesh[stIdx:enIdx, ...])
        # Generate vector field dataset
        with Pool(args.datagen_numCores) as p:
            vecFiDatasets = []
            for i, vecField in enumerate(vecFields):
                savedIdx = getattr(vecField, '_savedGeneratorIndex', None)
                label = f" (saved generator v_{savedIdx})" if savedIdx is not None else ""
                print(f"\t-vecField#{i+1}{label}:", flush=True)
                iterableInp = [(vecField, evalOrder, c) for c in chunks]
                out         = list(tqdm(
                    p.istarmap(
                        _doGenVecFiDataset, 
                        iterableInp, 
                        chunksize=max(1, numChunks // args.datagen_numCores)
                    ), 
                    total=len(iterableInp), 
                    dynamic_ncols=False, 
                    ascii=True, 
                    mininterval=5.0
                ))
                vecFiDataset = np.concatenate(out, axis=0) # (S, D_o)
                # Should comply with training/validation data-split format
                index        = np.arange(vecFiDataset.shape[0]).astype(np.float64) # (S)
                index        = np.expand_dims(index, axis=-1) # (S, 1)
                vecFiDataset = np.concatenate([index, vecFiDataset], axis=-1) # (S, D_o+1)
                vecFiDatasets.append(vecFiDataset)
            vecFiDataset = np.stack(vecFiDatasets, axis=1) # (S, G, D_o+1)
        # Save vector field dataset
        with open(vecFiFile, 'wb') as f:
            print(
                f"  +Saving vector field dataset of shape {vecFiDataset.shape} into {vecFiFile}...", 
                flush=True
            )
            np.save(f, vecFiDataset)
    else:
        print("  +Skipping the generation of vector field evaluation dataset.", flush=True)
        vecFiDataset = None

    # If integral curve generation is not requested, then return
    if not args.datagen_vecField_genIntegCurves:
        return vecFiDataset

    # ################################################## #
    # II-) Generate the dataset for its integral curves. #
    # ################################################## #
    print(f"  +Generating integral curves dataset...", flush=True)
    evalOrder  = args.datagen_vecField_integCurveEvalOrder
    subspaces  = args.datagen_vecField_subspaces
    numSteps   = args.datagen_vecField_numSteps
    cooMapping = args.datagen_vecField_cooMapping
    domain     = []
    for rng, st in zip(smplRng, numStart):
        axisVals = np.linspace(rng[0], rng[1], st)

        domain.append(axisVals)
    subspaceMesh = []
    for ss in subspaces:
        xAxisVals = domain[cooMapping[ss[0]]]
        yAxisVals = domain[cooMapping[ss[1]]]
        X, Y = np.meshgrid(xAxisVals, yAxisVals)
        mesh = np.stack([X.flatten(), Y.flatten()], axis=-1) # (I, 2)
        subspaceMesh.append(mesh)
    with Pool(len(subspaces)) as p:
        integCurvesList = []
        for i, vecField in enumerate(vecFields):
            savedIdx = getattr(vecField, '_savedGeneratorIndex', None)
            label = f" (saved generator v_{savedIdx})" if savedIdx is not None else ""
            print(f"\t-vecField#{i+1}{label}:", flush=True)
            iterableInp = [
                (vecField, fixedValues, numSteps, evalOrder, ss, ti, sm) 
                for ss, ti, sm in zip(subspaces, timeIntervals, subspaceMesh)
            ]
            # Never forget to consume out asap! Otherwise, main-process suspends!
            out = list(tqdm(
                p.istarmap(
                    _doGenIntegCurves, 
                    iterableInp, 
                    chunksize=1
                ), 
                total=len(iterableInp), 
                dynamic_ncols=False, 
                ascii=True, 
                mininterval=5.0
            ))
            integCurves = np.stack(out, axis=0) # (S, I, steps, D)
            integCurvesList.append(integCurves)
        integCurves = np.stack(integCurvesList, axis=0) # (G, S, I, steps, D)
    with open(integCurFile, 'wb') as f:
        print(
            f"  +Saving integral curves of shape {integCurves.shape} into {integCurFile}...", 
            flush=True
        )
        np.save(f, integCurves)
    return vecFiDataset

def _prepareConfigVecField(saveDir, args):
    """
    This utility function is just for convenience. All path-related operations 
    and np.ndarray conversions are carried out here.
    """
    vecFiFile    = os.path.join(saveDir, args.datagen_file)
    integCurFile = os.path.join(saveDir, args.datagen_vecField_integCurveFile)
    vecFieldName = args.datagen_vecField_vecFieldName
    if vecFieldName:
        (moduleName, vecFiName) = vecFieldName.split('.')
    else:
        (moduleName, vecFiName) = (None, None)
    # Vec-field related
    domainSt = np.asarray(args.datagen_domainSt, dtype=np.double)
    domainEn = np.asarray(args.datagen_domainEn, dtype=np.double)
    domain   = np.stack([domainSt, domainEn], axis=-1) # (P+Q, 2)
    numSmpl  = np.asarray(args.datagen_numSmpl, dtype=int)
    # Integ-curve related
    rngMin      = np.asarray(args.datagen_vecField_rngMin, dtype=np.double)
    rngMax      = np.asarray(args.datagen_vecField_rngMax, dtype=np.double)
    smplRng     = np.stack([rngMin, rngMax], axis=-1) # (D, 2)
    numStart    = np.asarray(args.datagen_vecField_numStart, dtype=int) # (D)
    fixedValues = np.asarray(
        args.datagen_vecField_fixedValues, 
        dtype=np.double
    ) # (D)
    timeIntervals = np.asarray(
        args.datagen_vecField_timeIntervals, 
        dtype=np.double
    ) # (number of subspaces, 2)

    # Checkpoint restoration
    checkPntDir       = args.datagen_checkPntDir
    checkPntRestore   = args.datagen_checkPntRestore
    custSymGenRestore = args.datagen_custSymGen_checkPntRestore

    if checkPntDir and checkPntRestore:
        modelFileName = os.path.join(checkPntDir, checkPntRestore, "model.pth")
    else:
        modelFileName = None

    if checkPntDir and custSymGenRestore:
        custSymGenFileName = os.path.join(checkPntDir, custSymGenRestore, "model.pth")
    else:
        custSymGenFileName = None

    if args.datagen_checkPntGenList:
        checkPntGenList = args.datagen_checkPntGenList
    else:
        checkPntGenList = None

    return (
        vecFiFile, 
        integCurFile, 
        moduleName, 
        vecFiName, 
        domain, 
        numSmpl, 
        smplRng, 
        numStart, 
        fixedValues, 
        timeIntervals, 
        modelFileName, 
        checkPntGenList, 
        custSymGenFileName
    )

# #####################################################################
# ###################### Main Script Begins Here ######################
# #####################################################################
def main(args):
    torch.set_default_dtype(torch.double)
    saveDir = os.path.join(args.mainDir, args.datagen_sampleDir)
    if args.datagen_generationMode == DataGenerationMode.EQUATION_SHELL.value:
        commonConfig    = _prepareConfigEquationShell(args)
        eqnShellGenMode = args.datagen_eqnShell_genMode
        print(
            f'  +Creating the equationShell data generator "{eqnShellGenMode}":', 
            flush=True
        )
        dataGen = EQN_SHELLS[eqnShellGenMode](args, saveDir, *commonConfig)
        print(f'\t-stepSize: {dataGen.stepSize}', flush=True)
        samples = dataGen.generateSamples(isSave=True)
    elif args.datagen_generationMode == DataGenerationMode.SOLUTION_GRAPH.value:
        commonConfig = _prepareConfigSolutionGraph(args)
        equationName = args.datagen_equationName
        print(
            f'  +Creating the solutionGraph data generator "{equationName}":', 
            flush=True
        )
        dataGen = EQUATIONS[equationName](args, saveDir, *commonConfig)
        print(f'\t-stepSize: {dataGen.stepSize}', flush=True)
        (samples, nrmSamples) = dataGen.generateSamples(isSave=True)
        if args.datagen_circRegR > 0.0:
            print(f'  +Extracting circular region...', flush=True)
            idx     = du.extrCircReg(samples[:, ...], 2, args.datagen_circRegR)
            samples = samples[idx, ...]
            idx        = du.extrCircReg(nrmSamples[:, ...], 2, args.datagen_circRegR)
            nrmSamples = nrmSamples[idx, ...]
    elif args.datagen_generationMode == DataGenerationMode.VEC_FIELD.value:
        vecFieldConfig = _prepareConfigVecField(saveDir, args)
        if args.datagen_isSkipVecFiGen and not args.datagen_vecField_genIntegCurves:
            print(
                "  +Neither vector field evaluation nor integral curve generation is requested. "
                "Silently, finalizing the process.", 
                flush=True
            )
        if not(vecFieldConfig[-3] is None):
            assert not (vecFieldConfig[-2] is None) or args.model_savedNumGens > 0, \
            (
                "Either checkPntGenList should be specified or numGens > 0"
            )
            fileName = vecFieldConfig[-3]
            genList  = (
                f"All {args.model_savedNumGens} generators" 
                if vecFieldConfig[-2] is None 
                else vecFieldConfig[-2]
            )
            if not (vecFieldConfig[-1] is None):
                print(
                    f"  +Generating dataset for custom symmetry generator: {args.model_custSymGen_name}", 
                    flush=True
                )
            else:
                print(
                    "  +Generating vector field dataset for generators:\n"
                    f"\t-fileName: {fileName}\n"
                    f"\t-genList: {genList}", 
                    flush=True
                )
        elif vecFieldConfig[2] and vecFieldConfig[3]:
            print(
                "  +Generating vector field dataset for:\n"
                f"\t-module/vecFi: '{vecFieldConfig[2]}/{vecFieldConfig[3]}'", 
                flush=True
            )
        else:
            raise ValueError(
                "Either a model to be restored or 'datagen_vecField_vecFieldName' "
                "should be set properly!"
            )
        # Routine to generate both vector-field and integral-curve datasets. However, 
        # it only returns vector field dataset for further training/validation split.
        # Generated integral curves are already stored in the routine itself.
        samples = _generateVecFieldDataset(args, *vecFieldConfig)
    else:
        raise ValueError(f"Invalid DataGenerationMode: {args.datagen_generationMode}")

    print("*"*50, flush=True)

    # Split samples into train/valid datasets and save them
    filePrefix = f'{args.datagen_file.split(".")[0]}'
    if not(samples is None) and args.datagen_dsRatio > 0.:
        print(
            f'  +Splitting dataset-{filePrefix} into train/valid '
            'datasets and saving them...',
            flush=True
        )
        du.splitValidTrainDS(
            samples, 
            args.datagen_dsRatio, 
            filePrefix,
            saveDir, 
            isSave=True, 
            isResetIdx=True
        )
        if ( 
            args.datagen_generationMode == DataGenerationMode.SOLUTION_GRAPH.value and 
            args.datagen_isNormalizedDSGen
        ):
            print(
                '  +Splitting normalized dataset-{filePrefix} into train/valid '
                'datasets and saving them...',
                flush=True
            )
            du.splitValidTrainDS(
                nrmSamples, 
                args.datagen_dsRatio, 
                f"{filePrefix}_{args.datagen_normalizedDSSuffix}", 
                saveDir, 
                isSave=True, 
                isResetIdx=True
            )


    print(f'Generating dataset-{filePrefix} succeeded!', flush=True)

if __name__ == '__main__':
    # Prepare configuration
    dataGenParser = ConfigMgr(parserDescr="Parser for the data generation management")
    dataGenParser.addConfig(EqnConf())
    dataGenParser.addConfig(mc.ModelConf())
    dataGenParser.addConfig(DataGenConf())
    args = dataGenParser.prepInpArgs()
    print("***Config options for Data-Generation Management:", flush=True)
    print(str(dataGenParser))
    main(args)

import math
import numpy as np
from typing import List, Callable
from abc import ABC, abstractmethod
from tqdm import tqdm
from multiprocessing import Pool
from findiff import Diff
import torch

from disNonTriSym.config.data_gen_conf import DataGenConf
from disNonTriSym.data.gen import istarmap  # Patch the pool object with istarmap
from disNonTriSym.eqn.equation import Equation
import disNonTriSym.data.data_utils as du


GEN_MODE_SOLUTION  = "solutionGraph"
GEN_MODE_EQN_SHELL = "eqnShell"


class DataGenerator(ABC):
    """
    Abstract class for generating sample points in a jet space.

    Attributes:
        _eqn (Equation): A representation of the DE system.
        _domain (np.ndarray): Set of start and end value pairs for each independent coordinate. It is of shape (indepCoords, 2).
        _numSmpl (np.ndarray): Number of samples for each independent coordinate. It is of shape (indepCoords,).
        _icFuncs (List[Callable]): List of functions defining initial conditions.
        _numCores (int): Number of CPU cores used for multiprocessing.
        _file (str): File path for saving the generated dataset.
        _stepSize (np.ndarray): Step size for each independent coordinate.
        _rspMesh (np.ndarray): Response mesh in the domain. It is of shape (number of samples, number of independent coordinates).
    @note TODO: Change it to operate on multiple dependent variables.
    """
    # TODO: Add shell-related parameters to the comments section.
    def __init__(
        self, 
        eqn: Equation, 
        domain: np.ndarray,
        numSmpl: np.ndarray, 
        sampleMode: str=GEN_MODE_SOLUTION, 
        icFuncs: List[Callable]=None, 
        E=1,
        srcDomain=None,
        numCores=4, 
        file='./dataset.npy', 
        isNormalizedDSGen: bool=True, 
        normalizedDSSuffix='nrm', 
        normalizedDSStatsSuffix: str='nrmStats', 
        isPerturbedSamples: bool=False, 
        perturbedEps: float=1.0, 
        shellProjectTol: float=1e-10,
        shellProjectMaxIter: int=5, 
        shellProjectBatchSize: int=8192, 
        shellFiberScale: float=1.0,
        perturbThreshold: float=DataGenConf.datagen_perturbThreshold,
        perturbMaxAttempts: int=DataGenConf.datagen_perturbMaxAttempts,
        perturbBatchSize: int=DataGenConf.datagen_perturbBatchSize
    ):
        """
        Initializes the DataGenerator object.

        @param perturbThreshold Off-shell direction visibility threshold, independent of grid spacing.
        @param perturbMaxAttempts Random perturbation search/recovery attempt limit.
        @param perturbBatchSize Ordered unshuffled multiprocessing task batch size.
        Args:
            eqn (Equation): A representation of the DE system.
            domain (np.ndarray): Set of start and end value pairs for each 
                independent coordinate. It is of shape (indepCoords, 2).
            numSmpl (np.ndarray): Number of samples for each independent coordinate. 
                It is of shape (indepCoords,).
            icFuncs (List[Callable]): List of functions for initial conditions (default: None).
            E (int): Extension of the boundary to rid of irregularities occured on 
                it when taking derivatives of 'u(x, t)'.
            srcDomain (np.ndarray, optional): Source domain for cases where the 
                source and response domains differ. It is of shape (indepCoords, 2).
            numCores (int, optional): Number of CPU cores to use. Defaults to 4.
            file (str, optional): Path to save the generated dataset. Defaults to
                './dataset.npy'.
            isNormalizedDSGen (bool): Flag indicating whether to generate the normalized dataset 
                alongside the original dataset (default: True).
            normalizedDSSuffix (str): Suffix to be appended to the name of the file that stores 
                normalized dataset (default: 'nrm').
            normalizedDSStatsSuffix (str): Suffix to be appended to the name of the file that 
                stores normalized stats (default: 'nrmStats').
            isPerturbedSamples (bool): Whether to generate the sample dataset by appending its perturbed 
                sample dataset (default: False).
            perturbedEps (float): Parameter to scale smooth perturbation function used for generating 
                perturbed sample dataset (default: 1.0)
        """
        self._eqn        = eqn
        self._jetSpace   = eqn.originalJS
        self._numSmpl    = numSmpl
        self._sampleMode = sampleMode
        self._icFuncs    = icFuncs
        self._E          = E
        self._numCores   = numCores
        self._file       = file
        self._isNormalizedDSGen       = isNormalizedDSGen
        self._normalizedDSSuffix      = normalizedDSSuffix
        self._normalizedDSStatsSuffix = normalizedDSStatsSuffix
        self._isPerturbedSamples      = isPerturbedSamples
        self._perturbedEps            = perturbedEps
        self._perturbThreshold        = perturbThreshold
        self._perturbMaxAttempts      = perturbMaxAttempts
        self._perturbBatchSize        = perturbBatchSize
        (
            self._stepSize, 
            self._rspMesh
        ) = DataGenerator._genDomainSmpl(domain, numSmpl=numSmpl)
        self._shellProjectTol       = shellProjectTol
        self._shellProjectMaxIter   = shellProjectMaxIter
        self._shellProjectBatchSize = shellProjectBatchSize
        self._shellFiberScale       = shellFiberScale

        if srcDomain is not None:
            (
                self._srcNumSmpl, 
                self._srcMesh 
            ) = DataGenerator._genDomainSmpl(
                srcDomain, 
                stepSize=self._stepSize
            )

    @staticmethod
    def _genDomainSmpl(domain : np.ndarray, numSmpl=None, stepSize=None):
        """
        Generates a domain sampling mesh.

        Args:
            domain (np.ndarray): Domain bounds for each independent coordinate.
            numSmpl (np.ndarray, optional): Number of samples for each coordinate.
            stepSize (np.ndarray, optional): Step size for each coordinate.

        Returns:
            tuple: Step size and domain mesh if numSmpl is provided.
            np.ndarray: Domain mesh if stepSize is provided.
        """
        smplList = []
        if not (stepSize is None):
            numSmplList = []
            for i, rng in enumerate(domain):
                # Number of intervals + 1
                ns   = math.floor((rng[1] - rng[0]) / stepSize[i] + 1.0)
                smpl = rng[0] + np.arange(0, ns) * stepSize[i]
                numSmplList.append(ns)
                smplList.append(smpl)
            output = np.asarray(numSmplList, dtype=int)
        elif not (numSmpl is None):
            stepSizeList = []
            for rng, ns in zip(domain, numSmpl):
                smpl, step = np.linspace(rng[0], rng[1], ns, dtype=np.float64, retstep=True)
                stepSizeList.append(step)
                smplList.append(smpl)
            output = np.asarray(stepSizeList, dtype=np.float64)
        else:
            raise ValueError("Either numSmpl or stepSize should be set")
        domainMesh = du.generateMesh(smplList) # (S, P)
        return (output, domainMesh)

    @abstractmethod
    def _generateU(self, *smpl) -> float:
        """
        Abstract method to evaluate the solution `u` at a given domain sample.

        Args:
            smpl (tuple): A row of sample points in the domain.

        Returns:
            float: Scalar value of `u` at the given sample point.
        """
        raise NotImplementedError("Subclasses should implement the _generateU method")

    @abstractmethod
    def _sampleShellFiberCoords(self, S: int, F: int) -> np.ndarray:
        """
        Abstract method to sample fiber coordinates.

        Args:
            S (int): Number of samples to generate.
            F (int): Dimension of the fiber.

        Returns:
            np.ndarray: An ndarray of shape (S, F) containing fiber samples.
        """
        raise NotImplementedError("Subclasses should implement the _sampleShellFiberCoords method")

    def _doGenPertDataset(self, samples: torch.Tensor):
        torch.set_num_threads(1)
        pertSamples = du.offShellSample(
            self._eqn, 
            samples, 
            self._perturbedEps, 
            threshold=self._perturbThreshold,
            maxAttempts=self._perturbMaxAttempts,
            pertScheme=du.PERT_SCHEME_RAN
        )
        return pertSamples

    def _generatePertDataset(self, jetSpaceSmpl: np.ndarray, p: Pool)-> np.ndarray:
        # Prepare input dataset in mini batches
        jetSpaceSmpl = torch.from_numpy(jetSpaceSmpl)
        dataLoader   = du.createTensorDL(jetSpaceSmpl, self._perturbBatchSize)
        batchArgs    = [tensorTuple for tensorTuple in dataLoader]
        del dataLoader
        # Perturb input dataset
        pertSamples  = list(tqdm(
            p.istarmap(self._doGenPertDataset, batchArgs), 
            total=len(batchArgs)
        ))
        # Concatenate batches into a single input dataset
        pertJetSpaceSmpl = torch.concatenate(pertSamples, dim=0).numpy()
        return pertJetSpaceSmpl # (S, D)

    # ################################################################################################
    # ############################### Solution Graph Sample Generation ###############################
    # ################################################################################################

    def _parDerivWRT(self, uGrid: np.ndarray, stepSize: np.ndarray, pd: List[int]) -> np.ndarray:
        """
        Computes the partial derivative of `u` with respect to the given combination 
        of domain variables.

        Args:
            uGrid (np.ndarray): Grid representation of the function `u` over the 
                domain.
            pd (List[int]): Indices of domain variables specifying the partial
                derivative.

        Returns:
            np.ndarray: Flattened array of the computed partial derivative.
        """
        # Create a Diff object for each variable and apply it iteratively
        diffOp = Diff(pd[0], stepSize[pd[0]], acc=2)
        for var in pd[1:]:
            diffOp *= Diff(var, stepSize[var], acc=2)
        # Compute the partial derivative
        deriv = diffOp(uGrid)
        return deriv.flatten()

    def _generateJetFiberCoos(self, u: np.ndarray, stepSize: np.ndarray, p: Pool) -> np.ndarray:
        """
        Generates samples for the jet fiber coordinates (partial derivatives of `u`).

        Args:
            u (np.ndarray): Array of size (number of samples, 1) containing the 
                values of `u`.
            p (multiprocessing.Pool): Pool object for multiprocessing.

        Returns:
            np.ndarray: Array of size (number of samples, number of partial 
                derivatives) containing all partial derivatives of `u` up to the
                specified order.
        """
        # Prepare for computing partial derivatives
        uGrid       = u.reshape(self._numSmpl)
        derivatives = []
        # Determine index-intervals for the fibers emerging at every jet space order
        fiberInt = np.cumsum(self._jetSpace.numCoords) - self._jetSpace.numInd
        for order in range(1, self._jetSpace.order+1):
            print(f'\t-Order: {order}...', flush=True)
            # Coordinates to differentiate using counter representation
            parDerivs = self._jetSpace.prSpCntRep[
                fiberInt[order]:fiberInt[order+1]
            ]
            iterableInp = ((uGrid, stepSize, pd) for pd in parDerivs)
            # Compute partial derivatives in parallel
            pds = list(tqdm(
                p.istarmap(self._parDerivWRT, iterableInp), 
                total=len(parDerivs)
            ))
            derivatives.extend(pds)
        # Stack all derivatives in the specified order
        return np.stack(derivatives, axis=-1)

    def _generateNrmDataset(self, u: np.ndarray, S: int, Fi: int, p: Pool)-> np.ndarray:
        print(f'  +Computing normalized dataset...', flush=True)
        nrmJetSpaceFbrC = np.zeros((S, Fi), dtype=np.float64)
        # Compute dataset's first and second order statistics for 'u'
        meanU = u.mean(axis=0) # TODO: axis=0 will be useful when multi-dep-var support added
        stdU  = u.std(axis=0) # TODO: axis=0 will be useful when multi-dep-var support added
        (nrmStatsFile, ext) = self._file.split('.')
        nrmStatsFile = f"{nrmStatsFile}_{self._normalizedDSStatsSuffix}.{ext}"
        with open(nrmStatsFile, 'wb') as f:
            print(f"  +Saving u-stats into {nrmStatsFile}...", flush=True)
            stats = np.stack([meanU, stdU], axis=-1)
            np.save(f, stats)
        # Prepare normalized dataset
        nrmU                     = (u - meanU) / stdU
        nrmJetSpaceFbrC[..., 0]  = nrmU
        nrmStepSize              = self._stepSize / stdU
        nrmPDS                   = self._generateJetFiberCoos(nrmU, nrmStepSize, p)
        nrmJetSpaceFbrC[..., 1:] = nrmPDS
        return nrmJetSpaceFbrC

    def _generateSolutionGraphSamples(self, isSave=True):
        """
        Generates prolonged solution samples in the jet space.

        Args:
            isSave (bool, optional): Whether to save the generated samples. Defaults 
                to True.

        Returns:
            np.ndarray: Generated jet space samples and its normalized version.
        """
        nrmJetSpaceSmpl = None
        # Store the original values
        originalNumSmpl = self._numSmpl
        originalRspMesh = self._rspMesh
        # Extend each coordinate axis by 1 on both left and right ends
        self._numSmpl = originalNumSmpl+2*self._E
        self._rspMesh = du.extendMesh(originalRspMesh, self._stepSize, self._E)
        # 1-) Calculate jet fiber coordinates for extended domain
        numJetCoo    = self._jetSpace.D
        jetSpaceFbrC = np.zeros(
            (self._rspMesh.shape[0], numJetCoo-self._jetSpace.numInd), 
            dtype=np.float64
        )
        # Evaluate 'u' at x
        with Pool(self._numCores) as p:
            print(f'  +Computing u(x)...', flush=True)
            iterableInp = iter(self._rspMesh)
            u           = list(tqdm(
                p.istarmap(
                    self._generateU, 
                    iterableInp, 
                    chunksize=max(
                        1, 
                        self._rspMesh.shape[0] // (self._numCores * 4)
                    )
                ), 
                total=self._rspMesh.shape[0],
            ))
            u = np.asarray(u)
            jetSpaceFbrC[..., 0] = u
            # Calculate partial derivatives
            print(f'  +Computing partial derivatives of u(x)...', flush=True)
            pds = self._generateJetFiberCoos(u, self._stepSize, p)
            jetSpaceFbrC[..., 1:] = pds
            # Normalized dataset for training purposes
            if self._isNormalizedDSGen:
                nrmJetSpaceFbrC = self._generateNrmDataset(
                    u, 
                    self._rspMesh.shape[0], 
                    numJetCoo-self._jetSpace.numInd, 
                    p
                )
            # 2-) Restore the original mesh and remove the fiber values that are 
            # obtained by evaluating at the extension locations in the extendedDomain.
            # a-) Original dataset
            originalJetSpaceSmpl = np.zeros((originalRspMesh.shape[0], numJetCoo), dtype=np.float64)
            originalJetSpaceSmpl[..., 0:self._jetSpace.numInd] = originalRspMesh
            originalJetSpaceSmpl[..., self._jetSpace.numInd:]  = du.undoMeshExtension(
                jetSpaceFbrC, 
                self._numSmpl, 
                self._E
            )
            index = np.arange(originalRspMesh.shape[0]).astype(np.float64) # (D)
            index = np.expand_dims(index, axis=-1) # (S, 1)
            if self._isPerturbedSamples:
                print(f'  +Computing perturbed original dataset...', flush=True)
                pertJetSpaceSmpl     = self._generatePertDataset(originalJetSpaceSmpl, p) # (S, D)
                originalJetSpaceSmpl = np.concatenate(
                    [index, originalJetSpaceSmpl, pertJetSpaceSmpl], 
                    axis=-1
                ) # (S, 2*D+1)
            else:
                originalJetSpaceSmpl = np.concatenate([index, originalJetSpaceSmpl], axis=-1)
            # b-) Normalized dataset (if necessary)
            if self._isNormalizedDSGen:
                nrmJetSpaceSmpl = np.zeros((originalRspMesh.shape[0], numJetCoo), dtype=np.float64)
                nrmJetSpaceSmpl[..., 0:self._jetSpace.numInd] = originalRspMesh
                nrmJetSpaceSmpl[..., self._jetSpace.numInd:]  = du.undoMeshExtension(
                    nrmJetSpaceFbrC, 
                    self._numSmpl, 
                    self._E
                ) # (S, D)
                if self._isPerturbedSamples:
                    print(f'  +Computing perturbed normalized dataset...', flush=True)
                    pertNrmJetSpaceSmpl = self._generatePertDataset(nrmJetSpaceSmpl, p) # (S, D)
                    nrmJetSpaceSmpl     = np.concatenate(
                        [index, nrmJetSpaceSmpl, pertNrmJetSpaceSmpl], 
                        axis=-1
                    ) # (S, 2*D+1)
                else:
                    nrmJetSpaceSmpl = np.concatenate([index, nrmJetSpaceSmpl], axis=-1) # (S, D)
            # 3-) Restore the original mesh for domain variables
            self._rspMesh = originalRspMesh
            self._numSmpl = originalNumSmpl
        # 4-) Save generated samples
        if isSave:
            print(f'  +Saving prolonged space into {self._file}...', flush=True)
            with open(self._file, 'wb') as f:
                np.save(f, originalJetSpaceSmpl)
            if self._isNormalizedDSGen:
                (nrmFile, ext) = self._file.split('.')
                nrmFile        = f"{nrmFile}_{self._normalizedDSSuffix}.{ext}"
                print(f'  +Saving normalized prolonged space into {nrmFile}...', flush=True)
                with open(nrmFile, 'wb') as f:
                    np.save(f, nrmJetSpaceSmpl)
        return (originalJetSpaceSmpl, nrmJetSpaceSmpl)

    # ################################################################################################
    # ############################### Equation Shell Sample Generation ###############################
    # ################################################################################################

    def _projectShellChunk(self, chunk: np.ndarray) -> np.ndarray:
        """
        Project one numpy chunk onto the PDE shell.

        This function is intentionally CPU-local and process-safe.
        """
        # Avoid oversubscription when using multiprocessing + PyTorch CPU ops.
        torch.set_num_threads(1)

        z = torch.from_numpy(chunk).double()

        z = self._eqn.projectToShell(
            z,
            tol=self._shellProjectTol,
            maxIter=self._shellProjectMaxIter
        )

        return z.detach().cpu().numpy()

    def _projectShellDataset(self, jetSpaceSmpl: np.ndarray) -> np.ndarray:
        """
        Project a full random jet dataset onto Sigma^(s) in chunks.

        Uses multiprocessing only when requested and useful.
        """
        S = jetSpaceSmpl.shape[0]

        batchSize  = self._shellProjectBatchSize
        numWorkers = self._numCores

        chunks = [
            jetSpaceSmpl[i:min(i + batchSize, S)]
            for i in range(0, S, batchSize)
        ]

        print(
            f"  +Projecting PDE-shell dataset in {len(chunks)} chunks "
            f"with batchSize={batchSize}, numWorkers={numWorkers}...",
            flush=True
        )

        if numWorkers <= 1:
            projected = [
                self._projectShellChunk(chunk)
                for chunk in tqdm(chunks, total=len(chunks))
            ]
        else:
            with Pool(numWorkers) as p:
                projected = list(tqdm(
                    p.imap(self._projectShellChunk, chunks),
                    total=len(chunks)
                ))

        return np.concatenate(projected, axis=0)

    def _verifyShellResidual(self, core: np.ndarray) -> float:
        """
        Verify max ||Delta(z)|| over the generated PDE-shell dataset.
        """
        batchSize = self._shellProjectBatchSize
        S         = core.shape[0]

        oldRetr            = self._eqn.isRetrOn
        self._eqn.isRetrOn = False

        maxResid = 0.0
        try:
            for i in range(0, S, batchSize):
                chunk = core[i:min(i + batchSize, S)]
                z     = torch.from_numpy(chunk).double()

                (_, resid) = self._eqn(z)

                chunkMax = resid.norm(p=2, dim=-1).max().item()
                maxResid = max(maxResid, chunkMax)

        finally:
            self._eqn.isRetrOn = oldRetr

        return maxResid

    @staticmethod
    def _printEqnShellStats(dataset: np.ndarray, name: str):
        print(f"  +Stats for {name} dataset:")
        print(f"\t-mean -> "f"{dataset.mean(axis=0)}")
        print(f"\t-std  -> "f"{dataset.std(axis=0)}")
        print(f"\t-min  -> "f"{dataset.min(axis=0)}")
        print(f"\t-max  -> "f"{dataset.max(axis=0)}")

    def _generateEqnShellSamples(self, isSave=True):
        """
        Generate random samples on the PDE shell Delta(z)=0.

        This does not construct a solution graph. It samples independent coordinates
        from the existing response mesh and samples jet-fiber coordinates randomly,
        then projects the full jet samples onto Sigma^(s).
        """

        D = self._jetSpace.D
        S = self._rspMesh.shape[0]
        P = self._jetSpace.numInd
        F = D - P

        print("  +Computing PDE-shell dataset...", flush=True)
        # 1) Independent coordinates from the existing mesh
        jetSpaceSmpl        = np.zeros((S, D), dtype=np.float64)
        jetSpaceSmpl[:, :P] = self._rspMesh

        # 2) Fiber coordinates
        fiber               = self._sampleShellFiberCoords(S, F)
        jetSpaceSmpl[:, P:] = self._shellFiberScale * fiber

        # 3) Project to Delta(z)=0
        originalCore = self._projectShellDataset(jetSpaceSmpl)

        # 4) Verify residual, also in chunks
        maxResid = self._verifyShellResidual(originalCore)
        print(f"  +Max PDE-shell residual after projection: {maxResid:.4e}", flush=True)
        DataGenerator._printEqnShellStats(originalCore, "regular")

        # 5) Add sample index and optional perturbed off-shell samples
        index = np.arange(S).astype(np.float64).reshape(-1, 1)

        if self._isPerturbedSamples:
            print("  +Computing perturbed PDE-shell dataset...", flush=True)
            with Pool(self._numCores) as p:
                pertJetSpaceSmpl = self._generatePertDataset(originalCore, p)
                DataGenerator._printEqnShellStats(pertJetSpaceSmpl, "perturbed")
            originalJetSpaceSmpl = np.concatenate(
                [index, originalCore, pertJetSpaceSmpl],
                axis=-1
            )
        else:
            originalJetSpaceSmpl = np.concatenate([index, originalCore], axis=-1)

        # 6) Save
        if isSave:
            print(f"  +Saving PDE-shell samples into {self._file}...", flush=True)
            with open(self._file, "wb") as f:
                np.save(f, originalJetSpaceSmpl)

        return originalJetSpaceSmpl

    def generateSamples(self, isSave=True):
        if self._sampleMode == GEN_MODE_SOLUTION:
            return self._generateSolutionGraphSamples(isSave=isSave)

        if self._sampleMode == GEN_MODE_EQN_SHELL:
            return self._generateEqnShellSamples(isSave=isSave)

        raise ValueError(f"Unknown sampleMode={self._sampleMode}")

    @property
    def sampleMode(self):
        return self._sampleMode

    @property
    def eqn(self):
        return self._eqn

    @property
    def jetSpace(self):
        return self._jetSpace

    @property
    def rspMesh(self):
        return self._rspMesh

    @property
    def srcMesh(self):
        return getattr(self, "_srcMesh", None)

    @property
    def srcNumSmpl(self):
        return getattr(self, "_srcNumSmpl", None)

    @property
    def stepSize(self):
        return self._stepSize

from typing import Callable
import numpy as np

from disNonTriSym.config.data_gen_conf import DataGenConf
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.eqn.waveEqn2D import WaveEqn2D
from disNonTriSym.data.gen.data_generator import DataGenerator, GEN_MODE_SOLUTION
from disNonTriSym.data import data_utils as du


class WaveEqn2DWithNoExtFnU0(DataGenerator):
    """
    Generates dataset for wave equation in two spatial dimensions with no 
    external force and the initial condition u_0 = 0.

    Attributes:
        _c (float): Wave propagation speed.
        _halfSS (np.ndarray): Half of the spatial step size.
        _boundTol (float): Boundary of src locations are within this tolerance.
    """
    def __init__(
        self, 
        eqn: Equation, 
        domain: np.ndarray,
        numSmpl: np.ndarray,
        ut0: Callable, 
        E=1, 
        srcDomain=None,
        numCores=4, 
        file='./dataset.npy', 
        isNormalizedDSGen: bool=True, 
        normalizedDSSuffix='nrm', 
        normalizedDSStatsSuffix: str='nrmStats', 
        isPerturbedSamples: bool=False, 
        perturbedEps: float=1.0,
        perturbThreshold: float=DataGenConf.datagen_perturbThreshold,
        perturbMaxAttempts: int=DataGenConf.datagen_perturbMaxAttempts,
        perturbBatchSize: int=DataGenConf.datagen_perturbBatchSize
    ):
        """
        Initializes the super class and WaveEq2DWithNoExtFnU0.
        # TODO: Add argument descriptions!
        @param perturbThreshold Off-shell direction visibility threshold, independent of grid spacing.
        @param perturbMaxAttempts Random perturbation search/recovery attempt limit.
        @param perturbBatchSize Ordered unshuffled multiprocessing task batch size.
        Args:
            eqn (Equation): A representation of the DE system.
            domain (np.ndarray): Set of start and end value pairs for each 
                independent coordinate. It is of shape (indepCoords, 2).
            numSmpl (np.ndarray): Number of samples for each independent coordinate. 
                It is of shape (indepCoords,).
            ut0 (Callable): Initial condition for u_t.
            E (int): Extension of the boundary to rid of irregularities occured on 
                it when taking derivatives of 'u(x, t)'.
            srcDomain (np.ndarray, optional): Source domain for cases where the 
                source and response domains differ. It is of shape (indepCoords, 2).
            numCores (int, optional): Number of CPU cores to use. Defaults to 4.
            file (str, optional): Path to save the generated dataset. Defaults to
                './dataset.npy'.
        """
        assert numSmpl.shape[0] == 3 and domain.shape[0] == 3, \
        (
            f'numSmpl.shape[0] & domain.shape[0] should be equal to 3 for " '
            f'(x, y, t)"!'
        )
        assert srcDomain is None or srcDomain.shape[0] == 3, \
        (
            f'srcDomain.shape[0] should be equal to 3 for "(x, y, t)"!'
        )
        assert isinstance(eqn, WaveEqn2D), \
        (
            f'eqn object is not an instance of "WaveEqn2D", but of "{eqn.__class__.__name__}"!'
        )
        super().__init__(
            eqn, 
            domain, 
            numSmpl, 
            sampleMode=GEN_MODE_SOLUTION, 
            icFuncs=[du.ZeroFunc(), ut0], 
            E=E,
            srcDomain=domain.copy() if srcDomain is None else srcDomain, 
            numCores=numCores, 
            file=file, 
            isNormalizedDSGen=isNormalizedDSGen, 
            normalizedDSSuffix=normalizedDSSuffix, 
            normalizedDSStatsSuffix=normalizedDSStatsSuffix, 
            isPerturbedSamples=isPerturbedSamples, 
            perturbedEps=perturbedEps,
            perturbThreshold=perturbThreshold,
            perturbMaxAttempts=perturbMaxAttempts,
            perturbBatchSize=perturbBatchSize
        )
        # We do not require the time axis of the srcDomain in this particular implementation
        self._srcMesh  = self._srcMesh.reshape(list(self.srcNumSmpl)+[3])
        self._srcMesh  = self._srcMesh[..., 0, 0:2] # Zeroth time-index
        self._srcMesh  = self._srcMesh.reshape(-1, 2)
        self._c        = eqn.c
        spatSS         = self.stepSize[0:2]
        self._halfSS   = spatSS/2.0
        self._boundTol = np.linalg.norm(spatSS)
        self._rspLoc = np.zeros(2, dtype=np.double)
        self._rspT   = 0.0

    def _sampleShellFiberCoords(self, S: int, F: int) -> np.ndarray:
        pass

    # #####################################################
    # ###########Calculating u(.) by summing up############
    # #########Green's responses at src rectangles#########
    # #####################################################
    def _U(self, commCoeff, valX, valY):
        AX          = np.sqrt((self._c*self._rspT)**2-valX**2)
        AY          = np.sqrt((self._c*self._rspT)**2-valY**2)
        greensDenom = np.sqrt((self._c*self._rspT)**2-valX**2-valY**2)
        atanArg     = (valX*valY)/(self._c*self._rspT*greensDenom)
        return (
            commCoeff*(
                valY*np.arcsin(valX/AY)+
                valX*np.arcsin(valY/AX)-
                (self._c*self._rspT)*np.arctan(atanArg)
            )
        )

    def _evalInteg(self, srcInBnd, limLo, limHi):
        ut0       = self._icFuncs[1]
        commCoeff = ut0(srcInBnd)/(2*np.pi*self._c)
        HiHi = self._U(commCoeff, limHi[..., 0], limHi[..., 1])
        HiLo = self._U(commCoeff, limHi[..., 0], limLo[..., 1])
        LoHi = self._U(commCoeff, limLo[..., 0], limHi[..., 1])
        LoLo = self._U(commCoeff, limLo[..., 0], limLo[..., 1])
        return np.sum((HiHi-HiLo)-(LoHi-LoLo))

    def _generateU(self, x, y, t):
        u               = 0.0
        self._rspLoc[:] = [x, y]
        self._rspT      = -1*t # (t1-t), where t1=srcT=0 and t=rspT
        # Find all locations violating c*(rspT-srcT) > rho
        distVec = self.srcMesh-self._rspLoc
        rho     = np.linalg.norm(distVec, axis=-1)
        regIdx  = rho < max(self._boundTol, self._c*t-self._boundTol)
        if np.any(regIdx):
            srcInBnd = self.srcMesh[regIdx, ...]
            limLo    = distVec[regIdx, ...]-self._halfSS
            limHi    = distVec[regIdx, ...]+self._halfSS
            u        = self._evalInteg(srcInBnd, limLo, limHi)
        return u

    @property
    def boundTol(self):
        return self._boundTol

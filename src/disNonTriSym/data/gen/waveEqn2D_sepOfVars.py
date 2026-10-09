from typing import Callable
import numpy as np

from disNonTriSym.config.data_gen_conf import DataGenConf
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.eqn.waveEqn2D import WaveEqn2D
from disNonTriSym.data.gen.data_generator import DataGenerator, GEN_MODE_SOLUTION
from disNonTriSym.data import data_utils as du


class WaveEqn2DSepOfVars(DataGenerator):
    """
    Generates dataset for wave equation in two spatial dimensions for the solution 
    u=f(x, y, t)=cos(k * x) * cos(l * y) * cos(omega * t), which is obtained by the 
    'separation of variables' method, where k**2+l**2=omega**2. c=1.0 is assumed.

    Attributes:
        -_k (float): k paramater of the solution (default: 1.0).
        -_l (float): l parameter of the solution (defalut: 1.0).
        _omega (float): Equals to (_k**2 + _l**2).
    """
    def __init__(
        self, 
        eqn: Equation, 
        domain: np.ndarray,
        numSmpl: np.ndarray,
        E=1, 
        numCores=4, 
        file='./dataset.npy', 
        isNormalizedDSGen: bool=True, 
        normalizedDSSuffix='nrm', 
        normalizedDSStatsSuffix: str='nrmStats', 
        isPerturbedSamples: bool=False, 
        perturbedEps: float=1.0, 
        k: float=1.0, 
        l: float=1.0,
        perturbThreshold: float=DataGenConf.datagen_perturbThreshold,
        perturbMaxAttempts: int=DataGenConf.datagen_perturbMaxAttempts,
        perturbBatchSize: int=DataGenConf.datagen_perturbBatchSize
    ):
        """
        Initializes the super class and WaveEqn2DSepOfVars.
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
            E (int): Extension of the boundary to rid of irregularities occured on 
                it when taking derivatives of 'u(x, t)'.
            numCores (int, optional): Number of CPU cores to use. Defaults to 4.
            file (str, optional): Path to save the generated dataset. Defaults to
                './dataset.npy'.
            k (float): k paramater (default: 1.0).
            l (float): l parameter (defalut: 1.0).
        """
        assert numSmpl.shape[0] == 3 and domain.shape[0] == 3, \
        (
            f'numSmpl.shape[0] & domain.shape[0] should be equal to 3 for " '
            f'(x, y, t)"!'
        )
        assert isinstance(eqn, WaveEqn2D), \
        (
            f'eqn object is not an instance of "WaveEqn2D", but of "{eqn.__class__.__name__}"!'
        )
        self._k     = k
        self._l     = l
        self._omega = eqn.c * np.sqrt(k**2 + l**2)
        super().__init__(
            eqn, 
            domain, 
            numSmpl, 
            sampleMode=GEN_MODE_SOLUTION, 
            E=E,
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

    def _sampleShellFiberCoords(self, S: int, F: int) -> np.ndarray:
        pass

    def _generateU(self, x, y, t):
        return (
            np.cos(self._k * x) * 
            np.cos(self._l * y) * 
            np.cos(self._omega * t)
        )

    @property
    def k(self):
        return self._k

    @property
    def l(self):
        return self._l

    @property
    def omega(self):
        return self._omega


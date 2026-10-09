import numpy as np

from disNonTriSym.config.data_gen_conf import DataGenConf
from disNonTriSym.eqn.equation import Equation
from disNonTriSym.data.gen.data_generator import DataGenerator, GEN_MODE_EQN_SHELL
from disNonTriSym.data import data_utils as du

class RandomEqnShellGenerator(DataGenerator):
    """
    Generates equation shell sample dataset with randomly-sampled fiber coordinates.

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
        numCores=4, 
        file='./dataset.npy', 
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
        @brief Construct shell sampling with the existing perturbation policy.
        @param perturbThreshold Off-shell direction visibility threshold.
        @param perturbMaxAttempts Perturbation search/recovery attempt limit.
        @param perturbBatchSize Ordered unshuffled perturbation task batch size.
        @note Sampling and RNG operations retain their existing generation path.
        """
        super().__init__(
            eqn, 
            domain, 
            numSmpl, 
            sampleMode=GEN_MODE_EQN_SHELL, 
            numCores=numCores, 
            file=file, 
            isNormalizedDSGen=False, 
            isPerturbedSamples=isPerturbedSamples, 
            perturbedEps=perturbedEps, 
            shellProjectTol=shellProjectTol,
            shellProjectMaxIter=shellProjectMaxIter, 
            shellProjectBatchSize=shellProjectBatchSize, 
            shellFiberScale=shellFiberScale,
            perturbThreshold=perturbThreshold,
            perturbMaxAttempts=perturbMaxAttempts,
            perturbBatchSize=perturbBatchSize
        )

    def _generateU(self, *smpl) -> float:
        pass

    def _sampleShellFiberCoords(self, S: int, F: int) -> np.ndarray:
        return np.random.randn(S, F).astype(np.float64)

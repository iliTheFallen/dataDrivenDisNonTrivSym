import torch
from typing import Callable

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn.equation import Equation


class WaveEqn2D(Equation):
    """
    Differential equation system for the wave equation in two spatial dimensions.
    """
    def __init__(
        self, 
        isRetrOn: bool = True, 
        retractionTol: float = 1e-5, 
        initT: float = 5.0, 
        c: float = 1.0
    ):
        super().__init__(
            "Wave equation in two spatial dimensions", 
            JetSpace(['x', 'y', 't'], 2), 
            1, # numEqns
            isRetrOn=isRetrOn, 
            retractionTol=retractionTol, 
            isLinear=True, 
            initT=initT
        )
        self._c = c
        (
            self._pUxx, 
            self._pUyy, 
            self._pUtt
        ) = self.jetSpace.findIdx(['pUxx', 'pUyy', 'pUtt'])
        # Jacobian matrix

        # Required for the coefficients of linearized operator
        self._K       = len(self.jetSpace.depJetIdx)
        depNames      = self.jetSpace.depJetNames
        self._depCIdx = {name: i for i, name in enumerate(depNames)}

    def projectToShell(self, points: torch.Tensor, **kwargs):
        z = points.clone()
        z[:, self._pUtt] = z[:, self._pUxx] + z[:, self._pUyy]
        return z

    def jacobian(self, points: torch.Tensor, createGraph=False):
        jacobian = torch.zeros(
            (points.shape[0], 1, self.jetSpace.D), 
            device=points.device, 
            dtype=points.dtype
        )
        # TODO: What if the DE system is prolonged?
        jacobian[..., self._pUxx] = -1.0
        jacobian[..., self._pUyy] = -1.0
        jacobian[..., self._pUtt] = 1.0
        return jacobian

    def additiveLinCoeffs(self, points: torch.Tensor) -> torch.Tensor:
        B      = points.size(0)
        coeffs = torch.zeros((B, 1, self._K), device=points.device, dtype=points.dtype)

        coeffs[:, 0, self._depCIdx['pUxx']] = -self._c**2
        coeffs[:, 0, self._depCIdx['pUyy']] = -self._c**2
        coeffs[:, 0, self._depCIdx['pUtt']] =  1.0
        return coeffs

    def applyAdditiveLinAdjoint(
        self,
        points: torch.Tensor,
        psiJet: torch.Tensor
    ) -> torch.Tensor:
        return self.applyAdditiveLin(points, psiJet)

    def _evalWaveEqn2D(self, points: torch.Tensor) -> torch.Tensor:
        pUxx = points[:, self._pUxx]
        pUyy = points[:, self._pUyy]
        pUtt = points[:, self._pUtt]
        waveEqn2D = pUtt - self._c**2 * (pUxx + pUyy) # (B)
        return waveEqn2D.unsqueeze(-1) # (B, E) ==> (B, 1)

    def _createEqn(self) -> Callable:
        return self._evalWaveEqn2D

    @property
    def c(self):
        return self._c

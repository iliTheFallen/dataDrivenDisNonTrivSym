import enum
import torch

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.vector_field import VectorField

class NonTrivSymGens(enum.Enum):
    """
    See (2.55) in Olver_Applications
    """
    V_3 = 'v3'
    V_4 = 'v4'
    V_5 = 'v5'
    V_6 = 'v6'


class HeatEqn1DNonTrivVecFi(VectorField):
    """
    All canonical non-trivial symmetry generators of the wave equation in two 
    spatial dimensions.
    TODO: Add all other solution-independent vector fields
    """
    def __init__(self, symType: NonTrivSymGens = NonTrivSymGens.V_3, order=2):
        self._symType = symType
        super().__init__(f"heatEqn1D_{symType.value}", JetSpace(['x', 't'], order))

    def _v3(self, points: torch.Tensor):
        x, t, u = (points[:, 0], points[:, 1], points[:, 2])
        dx = torch.zeros(points.size()[0]) # (B)
        dt = torch.zeros(points.size()[0]) # (B)
        du = u
        return torch.stack([dx, dt, du], axis=-1) # (B, D)

    def _v4(self, points: torch.Tensor):
        x, t, u = (points[:, 0], points[:, 1], points[:, 2])
        dx = x
        dt = 2 * t
        du = torch.zeros(points.size()[0]) # (B)
        return torch.stack([dx, dt, du], axis=-1) # (B, D)

    def _v5(self, points: torch.Tensor):
        x, t, u = (points[:, 0], points[:, 1], points[:, 2])
        dx = 2 * t
        dt = torch.zeros(points.size()[0]) # (B)
        du = -x * u
        return torch.stack([dx, dt, du], axis=-1) # (B, D)

    def _v6(self, points: torch.Tensor):
        x, t, u = (points[:, 0], points[:, 1], points[:, 2])
        dx = 4 * t * x
        dt = 4 * t**2
        du = -(x**2 + 2 * t) * u
        return torch.stack([dx, dt, du], axis=-1) # (B, D)

    def _createComponentFunctions(self):
        """
        Creates the callable component functions of the vector field.
        Returns:
            Callable: A function that computes the vector field at given points.
        """
        if self._symType == NonTrivSymGens.V_3:
            return self._v3
        elif self._symType == NonTrivSymGens.V_4:
            return self._v4
        elif self._symType == NonTrivSymGens.V_5:
            return self._v5
        else:
            return self._v6

    @property
    def symType(self):
        return self._symType


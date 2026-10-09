import enum
import torch

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.model.vector_field import VectorField

class NonTrivSymGens(enum.Enum):
    TRANS_X = 'trans_X'
    TRANS_Y = 'trans_Y'
    TRANS_T = 'trans_T'
    ROTATION_XY = 'rotation_XY'
    BOOST_X = 'boost_X'
    BOOST_Y = 'boost_Y'
    SCALE_XYT = 'scale_XYT'
    INVERSION_X = 'inversion_X'
    INVERSION_Y = 'inversion_Y'
    INVERSION_T = 'inversion_T'
    SCALE_U = 'scale_U'

class WaveEqn2DNonTrivVecFi(VectorField):
    """
    All canonical non-trivial symmetry generators of the wave equation in two 
    spatial dimensions. 

    @note c=1.0 for these non-trivial symmetries
    """
    def __init__(self, symType: NonTrivSymGens = NonTrivSymGens.INVERSION_X, order=2):
        self._symType = symType
        super().__init__(
            f"waveEqn2D_{symType.value}", 
            JetSpace(['x', 'y', 't'], order)
        )

    def _transX(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = torch.ones(points.size()[0]).to(points.device) # (B)
        dy = torch.zeros(points.size()[0]).to(points.device) # (B)
        dt = torch.zeros(points.size()[0]).to(points.device) # (B)
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _transY(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = torch.zeros(points.size()[0]).to(points.device) # (B)
        dy = torch.ones(points.size()[0]).to(points.device) # (B)
        dt = torch.zeros(points.size()[0]).to(points.device) # (B)
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _transT(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = torch.zeros(points.size()[0]).to(points.device) # (B)
        dy = torch.zeros(points.size()[0]).to(points.device) # (B)
        dt = torch.ones(points.size()[0]).to(points.device) # (B)
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)


    def _rotationXY(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = -y
        dy = x
        dt = torch.zeros(points.size()[0]).to(points.device) # (B)
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _boostX(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = t
        dy = torch.zeros(points.size()[0]).to(points.device) # (B)
        dt = x
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _boostY(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = torch.zeros(points.size()[0]).to(points.device) # (B)
        dy = t
        dt = y
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _scaleXYT(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = x
        dy = y
        dt = t
        du = torch.zeros(points.size()[0]).to(points.device) # (B)
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _inversionX(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = x**2 - y**2 + t**2
        dy = 2 * x * y
        dt = 2 * x * t
        du = -x * u
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _inversionY(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = 2 * x * y
        dy = y**2 - x**2 + t**2
        dt = 2 * y * t
        du = -y * u
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _inversionT(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = 2 * x * t
        dy = 2 * y * t
        dt = x**2 + y**2 + t**2
        du = -t * u
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _scaleU(self, points: torch.Tensor):
        x, y, t, u = (points[:, 0], points[:, 1], points[:, 2], points[:, 3])
        dx = torch.zeros(points.size()[0]).to(points.device) # (B)
        dy = torch.zeros(points.size()[0]).to(points.device) # (B)
        dt = torch.zeros(points.size()[0]).to(points.device) # (B)
        du = u
        return torch.stack([dx, dy, dt, du], axis=-1) # (B, D)

    def _createComponentFunctions(self):
        """
        Creates the callable component functions of the vector field.
        Returns:
            Callable: A function that computes the vector field at given points.
        """
        if self._symType == NonTrivSymGens.TRANS_X:
            return self._transX
        elif self._symType == NonTrivSymGens.TRANS_Y:
            return self._transY
        elif self._symType == NonTrivSymGens.TRANS_T:
            return self._transT
        elif self._symType == NonTrivSymGens.ROTATION_XY:
            return self._rotationXY
        elif self._symType == NonTrivSymGens.BOOST_X:
            return self._boostX
        elif self._symType == NonTrivSymGens.BOOST_Y:
            return self._boostY
        elif self._symType == NonTrivSymGens.SCALE_XYT:
            return self._scaleXYT
        elif self._symType == NonTrivSymGens.INVERSION_X:
            return self._inversionX
        elif self._symType == NonTrivSymGens.INVERSION_Y:
            return self._inversionY
        elif self._symType == NonTrivSymGens.INVERSION_T:
            return self._inversionT
        else:
            return self._scaleU

    @property
    def symType(self):
        return self._symType


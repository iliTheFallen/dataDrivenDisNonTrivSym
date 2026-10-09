from abc import ABC, abstractclassmethod
from typing import Callable
import copy
import torch

from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn import eqn_utils as eu


class Equation(ABC):
    """
    Abstract base class for any type of equation system. Subclasses must implement '_createEqn'.

    Attributes:
        -_jetSpace (disNonTriSym.data.jet_space.JetSpace): A representation of the underlying jet space.
        -_E (int): The number of equations the system has.
        -_isRetrOn (bool): Flag that indicates whether the retraction is turned on (default: True).
        -_retractionTol (float): When this threshold is crossed, the retraction map is activated 
            (default: 1e-7).
        -_isLinear (bool): Flag that indicates whether the underlying system is linear (default: True).
        -_initT (float): Initial value of the scaling parameter 't' as mentioned in 'Log Barrier Constrained CNNs' article 
                (default: 5.0).
    """
    def __init__(
        self, 
        name: str, 
        jetSpace: JetSpace, 
        numEqns: int, 
        isRetrOn: bool = True, 
        retractionTol: float = 1e-7, 
        isLinear: bool = True, 
        initT: float = 5.0
    ):
        self._name          = name
        self._jetSpace      = jetSpace
        self._originalJS    = copy.deepcopy(jetSpace)
        self._E             = numEqns
        self._isRetrOn      = isRetrOn
        self._retractionTol = retractionTol
        self._isLinear      = isLinear
        self._initT         = initT
        self._eqn           = self._createEqn()

    @abstractclassmethod
    def _createEqn(self) -> Callable:
        """
        Creates a callable that receives a 'torch.Tensor' of shape (B, D) and returns a 
        the result of evaluating equations at this input tensor, which is of shape (B, E).
        """
        raise NotImplementedError("'_createEqn' should be implemented by subclasses!")

    def _linearRetraction(self, points: torch.Tensor):
        """
        Retraction map for linear systems of equations using direct substitution.

        Args:
            points (torch.Tensor): Points violating the threshold, of shape (V, D).

        Returns:
            torch.Tensor: Points retracted back to the solution space of the linear system.
        """
        # Compute the Jacobian (A matrix)
        jacobian = self.jacobian(points) # (V, E, D)
        # Compute residuals (A @ z - b)
        residuals = self._eqn(points)  # Shape: (V, E)
        # Compute pseudoinverse of A: (A^T A)^(-1) A^T
        jacobianT     = jacobian.transpose(-2, -1)  # Shape: (V, D, E)
        pseudoInverse = torch.linalg.pinv(jacobianT @ jacobian) @ jacobianT  # Shape: (V, D, E)
        # Compute retracted points
        corrections = torch.matmul(pseudoInverse, residuals.unsqueeze(-1))  # Shape: (V, D, 1)
        retracted   = points - corrections.squeeze(-1)  # Shape: (V, D)
        return retracted

    def _retraction(self, points: torch.Tensor):
        """
        Retraction map for nonlinear systems of equations using an extended log-barrier.

        Args:
            points (torch.Tensor): Points violating the threshold, of shape (V, D).

        Returns:
            torch.Tensor: Points retracted back to the feasible region.
        """
        # Evaluate the equation system at the points.
        constr = self._eqn(points)  # (V, E)
        # Initialize log-barrier scaling parameter.
        t = torch.tensor(self._initT, device=points.device)

        # Compute the extended log-barrier cost for each point.
        cost       = eu.extendedLogBarrier(constr, t)  # (V)
        gradPoints = torch.autograd.grad(
            cost.sum(), 
            points, 
            retain_graph=True, 
            create_graph=False
        )[0]  # Gradient w.r.t. points.
        # Perform a simple gradient descent step to retract points.
        retracted = points-gradPoints
        return retracted

    def rank(self, points: torch.Tensor):
        """
        Calculate the rank of the system using its Jacobian matrix at a given point.

        Parameters:
            points: torch.Tensor
                A tensor of shape (B, D) representing the points at which to evaluate the Jacobian.

        Returns:
            torch.Tensor: A tensor of shape (B,) representing the rank of the Jacobian for each point in the batch.
        """
        gradStat = points.requires_grad
        points.requires_grad_(True)  # Enable gradient computation
        eqnVal = self._eqn(points) # Evaluate the system of equations at the points (B, E)
        B, E   = eqnVal.shape
        _, D   = points.shape

        # Initialize Jacobian matrix
        jacobian = torch.zeros(B, E, D, device=points.device)

        # Compute the Jacobian row by row
        for i in range(E):
            gradOut       = torch.zeros_like(eqnVal)
            gradOut[:, i] = 1.0  # Set one equation's gradient to 1
            grads         = torch.autograd.grad(
                outputs=eqnVal,
                inputs=points,
                grad_outputs=gradOut,
                retain_graph=True,
                create_graph=True
            )[0]
            jacobian[:, i, :] = grads

        # Compute the rank of each Jacobian matrix in the batch
        rank = torch.linalg.matrix_rank(jacobian)  # (B)
        points.requires_grad_(gradStat)
        isRegular = torch.all(rank == rank[0])
        isMaximal = torch.all(rank == E)
        return (isRegular.item(), isMaximal.item(), rank)

    def jacobian(self, points: torch.Tensor, createGraph=False):
        """
        Calculates the Jacobian matrix of the DE system at 'points'.
        """
        jacobian = torch.autograd.functional.jacobian(
            self._eqn, 
            points, 
            create_graph=createGraph, 
            vectorize=True if points.shape[0]*self._E > 1 else False
        )  # Shape: (B, E, B, D)
        jacobian = jacobian.diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous() # (B, E, D)
        return jacobian

    def projectOntoEqn(self, points: torch.Tensor, vecs: torch.Tensor):
        """
        Projects vectors onto the tangent space of the solution manifold.

        Args:
            points (torch.Tensor): (B, D) tensor of sample points to calculate projection.
            vecs: (B, G, D) tensor of G generators evaluated at "points".

        Returns:
            (B, G, D) tensor of projected generators (now in TΣ^(s)).
        """
        normalVec = self.jacobian(points) # Normal of \\Delta^{(s)} = 0 / (B, E, D)
        # Compute QR decomposition of the PDE gradients (transposed for column vectors)
        Q, _ = torch.linalg.qr(normalVec.transpose(1, 2))  # Q: (B, D, E), orthonormal basis for normals
        # Project vecs: subtract components in the normal space
        projCoeff = torch.einsum('bgd,bde->bge', vecs, Q) # (B, G, E)
        proj      = torch.einsum('bge,bde->bgd', projCoeff, Q) # (B, G, D)
        vecsTang  = vecs - proj # (B, G, D)
        return vecsTang

    def projectToShell(
        self,
        points: torch.Tensor,
        correctIdx=None,
        tol: float=1e-10,
        maxIter: int=5,
        damping: float=1.0,
    ):
        """
        Project random jet samples onto Delta(z)=0 using Newton/pseudoinverse correction.

        Args:
            points: (B, D)
            correctIdx: Coordinates allowed to change. If None, only dependent jet coordinates
                are corrected, i.e. indices numInd:D.
            tol: Residual tolerance.

            maxIter: Number of Newton/pseudoinverse correction steps.
            damping: Step damping.
        Returns:
            z: (B, D), approximately satisfying self._eqn(z)=0.
        """
        z = points.detach().clone()

        if correctIdx is None:
            correctIdx = torch.arange(self._jetSpace.numInd, z.shape[1], device=z.device)
        else:
            correctIdx = torch.as_tensor(correctIdx, device=z.device)

        oldRetr        = self._isRetrOn
        self._isRetrOn = False
        try:
            for _ in range(maxIter):
                r = self._eqn(z)  # (B, E)

                if torch.norm(r, dim=-1).max() < tol:
                    break

                J  = self.jacobian(z)         # (B, E, D)
                Jc = J[:, :, correctIdx]      # (B, E, |correctIdx|)

                # Solve Jc * delta = r in the least-squares/minimum-norm sense.
                delta            = torch.bmm(torch.linalg.pinv(Jc), r.unsqueeze(-1)).squeeze(-1)
                z[:, correctIdx] = z[:, correctIdx] - damping * delta
        finally:
            self._isRetrOn = oldRetr

        return z

    def additiveLinCoeffs(self, points: torch.Tensor) -> torch.Tensor:
        """
        Coefficients of the additive-branch linearized operator ell_z.

        Args:
            points: (B, D)

        Returns:
            coeffs: (B, E, K), where K is the number of dependent-jet coords.
                    coeffs[..., k] = dDelta / d(u_Jk)
        """
        jac = self.jacobian(points)  # (B, E, D)
        return jac[..., self._jetSpace.numInd:]

    def applyAdditiveLin(
        self,
        points: torch.Tensor,
        hJet: torch.Tensor
    ) -> torch.Tensor:
        """
        Applies ell_z[h] given the jet of an additive field h.

        Args:
            points: (B, D)
            hJet:   (B, K), ordered like jetSpace.depJetIdx / depJetNames

        Returns:
            (B, E)
        """
        coeffs = self.additiveLinCoeffs(points)   # (B, E, K)
        return torch.einsum('bek,bk->be', coeffs, hJet)

    @abstractclassmethod
    def applyAdditiveLinAdjoint(
        self,
        points: torch.Tensor,
        psiJet: torch.Tensor
    ) -> torch.Tensor:
        """
        Applies ell_z^*[psi].

        For the base class, leave unimplemented.
        Subclasses may override analytically, or a discrete helper may be used.
        """
        raise NotImplementedError

    def applyAdditiveLinDiscreteAdjoint(
        self,
        linMap: Callable[[torch.Tensor], torch.Tensor],
        h: torch.Tensor,
        psi: torch.Tensor
    ) -> torch.Tensor:
        """
        Given a differentiable discrete map linMap(h), returns J_lin(h)^T psi.
        """
        hReq = h.detach().requires_grad_(True)
        out  = linMap(hReq)
        adj, = torch.autograd.grad(
            outputs=out,
            inputs=hReq,
            grad_outputs=psi,
            retain_graph=True,
            create_graph=True
        )
        return adj

    def __call__(self, points: torch.Tensor):
        """
        Evaluates the equation system at 'points' and apply the retraction map if it is 
        turned on and any batch of items in 'points' crosses the threshold 'retractionTol'.

        Args:
            -points (torch.Tensor): Batch of points of shape (B, D) to be evaluated at the 
                equation system.

        Returns:
            (bool, torch.Tensor): (
                Flag indicating whether retraction map is activated to update 'points', 
                Result of evaluating the equation system at 'points', which is shape of (B, E)
            )
        """
        if self._isRetrOn:
            # Find points to retract
            result = self._eqn(points).detach()  # (B, E)
            # Measure the distance using \\ell_2 norm, b/c we land on \\mathbb{R}^{E}:
            dist = torch.norm(result, dim=-1, p=2)
            gtt = dist > self._retractionTol  # (B)
            isRetAct = False
            if torch.any(gtt):
                isRetAct = True
                violated = points[gtt, ...]  # (V, D)
                if self._isLinear:
                    retracted = self._linearRetraction(violated)
                else:
                    retracted = self._retraction(violated)
                # If 'points' is a leaf variable, avoid updating it in-place
                points           = points+0.
                points[gtt, ...] = retracted  # Now, do the in-place update
            return (isRetAct, self._eqn(points))
        else:
            return (False, self._eqn(points))

    @property
    def name(self):
        return self._name

    @property
    def jetSpace(self):
        return self._jetSpace

    @property
    def originalJS(self):
        return self._originalJS

    @property
    def E(self):
        return self._E

    @property
    def isRetrOn(self):
        return self._isRetrOn

    @isRetrOn.setter
    def isRetrOn(self, isRetrOn):
        self._isRetrOn = isRetrOn

    @property
    def retractionTol(self):
        return self._retractionTol

    @property
    def isLinear(self):
        return self._isLinear

    @property
    def initT(self):
        return self._initT

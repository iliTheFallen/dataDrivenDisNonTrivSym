from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as torch_F

def softConstraint(constr, margin=0.0, sharpness=1.0):
    # margin < 0 encourages constraint satisfaction
    violation = torch_F.softplus(sharpness * (constr - margin)) / sharpness
    return violation

def softHingeSq(x: torch.Tensor, margin: float=0.0, sharpness: float = 50.0):
    # smooth approx of max(0,x)^2
    h = softConstraint(x, margin=margin, sharpness=sharpness)
    return h * h

def quadExtPenalty(
    constr: torch.Tensor,        # tensor of shape (..., N)
    t: Union[torch.Tensor, float], 
    reduce: str="mean"  # "mean" or "sum"
):
    """
    Regular quadratic exterior penalty function

    constr: constraint values f_i(theta) <= 0
    t: sharpness parameter
    """

    # Step 1: Quadratic exterior penalty
    penalty = t * 0.5 * torch.relu(constr).pow(2.0)

    # Step 2: Reduction
    if reduce == "mean":
        return penalty.mean()
    elif reduce == "sum":
        return penalty.sum()
    else:
        return penalty

def updateQuadExtPenaltyT(
    epoch: torch.Tensor, 
    initT: Union[torch.Tensor, float]=2.0, 
    maxT: Union[torch.Tensor, float]=20.0, 
    tau: Union[torch.Tensor, float]=200.0
):
    return initT + (maxT - initT) * (1.0 - torch.exp(-epoch / tau))


def extendedLogBarrier(constr, t, eps=1e-9):
    """
    Converts a constraint into a log-barrier regularized cost function.
    Ensures that the penalty is zero for satisfied constraints.

    Args:
        constr (torch.Tensor): Tensor output by a constraint, of shape (B) or a scalar tensor.
        t (torch.Tensor): Scalar tensor for the scaling parameter 't', as mentioned in 
            'Log Barrier Constrained CNNs' article (default: 5.0).

    Returns:
        torch.Tensor: A scalar tensor representing the constraint converted to a 
                      regular cost function.
    """
    # Original Log-barrier extension:
    idx = constr <= -1 / (t**2)
    psi = torch.where(
        idx,
        -torch.log(-constr) / t,
        t * constr - torch.log(1 / (t**2)) / t + 1 / t
    )
    # Apply "mean" instead of "sum" for numerical stability
    return torch.mean(psi)

def updateExtendedLogBarrierT(
    epoch: int, 
    mu: torch.Tensor, 
    updateTPeriod: torch.Tensor, 
    initT: torch.Tensor, 
    maxT: torch.Tensor=None
):
    """
    Updates the scalar 't' in 'Log Barrier Constrained CNNs' article for the given epoch.

    Args:
        epoch (int): Current epoch (starting from 0).
        mu (torch.Tensor): Scalar tensor used to update 't' parameter every 'updateTPeriod' number of epochs.
        updateTPeriod (torch.Tensor): Number of epochs to update the scaling parameter 't'.
        initT (torch.Tensor): Scalar tensor for the initial value of the scaling parameter 't'.
        maxT (float): A threshold to stop 't' at from growing exponentially.
    Returns:
        torch.Tensor: Updated scaling parameter 't'.
    """
    fac = mu ** ((epoch + 1) / updateTPeriod)
    return initT * fac if maxT is None else min(initT * fac, maxT)

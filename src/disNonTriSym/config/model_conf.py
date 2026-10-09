"""
@file model_conf.py
@brief Config options that belong to the model management package

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@section dependencies Dependencies
- Python 3.12+
- enum
- dataclasses
- typing
- torch
"""
import enum
from dataclasses import dataclass, field
from typing import List
import torch
import torch.nn as nn


class CenteredSigmoid(nn.Module):
    def __init__(self):
        super(CenteredSigmoid, self).__init__()

    def forward(self, x):
        return torch.sigmoid(x)-0.5

class ScaledShiftedSigmoid(nn.Module):
    def __init__(self, beta=1.5):
        """
        Implements f(x) = 2 * sigmoid(beta * x) - 1, 
        smoothly transitioning between sigmoid and tanh.

        Args:
            beta (float): Controls the transition from sigmoid to tanh.
                          Higher beta makes it more tanh-like.
                          Default value 1.5 keeps it between sigmoid and tanh.
        """
        super().__init__()
        self.beta = beta

    def forward(self, x):
        return 2 * torch.sigmoid(self.beta * x) - 1

class SmoothContractive(nn.Module):
    def __init__(self, alpha=1.2):
        """
        Implements f(x) = x / (1 + alpha * |x|),
        a smooth contractive function between sigmoid and tanh.

        Args:
            alpha (float): Controls how close the function is to tanh.
                           Default value 1.2 keeps it between sigmoid and tanh.
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return x / (1 + self.alpha * torch.abs(x))

class ContractiveSELU(nn.Module):
    def __init__(self, scale=0.5687):  # Ensure L ≤ 1
        super().__init__()
        self._scale  = scale
        self._lambda = 1.0507
        self._alpha  = 1.6733

    def forward(self, x):
        return self._scale * self._lambda * torch.where(
            x >= 0, x, self._alpha * (torch.exp(x) - 1)
        )

# Note that: Linearities you specify should be smooth 
# functions due to our assumption that 
# vector fields are smooth.
smoothNonLinearities = {
    "elu"                  : nn.ELU, # Non-contractive
    "gelu"                 : nn.GELU, 
    "selu"                 : nn.SELU, 
    "relu"                 : nn.ReLU, # Non-contractive
    "leaky_relu"           : nn.LeakyReLU, # Non-contractive
    "swish"                : nn.SiLU, # Non-contractive
    "tanh"                 : nn.Tanh, # Contractive
    "sigmoid"              : nn.Sigmoid, # Contractive
    "centeredSigmoid"      : CenteredSigmoid, # Contractive
    "scaledShiftedSigmoid" : ScaledShiftedSigmoid, # Contractive
    "smoothContractive"    : SmoothContractive, # Contractive
    "contractiveSELU"      : ContractiveSELU # Contractive
}

class ModelMode(enum.Enum):
    # Set model to training mode
    TRAINING = 'Training'
    # Set model to testing mode
    TESTING = 'Testing'

# To avoid TypeError: non-default argument '...' follows default argument
@dataclass(kw_only=True)
class ModelConf:
    model_kanCalibrationPreset: str = field(
        default  = "waveEqn2D_validated_v1",
        metadata = {
            "help": 'Validated baseline preset for fixed KANDict grid transfer'
        }
    )
    model_kanTargetDomain: List[list] = field(
        default_factory = lambda: ((0.30, 0.36), (0.30, 0.36), (0.250, 0.256)),
        metadata = {
            "help": 'Target data domain in x,y,t order; affine grid transfer canonicalizes intervals to immutable float pairs'
        }
    )
    model_kanTargetSpacing: List[float] = field(
        default_factory = lambda: (6.0e-4, 6.0e-4, 6.0e-4),
        metadata = {
            "help": 'Target x,y,t sample spacing for transfer compatibility diagnostics; does not resample data'
        }
    )
    model_kanGridSize: int = field(
        default  = 8,
        metadata = {
            "help": 'Number of KANDict core-grid intervals; validated reference uses 8'
        }
    )
    model_kanSplineOrder: int = field(
        default  = 3,
        metadata = {
            "help": 'KANDict B-spline order; validated reference uses 3'
        }
    )
    model_kanFeatureOrder: int = field(
        default  = 2,
        metadata = {
            "help": 'KANDict feature order: 1 for univariate splines, 2 includes pair interactions'
        }
    )
    model_name: str = field(
        default  = "disNonTriSym", 
        metadata = {
            "help": 'Set the model name used for saving and logging purposes'
        }
    )
    model_mode: str = field(
        default  = ModelMode.TRAINING.value, 
        metadata = {
            "help": (
                'Set model to either "Training" or "Testing" mode. However it may have a different '
                'functionality in a different context. For instance, in case of creating an instance '
                'of "Generators", it is used to set the mode on newly created generators.'
            )
        }
    )
    model_upToDim: int = field(
        default  = 0, 
        metadata = {
            "help": (
                'Max # of generators to be discovered. If < 1, then the discovery will halt '
                'when no more generator is discovered.'
            )
        }
    )
    model_savedNumGens: int = field(
        default  = 0, 
        metadata = {
            "help": 'Number of generators stored in the "checkpnt"'
        }
    )
    model_isSavedGenUnderTr: bool = field(
        default  = False, 
        metadata = {
            "help": (
                'Whether the last generator was still under training at the time of saving '
                'the "checkpnt".'
            )
        }
    )
    model_prefix: str = field(
        default  = "symGenForWaveEqn2D", 
        metadata = {
            "help": 'Prefix used for the model to be tagged for saving/restoring purposes'
        }
    )
    model_widths: List[int] = field(
        default_factory = lambda: [70, 70, 70, 70], 
        metadata        = {
            "help": (
                f'List of widths for hidden layers, ' 
                f'e.g. "100 100 100 100" without quotes for 4 hidden layers'
            )
        }
    )
    model_nonLins: List[str] = field(
        default_factory = lambda: ['tanh'], 
        metadata        = {
            "help": (
                f'List of non linearities applied to the output of each hidden layer. '
                f'If a single item is specified and len(model_widths) > 1, then the same '
                f'non-linearity is used across the output of all hidden layers'
            )
        }
    )
    model_hasBias: bool = field(
        default  = True, 
        metadata = {
            "help": 'Should every hidden layer have bias parameters'
        }
    )
    model_outHasBias: bool = field(
        default  = False, 
        metadata = {
            "help": 'Should the output layer have bias parameters'
        }
    )
    model_epsNrm: float = field(
        default  = 1e-8, 
        metadata = {
            "help": 'Used by weight normalization layer in computing "g" parameter'
        }
    )
    model_isUnnormalized: bool = field(
        default  = False, 
        metadata = {
            "help": (
                'Whether to unnormalize the evaluation of vector fields on associated '
                'normal input dataset using the statistics in the file specified by '
                '"data_unnormalizingPath" configuration option.'
            )
        }
    )
    model_evalOrder: int = field(
        default  = -1,
        metadata = {
            "help": 'Prolongation order of discovered symmetry generators.'
        }
    )
    # ################## #
    # CustSymGen-related #
    # ################## #
    model_custSymGen_vecFieldName: str = field(
        default  = "waveEqn2D_nonTrivVecFi.inversion_X", 
        metadata = {
            "help": (
                f'Name of the canonical symmetry generator to fit the model. '
                f'It is in the form of: moduleName.vectorFieldName'
            )
        }
    )
    model_custSymGen_evalOrder: int = field(
        default  = -1,
        metadata = {
            "help": 'Prolongation order of custom symmetry generator for training.'
        }
    )
    model_custSymGen_basisIsSymbolic: bool = field(
        default  = True, 
        metadata = {
            "help": (
                'Whether to prolong discovered symmetry generators by using symbolic torch library for '
                'custom symmetry generator. Note: Current underlying "SymmetryGenerator" instance '
                'already utilizes symbolic library via torch.autograd.grad library. Until a new model '
                'learning the prolongation operator itself is proposed, this flag is ignored.'
            )
        }
    )
    model_custSymGen_name: str = field(
        default  = "custSymGen", 
        metadata = {
            "help": 'Set the custSymGen model name used for saving and logging purposes'
        }
    )
    model_custSymGen_isUnnormalized: bool = field(
        default  = False, 
        metadata = {
            "help": (
                'Whether to unnormalize the evaluation of custom vector field on associated '
                'normal input dataset using the statistics in the file specified by '
                '"data_unnormalizingPath" configuration option. It is done through underlying '
                'discovered symmetry generators.'
            )
        }
    )

"""
@file eqn_conf.py
@brief Config options that belong to the data management package

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@section dependencies Dependencies
- Python 3.12+
- dataclasses
- typing
"""
from dataclasses import dataclass, field
from typing import List

# To avoid TypeError: non-default argument '...' follows default argument
@dataclass(kw_only=True)
class EqnConf:
    eqn_eqnName: str = field(
        default  = "", 
        metadata = {
            "help": (
                f'The differential equation system to work on. '
                f'See "eqn_mapping.py" file for further details'
            )
        }
    )
    eqn_isRetrOn: bool = field(
        default  = False, 
        metadata = {
            "help": 'Flag that indicates whether the retraction is turned on'
        }
    )
    
    eqn_retractionTol: float = field(
        default  = 1e-5,
        metadata = {
            "help": 'When this threshold is crossed, the retraction map is activated'
        }
    )
    eqn_initT: float = field(
        default  = 5.0, 
        metadata = {
            "help": (
                f'Initial value of the scaling parameter "t", as mentioned in '
                f'"Log Barrier Constrained CNNs" article, to be used for retraction map'
            )
        }
    )
    # Wave-equation-in-two-spatial-dimensions-related options
    eqn_waveEqnC: float = field(
        default  = 3.0, 
        metadata = {
            "help": 'Speed of the wave propagation. Should be compatible with the input dataset'
        }
    )
    

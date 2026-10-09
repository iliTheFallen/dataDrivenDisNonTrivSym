"""
@file eqn_mapping.py
@brief Add all equations here to be constructed w.r.t. specified configuration options.

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@section dependencies Dependencies
- Python 3.12+
- disNonTriSym.eqn.waveEqn2D.WaveEqn2D
"""
from disNonTriSym.eqn.waveEqn2D import WaveEqn2D

def _waveEqn2DFac(args):
    waveEqn2D = WaveEqn2D(
        isRetrOn=args.eqn_isRetrOn, 
        retractionTol=args.eqn_retractionTol, 
        initT=args.eqn_initT, 
        c=args.eqn_waveEqnC
    )
    return waveEqn2D

EQN_MAPPING = {
    'waveEqn2D' : _waveEqn2DFac
}

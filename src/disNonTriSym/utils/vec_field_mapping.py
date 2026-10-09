"""
@file eqn_mapping.py
@brief Add all canonical symmetry generators here to be constructed.

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@section dependencies Dependencies
- Python 3.12+
- disNonTriSym.eqn.waveEqn2D.WaveEqn2D
"""
from disNonTriSym.utils import waveEqn2D_nonTrivVecFi
from disNonTriSym.utils import heatEqn1D_nonTrivVecFi


VEC_FIELD_MAPPING = {
    'waveEqn2D_nonTrivVecFi': [
        waveEqn2D_nonTrivVecFi.NonTrivSymGens, 
        waveEqn2D_nonTrivVecFi.WaveEqn2DNonTrivVecFi
    ], 
    'heatEqn1D_nonTrivVecFi': [
        heatEqn1D_nonTrivVecFi.NonTrivSymGens, 
        heatEqn1D_nonTrivVecFi.HeatEqn1DNonTrivVecFi
    ]
}

def vecFieldFac(moduleName: str, vecFieldName: str):
    vecFieldStruct = VEC_FIELD_MAPPING[moduleName]
    vecFieldType   = vecFieldStruct[0](vecFieldName)
    vecField       = vecFieldStruct[1](vecFieldType)
    return vecField

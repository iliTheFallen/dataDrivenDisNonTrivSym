"""
@file data_conf.py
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
class DataConf:
    data_sampleFolder: str = field(
        default  = "datasets", 
        metadata = {
            "help": (
                'Folder in which files, that store generated samples, are located'
            )
        }
    )
    data_fileName: str = field(
        default  = "waveEqn2D.npy", 
        metadata = {
            "help": 'npy file in which samples are stored and is located in "data_sampleFolder"'
        }
    )
    data_validFileName: str = field(
        default  = "waveEqn2D.npy", 
        metadata = {
            "help": 'npy file in which validation samples are stored and is located in "data_sampleFolder"'
        }
    )
    data_padDim: int = field(
        default  = 0, 
        metadata = {
            "help": 'Sample dimension of the dataset to do the padding for distributed environments'
        }
    )
    data_accTol: float = field(
        default  = 0., 
        metadata = {
            "help": (
                f'Acceptance tolerance for a sample to be used. If it is '
                f'set to zero, then there is no sample-filtration'
            )
        }
    )
    data_batchSize: int = field(
        default  = 40, 
        metadata = {
            "help": 'Batch size'
        }
    )
    data_shuffle: bool = field(
        default  = True, 
        metadata = {
            "help": 'Should shuffle the dataset? If the env is distributed, it is not used'
        }
    )
    data_dropLast: bool = field(
        default  = False, 
        metadata = {
            "help": 'Flag indicating whether to drop the last batch with size < "data_batchSize"'
        }
    )
    data_unnormalizingPath: str = field(
        default  = '', 
        metadata = {
            "help": (
                'Data generators may produce an additional output file, that has '
                'both mean and std of the original dataset, which are used to generate '
                'its "normalized dataset". The same file could be used to "unnormalize" '
                'the evaluation of vector fields on that normalized input dataset. '
                'Please see "model_isUnnormalized" config option and "isUnnormalized" argument '
                'of forward routine of "VectorField" object.'
            )
        }
    )
    # ################## #
    # CustSymGen-related #
    # ################## #
    data_custSymGen_maxBatches: int = field(
        default  = -1, 
        metadata = {
            "help": (
                'Total # of batches to be included in solving the least square problem for '
                'global-constant coefficients.'
            )
        }
    )

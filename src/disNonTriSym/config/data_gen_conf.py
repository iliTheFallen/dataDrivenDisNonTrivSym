"""
@file data_gen_conf.py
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
import enum
from dataclasses import dataclass, field
from typing import List

class DataGenerationMode(enum.Enum):
    SOLUTION_GRAPH = 'solutionGraph'
    EQUATION_SHELL = 'equationShell'
    VEC_FIELD      = 'vecField'


# To avoid TypeError: non-default argument '...' follows default argument
@dataclass(kw_only=True)
class DataGenConf:
    """
    All default values are set in accordance with 'WaveEqn2DWithNoExtFnU0' for 
    jet-space dataset generation. As for integral curves dataset generation, 
    all default configuration options are set in accordance with the 
    wave equation in two spatial dimensions, whose coordinates on the base 
    manifold M is given by (x, y, t, u).
    """
    datagen_perturbThreshold: float = field(
        default  = 6.0e-4,
        metadata = {
            "help": 'Off-shell perturbation direction visibility threshold; independent of grid/data spacing'
        }
    )
    datagen_perturbMaxAttempts: int = field(
        default  = 50,
        metadata = {
            "help": 'Maximum random off-shell perturbation search/recovery attempts'
        }
    )
    datagen_perturbBatchSize: int = field(
        default  = 100,
        metadata = {
            "help": 'Off-shell perturbation multiprocessing task batch size; preserves ordered unshuffled partitioning'
        }
    )
    datagen_generationMode: str = field(
        default  = DataGenerationMode.EQUATION_SHELL.value, 
        metadata = {
            "help": (
                f'Data Generation mode. Should either be equal to "solutionGraph" or '
                f'"equationShell" or "integCurve"'
            )
        }
    )
    datagen_sampleDir: str = field(
        default  = "datasets", 
        metadata = {
            "help": (
                'Folder into which files, that store generated samples, are saved'
            )
        }
    )
    datagen_file: str = field(
        default  = "waveEqn2DWithNoExtFnU0.npy", 
        metadata = {
            "help": (
                'Path to the file in which the generated dataset is stored'
            )
        }
    )
    datagen_dsRatio: float = field(
        default  = 0.2, 
        metadata = {
            "help": (
                f'The percentage of the dataset reserved for validation. If it is equal to 0. '
                f'generated dataset is not split into training/validation datasets'
            )
        }
    )
    datagen_batchSize: int = field(
        default  = 1, 
        metadata = {
            "help": "Batch size if bulk-data processing is employed in the relevant module"
        }
    )
    # ########################## #
    # Checkpoint-related options #
    # ########################## #
    datagen_checkPntDir:str = field(
        default  = "checkpoints",
        metadata = {
            "help": (
                'The location where check point files will be stored.'
            )
        }
    )
    datagen_checkPntRestore: str = field(
        default  = "", 
        metadata = {
            "help": 'Folder from which the checkpnt will be restored.'
        }
    )
    datagen_checkPntGenList:List[int] = field(
        default_factory = list, # Empty-list
        metadata        = {
            "help": (
                'For which generators, the task to be carried out.'
                'If empty, then data generation task is done for all generators'
            )
        }
    )
    # TODO: Split it into common and solutionGraph related options and prepend "_sltnGraph" tag
    # ######################################################### #
    # Config options related to generation of jet space dataset #
    # ######################################################### #
    datagen_equationName: str = field(
        default  = "WaveEqn2DWithNoExtFnU0", 
        metadata = {
            "help": (
                'Key to the dictionary of data generators'
            )
        }
    )
    datagen_numCores: int = field(
        default  = 4, 
        metadata = {
            "help": 'Number of cpu-cores to run data-generation process.'
        }
    )
    datagen_icFuncs: List[str] = field(
        default_factory = lambda: ["Heaviside"], 
        metadata        = {
            "help": (
                'Key to the dictionary of functions for initial conditions'
            )
        }
    )
    datagen_domainSt: List[float] = field(
        default_factory = lambda: [-0.04, -0.04, 0.1], 
        metadata        = {
            "help": (
                'Start values for each coordinate in the domain'
            )
        }
    )
    datagen_domainEn: List[float] = field(
        default_factory = lambda: [0.08, 0.08, 0.11], 
        metadata        = {
            "help": (
                'End values for each coordinate in the domain'
            )
        }
    )
    datagen_srcDomainSt: List[float] = field(
        default_factory = lambda: None, 
        metadata        = {
            "help": (
                'Start values for each coordinate in the srcDomain'
            )
        }
    )
    datagen_srcDomainEn: List[float] = field(
        default_factory = lambda: None, 
        metadata        = {
            "help": (
                'End values for each coordinate in the srcDomain'
            )
        }
    )
    datagen_numSmpl: List[int] = field(
        default_factory = lambda: [101, 101, 11], 
        metadata        = {
            "help": (
                'Number of samples for each coordinate in the domain'
            )
        }
    )
    datagen_meanVec: List[float] = field(
        default_factory = lambda: [], 
        metadata        = {
            "help": (
                f'Mean vector for the normal density used for MVN '
                f'initial condition function'
            )
        }
    )
    datagen_varVec: List[float] = field(
        default_factory = lambda: [], 
        metadata        = {
            "help": (
                f'Variance vector for the normal density used for "MVN" '
                f'initial condition function'
            )
        }
    )
    datagen_circRegR: float = field(
        default  = 0.0, 
        metadata = {
            "help": (
                f'Radius of the circular region centered in the specified domain. '
                f'If set to 0, then a rectangular domain is used'
            )
        }
    )
    datagen_domainTol: float = field(
        default  = 1e-5, 
        metadata = {
            "help": (
                f'Small value to decide whether a point is within the range of the '
                f'domain'
            )
        }
    )
    datagen_domExt: int = field(
        default  = 1, 
        metadata = {
            "help": (
                f"Extension of the boundary to rid of irregularities occured on it "
                f"when taking derivatives of 'u(x, t)'"
            )
        }
    )
    datagen_isNormalizedDSGen: bool = field(
        default  = True, 
        metadata = {
            "help": (
                'Flag indicating whether to generate the normalized dataset alongside '
                'the original dataset'
            )
        }
    )
    datagen_normalizedDSSuffix: str = field(
        default  = "nrm", 
        metadata = {
            "help": 'Suffix to be appended to the name of the file that stores normalized dataset'
        }
    )
    datagen_normalizedDSStatsSuffix: str = field(
        default  = "nrmStats", 
        metadata = {
            "help": 'Suffix to be appended to the name of the file that stores normalized stats'
        }
    )
    datagen_isPerturbedSamples: bool = field(
        default  = True, 
        metadata = {
            "help": 'Whether to generate the sample dataset by appending its perturbed sample dataset'
        }
    )
    datagen_perturbedEps: float = field(
        default  = 1.0, 
        metadata = {
            "help": (
                f"Parameter to scale smooth perturbation function used for generating "
                f"perturbed sample dataset"
            )
        }
    )
    # Just wave equation related config options
    datagen_waveEqn2D_k: float = field(
        default  = 1.0, 
        metadata = {
            "help": 'k parameter'
        }
    )
    datagen_waveEqn2D_l: float = field(
        default  = 1.0, 
        metadata = {
            "help": 'l parameter'
        }
    )
    # ############################################################## #
    # Config options related to generation of equation shell dataset #
    # ############################################################## #
    datagen_eqnShell_genMode: str = field(
        default  = "RandomEqnShellGenerator", 
        metadata = {
            "help": (
                'Data generation mode for "Equation Shell" sampling'
            )
        }
    )
    datagen_eqnShell_projectTol: float = field(
        default  = 1e-10, 
        metadata = {
            "help": 'Equation residual tolerance used by "Equation.projectToShell" function'
        }
    )
    datagen_eqnShell_projectMaxIter: int = field(
        default  = 5, 
        metadata = {
            "help": (
                f'Number of Newton/pseudoinverse correction steps used by '
                f'"Equation.projectToShell" function'
            )
        }
    )
    datagen_eqnShell_projectBatchSize: int = field(
        default  = 8192, 
        metadata = {
            "help": (
                f'Chunk size used in the multiprocessing task of generating '
                f'equation shell sample dataset'
            )
        }
    )
    datagen_eqnShell_fiberScale: float = field(
        default  = 1.0, 
        metadata = {
            "help": 'Factor to scale randomly generator fiber coordinate values'
        }
    )
    # ############################################################################# #
    # Config options related to generation of vector field / integral curve dataset #
    # ############################################################################# #
    datagen_isSkipVecFiGen: bool = field(
        default  = False, 
        metadata = {
            "help": (
                'Whether to skip generation of the sample dataset, '
                'which contains the evaluation of vector field(s) in specified domain'
            )
        }
    )
    datagen_vecField_genIntegCurves: bool = field(
        default  = True, 
        metadata = {
            "help": 'Flag indicating whether to generate integral curves alongside vector field dataset'
        }
    )
    datagen_vecField_vecFieldName: str = field(
        default  = "waveEqn2D_nonTrivVecFi.inversion_X", 
        metadata = {
            "help": (
                f'Vector field name to generate the dataset for. It is in the form of: '
                f'moduleName.vectorFieldName'
            )
        }
    )
    datagen_vecField_integCurveEvalOrder: int = field(
        default  = 0, 
        metadata = {
            "help": 
            (
                'Evaluation order of specified vector field for integral curve generation. '
                '< 0 => Order of the underlying DE system'
            )
        }
    )
    datagen_vecField_integCurveFile: str = field(
        default  = "waveEqn2D_nonTrivVecFiXinversion_X_integCurve.npy", 
        metadata = {
            "help": (
                'Path to the file in which the generated integral curve is stored'
            )
        }
    )
    datagen_vecField_cooMapping: str = field(
        default_factory = lambda: [0, 1, 2], # Pick (x, y, t) out of (x, y, t, u)
        metadata        = {
            "help": (
                f'It shows the mapping of jet space coordinates to indices '
                f'into domain variables used for data generation. For example: '
                f'If x(0), y(1), t(2), u(3) are jet coordinates and only x, y, u '
                f'are utilized to generate subspaces, then [0, 1, 3] means the '
                f'mapping 0 -> 0, 1 -> 1, and 3 -> 2'
            )
        }
    )
    datagen_vecField_rngMin: List[float] = field(
        default_factory = lambda: [-0.5, -0.5, -0.5], # (x_0, y_0, t_0)
        metadata        = {
            "help": (
                f'A list of minimum values of the range for independent coordinates '
                f'that are used to generate starting locations for integral curves'
            )
        }
    )
    datagen_vecField_rngMax: List[float] = field(
        default_factory = lambda: [0.5, 0.5, 0.5], # (x_N, y_N, t_N)
        metadata        = {
            "help": (
                f'A list of maximum values of the range for independent coordinates '
                f'that are used to generate starting locations for integral curves'
            )
        }
    )
    datagen_vecField_numStart: List[int] = field(
        default_factory = lambda: [5, 5, 5], # Number of samples for (x, y, t) axes, resp.
        metadata        = {
            "help": (
                f'Number of starting points picked from the domain specified by '
                f'"datagen_vecField_rngMin" and "datagen_vecField_rngMax" lists'
            )
        }
    )    
    datagen_vecField_subspaces: List[list] = field(
        default_factory = lambda: [[0, 1], [0, 2], [1, 2]], # x-y, x-t, y-t subspaces
        metadata        = {
            "help": (
                f'List of subspaces onto which integral curves are projected'
                f'Indexing start with independent coordinates and they are '
                f'followed by dependent coordinates. So, the entries are actual jet '
                f'coordinate indices, not the mapping in "datagen_vecField_cooMapping"'
            )
        }
    )
    datagen_vecField_fixedValues: List[float] = field(
        default_factory = lambda: [0., 0., 0.1, 0.1], # (x_f, y_f, t_f, u_f)
        metadata        = {
            "help": (
                f'When integral curves in a subspace is generated, other coordinates should be '
                f'set to fixed values. Specify them in order, e.g. (x_f, y_f, t_f, u_f) for '
                f'the wave equation in two spatial dimensions'
            )
        }
    )
    datagen_vecField_timeIntervals: List[float] = field(
        default_factory = lambda: [[0., 0.9], [0., 0.5], [0., 1.4]], # (x-y, x-t, y-t)
        metadata        = {
            "help": (
                f'Time intervals to integrate for. There should be a separate entry '
                f'for each subspace in "datagen_vecField_subspaces"'
            )
        }
    )
    datagen_vecField_numSteps: int = field(
        default  = 100, 
        metadata = {
            "help": 'Number of steps to calculate the integration to construct any integral curve'
        }
    )
    # ######################################################### #
    # Custom-symmetry-generator approximation data generation   #
    # ######################################################### #
    datagen_custSymGen_checkPntRestore: str = field(
        default  = "", 
        metadata = {
            "help": 'Folder from which the checkpnt for custom symmetry generator will be restored.'
        }
    )

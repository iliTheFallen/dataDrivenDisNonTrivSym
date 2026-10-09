"""
@file visualization_conf.py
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

class VIZMode(enum.Enum):
    INTEGRAL_CURVES      = 'integralCurves'
    SOLUTION_TRANSLATION = 'solutionTranslation'
    CUST_SYMGEN_APPROX   = 'custSymGenApprox'

# To avoid TypeError: non-default argument '...' follows default argument
@dataclass(kw_only=True)
class VisualizationConfig:
    """
    All default values are set in accordance with 'WaveEqn2DWithNoExtFnU0' for 
    jet-space dataset generation. As for integral curves dataset generation, 
    all default configuration options are set in accordance with the 
    wave equation in two spatial dimensions, whose coordinates on the base 
    manifold M is given by (x, y, t, u).
    """
    viz_mode: str = field(
        default  = "integralCurves", 
        metadata = {
            "help": (
                "VisualizationMode to be executed. See 'VIZMode' enum class for further details "
                "in module 'visualization_conf'"
            )
        }
    )
    viz_sampleDir: str = field(
        default  = "datasets", 
        metadata = {
            "help": (
                'Folder name in which datasets for visualization are stored'
            )
        }
    )
    viz_figuresDir: str = field(
        default  = "figures", 
        metadata = {
            "help": (
                'Folder name in which figures are stored'
            )
        }
    )
    viz_layout: List[int] = field(
        default_factory = lambda: [1, 1], 
        metadata        = {
            "help": (
                f'Number of rows and columns in a single figure'
            )
        }
    )
    viz_alpha: float = field(
        default  = 0.5, 
        metadata = {
            "help": (
                f'Transparency of curves'
            )
        }
    )
    viz_lineWidth: float = field(
        default  = 4.5, 
        metadata = {
            "help": (
                f'Line width of curves'
            )
        }
    )
    viz_lineStyle: str = field(
        default  = "-", 
        metadata = {
            "help": (
                f'Line Style'
            )
        }
    )
    viz_fontSize: float = field(
        default  = 12.0, 
        metadata = {
            "help": (
                f'Font size used within figures'
            )
        }
    )
    viz_colormap: str = field(
        default  = "viridis", 
        metadata = {
            "help": (
                'colormap used for plotting surfaces'
            )
        }
    )
    # ############################## #
    # Integral curve-related options #
    # ############################## #
    viz_checkPntGenList: List[int] = field(
        default_factory = list,
        metadata        = {
            "help": (
                'Original zero-based discovered-generator checkpoint indices in loaded '
                'dataset order. Empty uses sequential indices; displayed numbers are index + 1.'
            )
        }
    )
    viz_integCurve_plotDim: int = field(
        default  = 2, 
        metadata = {
            "help": (
                'Plot dimension of each integral curve. It should either be set to 2 or 3'
            )
        }
    )
    viz_integCurve_dataset: str = field(
        default  = 'waveEqn2D_inversionX.npy', 
        metadata = {
            "help": (
                f'The name of the file in which integral curves are stored. '
                f'npy file should store np.ndarray of shape (subspaces, integral curves, steps, dimension)'
            )
        }
    )
    viz_integCurve_file: str = field(
        default  = 'waveEqn2D_inversionX.pdf', 
        metadata = {
            "help": 'The name of the file in which the plot of integral curves are stored'
        }
    )
    viz_integCurve_subspaces: List[list] = field(
        default_factory = lambda: [[0, 1], [0, 2], [1, 2]], # x-y, x-t, y-t subspaces
        metadata        = {
            "help": (
                f'List of subspaces onto which integral curves are projected'
                f'Indexing start with independent coordinates and they are '
                f'followed by dependent coordinates.'
            )
        }
    )
    viz_integCurve_colors: List[str] = field(
        default_factory = lambda: ['b', 'r', 'green'],
        metadata        = {
            "help": 'The list of colors of integral curves for subspaces in order'
        }
    )
    viz_integCurve_hasStartingPnts: bool = field(
        default  = True, 
        metadata = {
            "help": (
                f'Flag that indicates whether starting points are annotated'
            )
        }
    )
    viz_integCurve_startingPntsColor: str = field(
        default  = 'black', 
        metadata = {
            "help": (
                f'The color of starting points of integral curves'
            )
        }
    )
    viz_integCurve_startingPntsSize: float = field(
        default  = 5.0, 
        metadata = {
            "help": (
                f'The size of starting points of integral curves'
            )
        }
    )
    viz_integCurve_axisLabels: List[list] = field(
        default_factory = lambda: [['x', 'y'], ['x', 't'], ['y', 't']],
        metadata        = {
            "help": 'Axis labels for each subspace'
        }
    )
    viz_integCurve_titles: List[list] = field(
        default_factory= lambda: [
            'Projection onto x-y plane', 
            'Projection onto x-t plane',
            'Projection onto y-t plane'
        ],
        metadata={
            "help": 'Titles for plots of integral curves'
        }
    )
    # ####################################################### #
    # Custom-symmetry-generator approximation visualization   #
    # ####################################################### #
    viz_custSymGen_targetDataset: str = field(
        default  = "target_integCurves.npy",
        metadata = {
            "help": (
                "Integral-curves dataset file for the target VectorField. "
                "Expected shape: (G, S, I, steps, D)."
            )
        }
    )

    viz_custSymGen_approxDataset: str = field(
        default  = "approx_integCurves.npy",
        metadata = {
            "help": (
                "Integral-curves dataset file for the CustSymGenerator approximation. "
                "Expected shape: (G, S, I, steps, D)."
            )
        }
    )

    viz_custSymGen_targetGenIdx: int = field(
        default  = 0,
        metadata = {
            "help": (
                "Generator index to use from the target dataset along the leading G dimension."
            )
        }
    )

    viz_custSymGen_approxGenIdx: int = field(
        default  = 0,
        metadata = {
            "help": (
                "Generator index to use from the approximation dataset along the leading G dimension."
            )
        }
    )

    viz_custSymGen_targetColors: List[str] = field(
        default_factory = lambda: ["b", "r", "green"],
        metadata        = {
            "help": (
                "Colors for target-generator curves, one per projected subspace."
            )
        }
    )

    viz_custSymGen_approxColors: List[str] = field(
        default_factory = lambda: ["b", "r", "green"],
        metadata        = {
            "help": (
                "Colors for approximation curves, one per projected subspace."
            )
        }
    )

    viz_custSymGen_targetLabels: List[str] = field(
        default_factory = lambda: ["target", "target", "target"],
        metadata        = {
            "help": (
                "Legend labels for target-generator curves, one per subspace."
            )
        }
    )

    viz_custSymGen_approxLabels: List[str] = field(
        default_factory = lambda: ["approximation", "approximation", "approximation"],
        metadata        = {
            "help": (
                "Legend labels for approximation curves, one per subspace."
            )
        }
    )

    viz_custSymGen_targetLineStyle: str = field(
        default  = "-",
        metadata = {
            "help": "Line style for target-generator curves."
        }
    )

    viz_custSymGen_approxLineStyle: str = field(
        default  = "--",
        metadata = {
            "help": "Line style for approximation curves."
        }
    )

    viz_custSymGen_hasLegend: bool = field(
        default  = True,
        metadata = {
            "help": "Whether to draw a legend in each subplot."
        }
    )

    viz_custSymGen_legendLoc: str = field(
        default  = "best",
        metadata = {
            "help": "Legend location for overlay plots."
        }
    )


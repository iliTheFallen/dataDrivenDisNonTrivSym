import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from typing import List


# ############################################################ #
# ################### Plotting 3D Surfaces ################### #
# ############################################################ #
def plotSurface(
    coordMesh,
    u,
    axisLabels, 
    figsizeScale=(6, 4), 
    fig=None,
    ax=None,
    plottingOptions=None,
    isSave=True,
    isShow=False,
    file='surfacePlot.pdf'
):
    """
    @brief Plots a 3D surface for a given dataset (u) over specified coordinates (x, y).

    @param coordMesh A tuple of two 2D numpy arrays (x, y) representing the spatial domain.
    @param u A 2D numpy array representing the function values u(x, y).
    @param axisLabels A list or tuple containing three strings for the x, y, and z axis labels, respectively.
    @param figsizeScale A tuple of parameters for rescaling the each subplot.
    @param fig matplotlib figure object. If provided together with 'ax', new objects will not be created.
    @param ax matplotlib axis object. If provided together with 'fig', new objects will not be created.
    @param plottingOptions A dictionary containing optional plotting parameters:
           - "colormap": str, name of the colormap to use (default: 'viridis').
           - "title": str, title of the plot (default: None).
           - "fontSize": int, font size for labels and title (default: 12).
           - "lineWidth": float, line width for the surface (default: 0.5).
           - "rCount": int, max number of samples along x-axis (default: 255).
           - "cCount": int, max number of samples along y-axis (default: 255).
           - "formatStrXY": str, precision for float numbers on x, y axes (default: '%.3f').
           - "formatStrZ": str, precision for float numbers on z-axis (default: '%.4f').
           - "zLabelPad": float, padding before rendering label for z-axis (default: 10.0).
    @param isShow Boolean flag to display the figure (default: False).
    @param file Path to save the figure if isSave=True (default: 'surfacePlot.pdf').

    @note If no plotting options are provided, defaults similar to Matlab aesthetics are used.
    """
    # Set default plotting options for Matlab-like aesthetics
    defaultOptions = {
        "colormap": "viridis",  # Use 'viridis' as the default colormap (similar to Matlab)
        "title": None,          # Default title is None
        "fontSize": 12,         # Default font size for axis labels and title
        "lineWidth": 0.5,       # Default line width for surface
        "rCount": 255,          # Default max number of samples along x-axis
        "cCount": 255,          # Default max number of samples along y-axis
        "formatStrXY": "%.3f",  # Default precision for float numbers on x,y-axis
        "formatStrZ": "%.4f",   # Default precision for float numbers on z-axis
        "zLabelPad": 10.0        # padding to add before rendering label for z-axis
    }
    # Merge default options with user-provided options
    if plottingOptions is not None:
        defaultOptions.update(plottingOptions)

    # Create a 3D figure and axis
    if fig is None or ax is None:
        fig, ax = plt.subplots(
            1, 1, 
            figsize=figsizeScale, 
            subplot_kw={"projection": "3d"},
            squeeze=False, # Always return 'axs' as a 2-D array
            constrained_layout=True # Guarantees that the whole figure fits into Canvas
        )
        ax = ax[0, 0]
    ax.zaxis.labelpad=defaultOptions["zLabelPad"]
    ax.tick_params(axis='z', which='major', pad=8)
    # ax.view_init(azim=-70, elev=30, roll=0)
    ax.xaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrXY"]))
    ax.yaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrXY"]))
    ax.zaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrZ"]))
    # Plot the surface
    ax.plot_surface(
        coordMesh[0], 
        coordMesh[1], 
        u, 
        rcount=defaultOptions["rCount"], 
        ccount=defaultOptions["cCount"], 
        cmap=defaultOptions["colormap"], 
        linewidth=defaultOptions["lineWidth"],
        edgecolor='none'
    )
    # Add color bar
    # colorBar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    # colorBar.set_label("Function value", fontsize=defaultOptions["fontSize"])
    # Set axis labels
    ax.set_xlabel(axisLabels[0], fontsize=defaultOptions["fontSize"])
    ax.set_ylabel(axisLabels[1], fontsize=defaultOptions["fontSize"])
    ax.set_zlabel(axisLabels[2], fontsize=defaultOptions["fontSize"])
    # Set plot title if provided
    if defaultOptions["title"]:
        ax.set_title(
            defaultOptions["title"], 
            fontsize=defaultOptions["fontSize"]
        )
    # Adjust tick label sizes
    ax.tick_params(axis='both', which='major', labelsize=defaultOptions["fontSize"] - 2)
    # Save or show the plot
    if isSave:
        plt.savefig(file, dpi=300, bbox_inches="tight")
    if isShow:
        plt.show()

def plotSurfaces(
    layout,
    coordMesh,
    func,
    axisLabels, 
    figsizeScale=(6, 4), 
    plottingOptions=None,
    isSave=True,
    isShow=False,
    file='surfacePlots.pdf'
):
    """
    @brief Plots multiple 3D surfaces in a single figure with subplots.

    @param layout A tuple specifying the layout of subplots (rows, cols).
    @param coordMesh A tuple of two 2D numpy arrays (x, y) representing the spatial domain.
    @param func A list of 2D numpy arrays, each representing function values u(x, y).
    @param axisLabels A list or tuple containing three strings for the x, y, and z axis labels, respectively.
    @param figsizeScale A tuple of parameters for rescaling the each subplot.
    @param plottingOptions A dictionary containing optional plotting parameters (see `plotSurface` for details).
    @param isSave Boolean flag to save the figure as a PDF file (default: True).
    @param isShow Boolean flag to display the figure (default: False).
    @param file Path to save the figure if isSave=True (default: 'surfacePlots.pdf').

    @note Saves or displays the plot after all subplots are created.
    """
    figsize  = (figsizeScale[0]*layout[1], figsizeScale[1]*layout[0])
    fig, axs = plt.subplots(
        layout[0], 
        layout[1], 
        figsize=figsize,
        subplot_kw={"projection": "3d"},
        squeeze=False, # Always return 'axs' as a 2-D array
        constrained_layout=True # Guarantees that the whole figure fits into Canvas
    )
    lastIdx = np.prod(layout)-1
    for i in range(layout[0]):
        for j in range(layout[1]):
            idx = i*layout[1]+j
            plotSurface(
                coordMesh, 
                func[i*layout[1]+j], 
                axisLabels, 
                fig=fig, 
                ax=axs[i, j], 
                plottingOptions=None, 
                isSave=(isSave and idx == lastIdx),
                isShow=(isShow and idx == lastIdx),
                file=file
            )


# ########################################################### #
# ############### Plotting 2D integral curves ############### #
# ########################################################### #
def plotIntegralCurve(
    curves,
    axisLabels,
    subspace, 
    figsizeScale=(5, 5), 
    fig=None,
    ax=None,
    plottingOptions=None, 
    hasStartingPnts=False, 
    isSave=True,
    isShow=False,
    file='integralCurve.pdf'
):
    """
    @brief Plots integral curves of a vector field projected onto a 2D subspace.

    @param curves A numpy array of shape (num_curves, num_steps, dim) representing integral curves.
    @param axisLabels A list or tuple containing strings for the x, y, and z axis labels, respectively.
    @param subspace A tuple of two integers specifying the dimensions of the subspace to project onto.
    @param figsizeScale A tuple of parameters for rescaling the each subplot.
    @param fig matplotlib figure object. If provided together with 'ax', new objects will not be created.
    @param ax matplotlib axis object. If provided together with 'fig', new objects will not be created.
    @param plottingOptions A dictionary containing optional plotting parameters:
           - "lineStyle": str, style of the line (default: '-').
           - "lineWidth": float, width of the lines (default: 1.0).
           - "color": str or list, color(s) of the curves (default: None, uses colormap).
           - "title": str, title of the plot (default: None).
           - "fontSize": int, font size for labels and title (default: 12).
           - "startingPntsColor": str, color of the starting points attached to integral curves 
               (default: None, uses colormap).
           - "startingPntsSize": float, Size for starting points attached to integral curves (default: 5.0).
    @param hasStartingPnts Boolean flag to plot starting points of the integral curves.
    @param isSave Boolean flag to save the figure as a PDF file (default: True).
    @param isShow Boolean flag to display the figure (default: False).
    @param file Path to save the figure if isSave=True (default: 'integralCurve.pdf').

    @note Projects the curves onto the specified subspace.
    """
    # Set default plotting options
    defaultOptions = {
        "alpha": 0.5, 
        "lineStyle": "-",
        "lineWidth": 1.0,
        "color": None,
        "title": None,
        "fontSize": 12,
        "zorder": 2,
        "startingPntsColor": None, 
        "startingPntsSize": 5.0,
        "startingPntsZOrder": 10
    }
    if plottingOptions is not None:
        defaultOptions.update(plottingOptions)
    # Create a 2D figure and axis
    if fig is None or ax is None:
        fig, ax = plt.subplots(
            1, 1,
            figsize=figsizeScale, 
            squeeze=False, # Always return 'axs' as a 2-D array
            constrained_layout=True # Guarantees that the whole figure fits into Canvas
        )
    # Extract the subspace dimensions
    dimX, dimY = subspace
    # Plot each curve in the subspace
    for curve in curves:
        ax.plot(
            curve[:, dimX], 
            curve[:, dimY], 
            linestyle=defaultOptions["lineStyle"],
            linewidth=defaultOptions["lineWidth"],
            color=defaultOptions["color"], 
            alpha=defaultOptions["alpha"],
            zorder=defaultOptions["zorder"]
        )

    # Plot starting points on top of each curve
    if hasStartingPnts:
        ax.scatter(
            curves[:, 0, dimX],
            curves[:, 0, dimY],
            color=defaultOptions["startingPntsColor"], 
            s=defaultOptions["startingPntsSize"],
            zorder=defaultOptions["startingPntsZOrder"]
        )

    # Set axis labels
    ax.set_xlabel(axisLabels[0], fontsize=defaultOptions["fontSize"])
    ax.set_ylabel(axisLabels[1], fontsize=defaultOptions["fontSize"])
    # Set plot title if provided
    if defaultOptions["title"]:
        ax.set_title(defaultOptions["title"], fontsize=defaultOptions["fontSize"])
    # Adjust tick label sizes
    ax.tick_params(axis='both', which='major', labelsize=defaultOptions["fontSize"] - 2)
    # Save or show the plot
    if isSave:
        plt.savefig(file, dpi=300, bbox_inches="tight")
    if isShow:
        plt.show()

def plotIntegralCurves(
    layout: List[str], 
    curves: np.ndarray, 
    axisLabels: List[str],
    subspaces: List[list],
    figsizeScale=(5, 5), 
    plottingOptions: List[dict]=None, 
    hasStartingPnts=False, 
    startingPntsColor="black", 
    startingPntsSize=5.0, 
    isSave=True,
    isShow=False,
    file='integralCurves.pdf'
):
    """
    @brief Plots multiple sets of integral curves projected onto different subspaces.

    @param layout A tuple specifying the layout of subplots (rows, cols).
    @param curves A numpy array of shape (subspaces, num_curves, num_steps, dim) representing integral curves.
    @param axisLabels A list or tuple containing strings for the axes labels.
    @param subspaces A list of tuples, each specifying two dimensions for subspace projection.
    @param figsizeScale A tuple of parameters for rescaling the each subplot.
    @param plottingOptions A list of dictionaries containing optional plotting parameters (see `plotIntegralCurve` for details).
    @param isSave Boolean flag to save the figure as a PDF file (default: True).
    @param isShow Boolean flag to display the figure (default: False).
    @param file Path to save the figure if isSave=True (default: 'integralCurves.pdf').

    @note Saves or displays the plot after all subplots are created.
    """
    figsize  = (figsizeScale[0]*layout[1], figsizeScale[1]*layout[0])
    fig, axs = plt.subplots(
        layout[0], 
        layout[1], 
        figsize=figsize,  # Use scaled figsize
        squeeze=False, 
        constrained_layout=True
    )
    lastIdx = len(subspaces) - 1
    for i in range(layout[0]):
        for j in range(layout[1]):
            idx = i * layout[1] + j
            if idx >= len(subspaces):
                continue
            plOpt = plottingOptions[idx]
            if hasStartingPnts:
                plOpt["startingPntsColor"] = startingPntsColor
                plOpt["startingPntsSize"]  = startingPntsSize
            plotIntegralCurve(
                curves[idx, ...], 
                axisLabels[idx],
                subspaces[idx], 
                fig=fig, 
                ax=axs[i, j],
                plottingOptions=plOpt,
                hasStartingPnts=hasStartingPnts, 
                isSave=(isSave and idx == lastIdx),
                isShow=(isShow and idx == lastIdx),
                file=file
            )

# ########################################################### #
# ############### Plotting 3D integral curves ############### #
# ########################################################### #
def plotIntegralCurve3D(
    curves,
    axisLabels,
    subspace, 
    figsizeScale=(6, 5), 
    fig=None,
    ax=None,
    plottingOptions=None, 
    hasStartingPnts=False,
    hasEndingPnts=False,
    isSave=True,
    isShow=False,
    file='integralCurve3D.pdf'
):
    """
    @brief Plots integral curves of a vector field projected onto a 3D subspace.

    @param curves A numpy array of shape (num_curves, num_steps, dim).
    @param axisLabels A list or tuple containing three strings for x, y, z labels.
    @param subspace A tuple/list of three integers specifying the projected coordinates.
    @param figsizeScale A tuple controlling figure size.
    @param fig matplotlib figure object.
    @param ax matplotlib 3D axis object.
    @param plottingOptions Optional dictionary:
           - "alpha": float, curve transparency.
           - "lineStyle": str, line style.
           - "lineWidth": float, line width.
           - "color": str or None.
           - "title": str or None.
           - "fontSize": int.
           - "startingPntsColor": str.
           - "startingPntsSize": float.
           - "endingPntsColor": str.
           - "endingPntsSize": float.
           - "formatStrXY": str.
           - "formatStrZ": str.
           - "viewElev": float.
           - "viewAzim": float.
           - "viewRoll": float.
    @param hasStartingPnts Whether to mark starting points.
    @param hasEndingPnts Whether to mark ending points.
    @param isSave Whether to save the figure.
    @param isShow Whether to display the figure.
    @param file Output filename.
    """
    defaultOptions = {
        "alpha": 0.5,
        "lineStyle": "-",
        "lineWidth": 1.0,
        "color": None,
        "title": None,
        "fontSize": 12,
        "startingPntsColor": "black",
        "startingPntsSize": 8.0,
        "endingPntsColor": "red",
        "endingPntsSize": 8.0,
        "formatStrXY": "%.3f",
        "formatStrZ": "%.3f",
        "viewElev": 25,
        "viewAzim": -60,
        "viewRoll": 0
    }

    if plottingOptions is not None:
        defaultOptions.update(plottingOptions)

    if fig is None or ax is None:
        fig, axs = plt.subplots(
            1, 1,
            figsize=figsizeScale,
            subplot_kw={"projection": "3d"},
            squeeze=False,
            constrained_layout=True
        )
        ax = axs[0, 0]

    dimX, dimY, dimZ = subspace

    ax.xaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrXY"]))
    ax.yaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrXY"]))
    ax.zaxis.set_major_formatter(FormatStrFormatter(defaultOptions["formatStrZ"]))

    for curve in curves:
        ax.plot(
            curve[:, dimX],
            curve[:, dimY],
            curve[:, dimZ],
            linestyle=defaultOptions["lineStyle"],
            linewidth=defaultOptions["lineWidth"],
            color=defaultOptions["color"],
            alpha=defaultOptions["alpha"]
        )

        if hasStartingPnts:
            ax.scatter(
                curve[0, dimX],
                curve[0, dimY],
                curve[0, dimZ],
                color=defaultOptions["startingPntsColor"],
                s=defaultOptions["startingPntsSize"]
            )

        if hasEndingPnts:
            ax.scatter(
                curve[-1, dimX],
                curve[-1, dimY],
                curve[-1, dimZ],
                color=defaultOptions["endingPntsColor"],
                s=defaultOptions["endingPntsSize"]
            )

    ax.set_xlabel(axisLabels[0], fontsize=defaultOptions["fontSize"])
    ax.set_ylabel(axisLabels[1], fontsize=defaultOptions["fontSize"])
    ax.set_zlabel(axisLabels[2], fontsize=defaultOptions["fontSize"])

    if defaultOptions["title"]:
        ax.set_title(defaultOptions["title"], fontsize=defaultOptions["fontSize"])

    ax.tick_params(axis='both', which='major', labelsize=defaultOptions["fontSize"] - 2)

    ax.view_init(
        elev=defaultOptions["viewElev"],
        azim=defaultOptions["viewAzim"],
        roll=defaultOptions["viewRoll"]
    )

    if isSave:
        plt.savefig(file, dpi=300, bbox_inches="tight")

    if isShow:
        plt.show()

def plotIntegralCurves3D(
    layout, 
    curves, 
    axisLabels,
    subspaces,
    figsizeScale=(6, 5), 
    plottingOptions=None,
    hasStartingPnts=False,
    hasEndingPnts=False,
    startingPntsColor="black", 
    startingPntsSize=8.0,
    endingPntsColor="red",
    endingPntsSize=8.0,
    isSave=True,
    isShow=False,
    file='integralCurves3D.pdf'
):
    """
    @brief Plots multiple 3D projections of integral curves.

    @param layout Tuple/list (rows, cols).
    @param curves Numpy array of shape (S, I, steps, D).
           S is the number of generated curve families/start-subspaces.
    @param axisLabels List of 3-axis label lists.
    @param subspaces List of 3-coordinate projection subspaces.
    @param plottingOptions List of plotting-option dictionaries.
    """
    figsize = (figsizeScale[0] * layout[1], figsizeScale[1] * layout[0])

    fig, axs = plt.subplots(
        layout[0], 
        layout[1], 
        figsize=figsize,
        subplot_kw={"projection": "3d"},
        squeeze=False,
        constrained_layout=True
    )

    if plottingOptions is None:
        plottingOptions = [{} for _ in range(len(subspaces))]

    lastIdx = len(subspaces) - 1

    for i in range(layout[0]):
        for j in range(layout[1]):
            idx = i * layout[1] + j

            if idx >= len(subspaces):
                axs[i, j].axis("off")
                continue

            plOpt = plottingOptions[idx].copy()

            if hasStartingPnts:
                plOpt["startingPntsColor"] = startingPntsColor
                plOpt["startingPntsSize"]  = startingPntsSize

            if hasEndingPnts:
                plOpt["endingPntsColor"] = endingPntsColor
                plOpt["endingPntsSize"]  = endingPntsSize

            plotIntegralCurve3D(
                curves[idx, ...],
                axisLabels[idx],
                subspaces[idx],
                fig=fig,
                ax=axs[i, j],
                plottingOptions=plOpt,
                hasStartingPnts=hasStartingPnts,
                hasEndingPnts=hasEndingPnts,
                isSave=(isSave and idx == lastIdx),
                isShow=(isShow and idx == lastIdx),
                file=file
            )

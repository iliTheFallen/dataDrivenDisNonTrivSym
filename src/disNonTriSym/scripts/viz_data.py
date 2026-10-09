from typing import List
import os
import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from disNonTriSym.config.config_mgr import ConfigMgr
from disNonTriSym.config.visualization_conf import VisualizationConfig, VIZMode
import disNonTriSym.utils.viz_utils as vi

# ############################################### #
# ############### Integral Curves ############### #
# ############################################### #
def _resolveGeneratorIndices(args, numGens: int) -> List[int]:
    """
    @brief Resolve original checkpoint identities without changing dataset order.
    @param args Visualization options; missing, None, or empty selection is implicit.
    @param numGens Number of loaded generator families.
    @return Ordered zero-based checkpoint indices, or range(numGens) for implicit selection.
    @throws ValueError If an explicit list has the wrong length or invalid entries.
    """
    indices = getattr(args, "viz_checkPntGenList", None)
    if indices is None or (isinstance(indices, list) and len(indices) == 0):
        return list(range(numGens))
    if not isinstance(indices, list):
        raise ValueError("viz_checkPntGenList must be a list of nonnegative integers.")
    if len(indices) != numGens:
        raise ValueError(
            f"viz_checkPntGenList must contain {numGens} indices for the loaded "
            f"generator datasets, but got {len(indices)}."
        )
    for localIndex, originalIndex in enumerate(indices):
        if isinstance(originalIndex, bool) or not isinstance(originalIndex, int) or originalIndex < 0:
            raise ValueError(
                f"viz_checkPntGenList[{localIndex}] must be a nonnegative integer "
                f"(booleans are not allowed), but got {originalIndex!r}."
            )
    return list(indices)

def _prepareIntegCurveConfig(args):
    integCurFile = os.path.join(
        args.mainDir, 
        args.viz_figuresDir, 
        args.viz_integCurve_file
    )
    datasetPath = os.path.join(
        args.mainDir, 
        args.viz_sampleDir, 
        args.viz_integCurve_dataset
    )
    subspacePlOpt = []
    commonOptions = {
        "alpha": args.viz_alpha, 
        "lineStyle": args.viz_lineStyle,
        "lineWidth": args.viz_lineWidth,
        "fontSize": args.viz_fontSize,
    }
    for i in range(len(args.viz_integCurve_subspaces)):
        plottingOptions = copy.deepcopy(commonOptions)
        plottingOptions["color"] = args.viz_integCurve_colors[i]
        plottingOptions["title"] = args.viz_integCurve_titles[i]
        subspacePlOpt.append(plottingOptions)
    return (datasetPath, integCurFile, subspacePlOpt)

def _vizIntegCurvePlot(args, gCurve: np.ndarray, fileName: str, subspacePlOpt: List[dict]):
    if args.viz_integCurve_plotDim == 2:
        vi.plotIntegralCurves(
            args.viz_layout, 
            gCurve,
            args.viz_integCurve_axisLabels,
            args.viz_integCurve_subspaces,
            plottingOptions=subspacePlOpt, 
            hasStartingPnts=args.viz_integCurve_hasStartingPnts, 
            startingPntsColor=args.viz_integCurve_startingPntsColor, 
            startingPntsSize=args.viz_integCurve_startingPntsSize, 
            isSave=True,
            isShow=False,
            file=fileName
        )
    elif args.viz_integCurve_plotDim == 3:
        vi.plotIntegralCurves3D(
            args.viz_layout, 
            gCurve,
            args.viz_integCurve_axisLabels,
            args.viz_integCurve_subspaces,
            plottingOptions=subspacePlOpt, 
            hasStartingPnts=args.viz_integCurve_hasStartingPnts, 
            startingPntsColor=args.viz_integCurve_startingPntsColor, 
            startingPntsSize=args.viz_integCurve_startingPntsSize, 
            isSave=True,
            isShow=False,
            file=fileName
        )
    else:
        raise ValueError(
            f"Unsupported viz_integCurve_plotDim={args.viz_integCurve_plotDim}. "
            "Use 2 or 3."
        )

# ######################################################### #
# ############### Custom Symmetry Generator ############### #
# ######################################################### #
def _selectCurveFamily(curves: np.ndarray, genIdx: int) -> np.ndarray:
    """
    Select one generator family from an integral-curves dataset of shape
    (G, S, I, steps, D), returning shape (S, I, steps, D).
    """
    if curves.ndim != 5:
        raise ValueError(
            f"Expected integral-curves dataset of shape (G, S, I, steps, D), "
            f"but got shape {curves.shape}."
        )
    G = curves.shape[0]
    if genIdx < 0 or genIdx >= G:
        raise IndexError(
            f"Requested generator index {genIdx}, but dataset only has G={G} generators."
        )
    return curves[genIdx, ...]

def _prepareCustSymGenApproxConfig(args):
    targetPath = os.path.join(
        args.mainDir, 
        args.viz_sampleDir, 
        args.viz_custSymGen_targetDataset
    )
    approxPath = os.path.join(
        args.mainDir, 
        args.viz_sampleDir, 
        args.viz_custSymGen_approxDataset
    )
    outFile = os.path.join(
        args.mainDir, 
        args.viz_figuresDir, 
        args.viz_integCurve_file
    )

    targetPlOpt = []
    approxPlOpt = []

    commonTarget = {
        "zorder": 2, 
        "alpha": args.viz_alpha,
        "lineStyle": args.viz_custSymGen_targetLineStyle,
        "lineWidth": args.viz_lineWidth,
        "fontSize": args.viz_fontSize, 
        "startingPntsZOrder": 20, 
        "startingPntsColor": args.viz_integCurve_startingPntsColor, 
        "startingPntsSize": args.viz_integCurve_startingPntsSize

    }
    commonApprox = {
        "zorder": 1, 
        "alpha": args.viz_alpha,
        "lineStyle": args.viz_custSymGen_approxLineStyle,
        "lineWidth": args.viz_lineWidth,
        "fontSize": args.viz_fontSize
    }

    S = len(args.viz_integCurve_subspaces)
    if len(args.viz_custSymGen_targetColors) != S:
        raise ValueError(
            f"viz_custSymGen_targetColors should have length {S}, "
            f"but got {len(args.viz_custSymGen_targetColors)}."
        )
    if len(args.viz_custSymGen_approxColors) != S:
        raise ValueError(
            f"viz_custSymGen_approxColors should have length {S}, "
            f"but got {len(args.viz_custSymGen_approxColors)}."
        )
    if len(args.viz_custSymGen_targetLabels) != S:
        raise ValueError(
            f"viz_custSymGen_targetLabels should have length {S}, "
            f"but got {len(args.viz_custSymGen_targetLabels)}."
        )
    if len(args.viz_custSymGen_approxLabels) != S:
        raise ValueError(
            f"viz_custSymGen_approxLabels should have length {S}, "
            f"but got {len(args.viz_custSymGen_approxLabels)}."
        )

    for i in range(S):
        tOpt = copy.deepcopy(commonTarget)
        aOpt = copy.deepcopy(commonApprox)

        tOpt["color"] = args.viz_custSymGen_targetColors[i]
        aOpt["color"] = args.viz_custSymGen_approxColors[i]

        tOpt["title"] = args.viz_integCurve_titles[i]
        aOpt["title"] = args.viz_integCurve_titles[i]

        targetPlOpt.append(tOpt)
        approxPlOpt.append(aOpt)

    return targetPath, approxPath, outFile, targetPlOpt, approxPlOpt

def _vizCustSymGenApproxPlot(
    args,
    targetCurves: np.ndarray,
    approxCurves: np.ndarray,
    fileName: str,
    targetPlOpt: List[dict],
    approxPlOpt: List[dict]
):
    """
    Overlay target and approximation integral curves on the same subplot grid.

    Both inputs must have shape (S, I, steps, D).
    """
    if targetCurves.shape != approxCurves.shape:
        raise ValueError(
            f"Target and approximation curves should have identical shapes, "
            f"but got {targetCurves.shape} and {approxCurves.shape}."
        )

    S = len(args.viz_integCurve_subspaces)
    if targetCurves.shape[0] != S:
        raise ValueError(
            f"Number of projected subspaces in data ({targetCurves.shape[0]}) "
            f"does not match len(viz_integCurve_subspaces)={S}."
        )

    if args.viz_integCurve_plotDim == 2:
        figsize = (5 * args.viz_layout[1], 5 * args.viz_layout[0])
        fig, axs = plt.subplots(
            args.viz_layout[0],
            args.viz_layout[1],
            figsize=figsize,
            squeeze=False,
            constrained_layout=True
        )

        for i in range(args.viz_layout[0]):
            for j in range(args.viz_layout[1]):
                idx = i * args.viz_layout[1] + j
                if idx >= S:
                    continue

                ax = axs[i, j]

                # Plot approximation
                vi.plotIntegralCurve(
                    approxCurves[idx, ...],
                    args.viz_integCurve_axisLabels[idx],
                    args.viz_integCurve_subspaces[idx],
                    fig=fig,
                    ax=ax,
                    plottingOptions=approxPlOpt[idx],
                    hasStartingPnts=False,
                    isSave=False,
                    isShow=False
                )

                # Plot target
                vi.plotIntegralCurve(
                    targetCurves[idx, ...],
                    args.viz_integCurve_axisLabels[idx],
                    args.viz_integCurve_subspaces[idx],
                    fig=fig,
                    ax=ax,
                    plottingOptions=targetPlOpt[idx],
                    hasStartingPnts=args.viz_integCurve_hasStartingPnts, 
                    isSave=False,
                    isShow=False
                )

                if args.viz_custSymGen_hasLegend:
                    handles = [
                        Line2D(
                            [0], [0],
                            color=targetPlOpt[idx]["color"],
                            linestyle=targetPlOpt[idx]["lineStyle"],
                            linewidth=targetPlOpt[idx]["lineWidth"],
                            label=args.viz_custSymGen_targetLabels[idx]
                        ),
                        Line2D(
                            [0], [0],
                            color=approxPlOpt[idx]["color"],
                            linestyle=approxPlOpt[idx]["lineStyle"],
                            linewidth=approxPlOpt[idx]["lineWidth"],
                            label=args.viz_custSymGen_approxLabels[idx]
                        )
                    ]
                    ax.legend(
                        handles=handles,
                        loc=args.viz_custSymGen_legendLoc,
                        fontsize=args.viz_fontSize - 1
                    )

        plt.savefig(fileName, dpi=300, bbox_inches="tight")
        plt.close(fig)

    elif args.viz_integCurve_plotDim == 3:
        figsize = (6 * args.viz_layout[1], 5 * args.viz_layout[0])
        fig, axs = plt.subplots(
            args.viz_layout[0],
            args.viz_layout[1],
            figsize=figsize,
            subplot_kw={"projection": "3d"},
            squeeze=False,
            constrained_layout=True
        )

        for i in range(args.viz_layout[0]):
            for j in range(args.viz_layout[1]):
                idx = i * args.viz_layout[1] + j
                if idx >= S:
                    continue

                ax = axs[i, j]

                # Plot approximation
                vi.plotIntegralCurve3D(
                    approxCurves[idx, ...],
                    args.viz_integCurve_axisLabels[idx],
                    args.viz_integCurve_subspaces[idx],
                    fig=fig,
                    ax=ax,
                    plottingOptions=approxPlOpt[idx],
                    hasStartingPnts=False,
                    hasEndingPnts=False,
                    isSave=False,
                    isShow=False
                )

                # Plot target
                vi.plotIntegralCurve3D(
                    targetCurves[idx, ...],
                    args.viz_integCurve_axisLabels[idx],
                    args.viz_integCurve_subspaces[idx],
                    fig=fig,
                    ax=ax,
                    plottingOptions=targetPlOpt[idx],
                    hasStartingPnts=args.viz_integCurve_hasStartingPnts, 
                    hasEndingPnts=False,
                    isSave=False,
                    isShow=False
                )

                if args.viz_custSymGen_hasLegend:
                    handles = [
                        Line2D(
                            [0], [0],
                            color=targetPlOpt[idx]["color"],
                            linestyle=targetPlOpt[idx]["lineStyle"],
                            linewidth=targetPlOpt[idx]["lineWidth"],
                            label=args.viz_custSymGen_targetLabels[idx]
                        ),
                        Line2D(
                            [0], [0],
                            color=approxPlOpt[idx]["color"],
                            linestyle=approxPlOpt[idx]["lineStyle"],
                            linewidth=approxPlOpt[idx]["lineWidth"],
                            label=args.viz_custSymGen_approxLabels[idx]
                        )
                    ]
                    ax.legend(
                        handles=handles,
                        loc=args.viz_custSymGen_legendLoc,
                        fontsize=args.viz_fontSize - 1
                    )

        plt.savefig(fileName, dpi=300, bbox_inches="tight")
        plt.close(fig)

    else:
        raise ValueError(
            f"viz_integCurve_plotDim should be 2 or 3, but got {args.viz_integCurve_plotDim}."
        )

# ########################################### #
# ############### Entry point ############### #
# ########################################### #
def main(args):
    vizMode = VIZMode(args.viz_mode) # Will throw-exception on invalid value

    # ############################################### #
    # ############### Integral Curves ############### #
    # ############################################### #
    if vizMode == VIZMode.INTEGRAL_CURVES:
        (
            datasetPath, 
            integCurFile, 
            subspacePlOpt
        ) = _prepareIntegCurveConfig(args)

        curves           = np.load(datasetPath) # (G, S, I, steps, D), where I=# of starting points
        G                = curves.shape[0]
        generatorIndices = _resolveGeneratorIndices(args, G)
        fN, ext          = integCurFile.split(".")

        for g in range(G):
            gCurve        = curves[g, ...] # (S, I, steps, D)
            originalIndex = generatorIndices[g]
            fileName      = f"{fN}_vecFi#{originalIndex+1}.{ext}"
            print(
                f"  +Plotting integral curves of shape: {gCurve.shape} into {fileName}...", 
                flush=True
            )
            _vizIntegCurvePlot(args, gCurve, fileName, subspacePlOpt)
    # #################################################### #
    # ############### Solution Translation ############### #
    # #################################################### #
    elif vizMode == VIZMode.SOLUTION_TRANSLATION:
        raise NotImplementedError("Visualization mode 'translating solutions' hasn't been implemented yet")
    # ####################################################################### #
    # ############### Custom Symmetry Generator Approximation ############### #
    # ####################################################################### #
    elif vizMode == VIZMode.CUST_SYMGEN_APPROX:
        (
            targetPath,
            approxPath,
            outFile,
            targetPlOpt,
            approxPlOpt
        ) = _prepareCustSymGenApproxConfig(args)

        targetAll = np.load(targetPath)   # (G, S, I, steps, D)
        approxAll = np.load(approxPath)   # (G, S, I, steps, D)

        targetCurves = _selectCurveFamily(
            targetAll,
            args.viz_custSymGen_targetGenIdx
        )  # (S, I, steps, D)

        approxCurves = _selectCurveFamily(
            approxAll,
            args.viz_custSymGen_approxGenIdx
        )  # (S, I, steps, D)

        print(
            f"  +Plotting target/approximation overlay with shapes "
            f"{targetCurves.shape} and {approxCurves.shape} into {outFile}...",
            flush=True
        )

        _vizCustSymGenApproxPlot(
            args,
            targetCurves,
            approxCurves,
            outFile,
            targetPlOpt,
            approxPlOpt
        )

if __name__ == '__main__':
    # Prepare configuration
    vizParser = ConfigMgr(parserDescr="Parser for visualization management")
    vizParser.addConfig(VisualizationConfig())
    args = vizParser.prepInpArgs()
    print("*** Config options for Visualization Management:", flush=True)
    print(str(vizParser))
    main(args)

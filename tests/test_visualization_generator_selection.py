"""Lightweight identity checks with synthetic data and no saved plots."""
import io
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from disNonTriSym.config.visualization_conf import VisualizationConfig
from disNonTriSym.scripts import viz_data


class VisualizationSelectionTests(unittest.TestCase):
    def runVisualization(self, indices, count, missing=False):
        args = SimpleNamespace(**vars(VisualizationConfig()), mainDir='/fixture')
        if missing:
            del args.viz_checkPntGenList
        else:
            args.viz_checkPntGenList = indices
        curves = np.arange(count * 3 * 2 * 4 * 3).reshape(count, 3, 2, 4, 3)
        output = io.StringIO()
        with patch.object(viz_data.np, 'load', return_value=curves), \
                patch.object(viz_data.vi, 'plotIntegralCurves') as plot, \
                patch.object(viz_data.vi, 'plotIntegralCurves3D') as plot3D, \
                redirect_stdout(output):
            viz_data.main(args)
        self.assertFalse(plot3D.called)
        self.assertEqual(plot.call_count, count)
        for local, call in enumerate(plot.call_args_list):
            self.assertEqual(call.args[0], args.viz_layout)
            np.testing.assert_array_equal(call.args[1], curves[local])
            self.assertTrue(np.shares_memory(call.args[1], curves))
            self.assertEqual(call.args[2:], (args.viz_integCurve_axisLabels, args.viz_integCurve_subspaces))
            self.assertEqual(call.kwargs, dict(
                plottingOptions=[dict(alpha=args.viz_alpha, lineStyle=args.viz_lineStyle,
                    lineWidth=args.viz_lineWidth, fontSize=args.viz_fontSize,
                    color=color, title=title) for color, title in
                    zip(args.viz_integCurve_colors, args.viz_integCurve_titles)],
                hasStartingPnts=args.viz_integCurve_hasStartingPnts,
                startingPntsColor=args.viz_integCurve_startingPntsColor,
                startingPntsSize=args.viz_integCurve_startingPntsSize,
                isSave=True, isShow=False, file=call.kwargs['file']))
        return [call.kwargs['file'] for call in plot.call_args_list], output.getvalue()

    def test_explicit_filename_and_log_identity_preserves_plot_construction(self):
        for indices in ([0, 1, 2, 3], [4, 5, 6, 7, 8], [9, 10], [7, 4, 8]):
            with self.subTest(indices=indices):
                files, output = self.runVisualization(indices, len(indices))
                expected = [f'/fixture/figures/waveEqn2D_inversionX_vecFi#{g+1}.pdf' for g in indices]
                self.assertEqual(files, expected)
                self.assertEqual(output, ''.join(
                    f'  +Plotting integral curves of shape: (3, 2, 4, 3) into {file}...\n'
                    for file in expected))

    def test_missing_empty_null_and_default_preserve_behavior(self):
        baseline = self.runVisualization(None, 3, missing=True)
        for indices in ([], None, VisualizationConfig().viz_checkPntGenList):
            self.assertEqual(self.runVisualization(indices, 3), baseline)
        self.assertEqual(baseline[0], [f'/fixture/figures/waveEqn2D_inversionX_vecFi#{g}.pdf' for g in (1, 2, 3)])

    def test_invalid_selection_rejected_before_plotting(self):
        for indices, message in (([0], 'must contain 2'), ([0, 1, 2], 'must contain 2'),
                ([-1, 0], 'nonnegative integer'), ([1.0, 0], 'nonnegative integer'),
                (['1', 0], 'nonnegative integer'), ([None, 0], 'nonnegative integer'),
                ([True, 0], 'nonnegative integer'), ([False, 0], 'nonnegative integer'),
                ('01', 'must be a list')):
            with self.subTest(indices=indices), \
                    patch.object(viz_data, '_vizIntegCurvePlot') as plot, \
                    self.assertRaisesRegex(ValueError, message):
                self.runVisualization(indices, 2)
            self.assertFalse(plot.called)


if __name__ == '__main__':
    unittest.main()

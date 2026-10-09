"""
Deterministic checkpoint selection fixtures; no training or production curves.
"""
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from disNonTriSym.model.generators import Generators
from disNonTriSym.scripts import data_gen


class FixtureField(nn.Module):
    def __init__(self):
        super().__init__()
        self.coeff = nn.Parameter(torch.zeros(2))
        self.register_buffer('scale', torch.zeros(2))

    def forward(self, points, **kwargs):
        return torch.as_tensor(points) * self.coeff + self.scale


class FixtureGenerators(nn.Module):
    def __init__(self, count):
        super().__init__()
        self._generators = nn.ModuleList([FixtureField() for _ in range(count)])

    def __iter__(self):
        return iter(self._generators)

    def __len__(self):
        return len(self._generators)


def setupFixture(args, eqn, device, count, **kwargs):
    torch.rand(1)  # Verify reconstruction preserves RNG even for random setup.
    return FixtureGenerators(count).to(device)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'model.pth'
        self.original = FixtureGenerators(11)
        with torch.no_grad():
            for idx, gen in enumerate(self.original):
                gen.coeff.fill_(idx + 1)
                gen.scale.fill_(idx + 21)
        torch.save(self.original.state_dict(), self.path)
        patcher = patch.object(data_gen.SymGenTrainer, 'setupSymGenModel', setupFixture)
        patcher.start()
        self.addCleanup(patcher.stop)

    def load(self, indices):
        return data_gen._setupDiscoveredGenerators(None, torch.device('cpu'), None, 4, self.path, indices)

    def test_selection_identity_order_and_rng(self):
        for requested in ([0, 1, 2, 3], [4, 5, 6, 7, 8], [4], [7, 4, 8], [1, 10], []):
            with self.subTest(requested=requested):
                rng = torch.get_rng_state().clone()
                selected = self.load(requested)
                torch.testing.assert_close(torch.get_rng_state(), rng)
                expected = requested or list(range(4))
                self.assertEqual(len(selected), len(expected))
                for local, saved in zip(selected, expected):
                    self.assertEqual(local._savedGeneratorIndex, saved)
                    for key, value in local.state_dict().items():
                        torch.testing.assert_close(value, self.original._generators[saved].state_dict()[key])
                    points = torch.tensor([[1., 2.]])
                    torch.testing.assert_close(local(points), self.original._generators[saved](points))

    def test_invalid_indices(self):
        for requested, message in (([11], 'unavailable'), ([-1], 'non-negative'), ([4, 4], 'Duplicate'), ([1.5], 'integer'), ([True], 'integer')):
            with self.subTest(requested=requested), self.assertRaisesRegex(ValueError, message):
                self.load(requested)

    def test_missing_selected_state_is_not_left_initialized(self):
        state = self.original.state_dict()
        del state['_generators.4.scale']
        torch.save(state, self.path)
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            self.load([4])

    def test_custom_reconstruction_uses_configured_prefix(self):
        with patch.object(data_gen, '_setupCustSymGenModel', side_effect=lambda args, device, eqn, basis, file: basis):
            basis = data_gen._createVecFi(None, '', '', None, 4, self.path, [7, 4, 8], 'custom.pth')
        self.assertEqual([gen._savedGeneratorIndex for gen in basis], [0, 1, 2, 3])
        for idx, gen in enumerate(basis):
            torch.testing.assert_close(gen.coeff, self.original._generators[idx].coeff)

    def test_stationary_warning_remains_active(self):
        class Stationary:
            jetSpace = SimpleNamespace(order=0, numCoords=[0, 2])

            def __call__(self, points, **kwargs):
                return torch.zeros_like(torch.as_tensor(points))

            def invalidateLastEval(self):
                pass

            def generateIntegralCurves(self, interval, points, steps, **kwargs):
                return torch.as_tensor(points).unsqueeze(1).repeat(1, steps, 1)

        output = io.StringIO()
        with redirect_stdout(output):
            data_gen._doGenIntegCurves(Stationary(), np.zeros(2), 2, 0, [0, 1], np.array([0., 1.]), np.array([[1., 2.]]))
        self.assertIn('+Nearly stationary starting point', output.getvalue())


class ProductionSelectionTests(unittest.TestCase):
    def test_real_generator_state_and_values(self):
        from test_rank_stabilization_preflight import modelArgs, WaveEqn2D, waveAnchors
        args, eqn = modelArgs(), WaveEqn2D(isRetrOn=False)
        device = torch.device('cpu')
        original = data_gen.SymGenTrainer.setupSymGenModel(args, eqn, device, 9, rank=-1)
        with torch.no_grad():
            for idx, gen in enumerate(original):
                for param in gen.parameters():
                    param.fill_((idx + 1) * 0.01)
        original.modelMode = data_gen.mc.ModelMode.TESTING
        points = waveAnchors(eqn, count=2).to(dtype=next(original.parameters()).dtype)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.pth'
            torch.save(original.state_dict(), path)
            for requested in ([4], [4, 5, 6, 7, 8], [7, 4, 8]):
                selected = data_gen._setupDiscoveredGenerators(args, device, eqn, 9, path, requested)
                self.assertEqual(len(selected), len(requested))
                for local, saved in zip(selected, requested):
                    for key, value in local.state_dict().items():
                        torch.testing.assert_close(value, original[saved].state_dict()[key])
                    torch.testing.assert_close(local(points, evalOrder=0), original[saved](points, evalOrder=0))


if __name__ == '__main__':
    unittest.main()

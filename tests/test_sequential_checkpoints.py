"""Lightweight sequential checkpoint fixtures; no scientific data or training."""
import errno
import io
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.data.book_keeping import BookKeeping
from disNonTriSym.trainTest.symGen_trainer import (
    SymGenTrainer, DODQualifier, DOD_SYM_RAW_RMS, DOD_NTR_TAIL,
)
from disNonTriSym.trainTest import trainTest_utils as tu


class FixtureGenerators(nn.Module):
    def __init__(self, count):
        super().__init__()
        self._generators = nn.ModuleList([nn.Linear(2, 1) for _ in range(count)])

    def __len__(self):
        return len(self._generators)


class FixtureOptimizer:
    def __init__(self, model, bk):
        self.model = self.module = model
        self._bookKeeping = bk
        self.constructorDraw = torch.rand(1)
        self.costFuncs = self.constraints = {}
        self.payload = len(model)

    def state_dict(self):
        return {'generator': len(self.module), 'payload': self.payload}

    def load_state_dict(self, state, strict=True):
        assert state['generator'] == len(self.module)
        self.payload = state['payload']

    def updateModel(self, model):
        assert model is self.model

    def addCache(self, *args):
        pass

    def generateAnchorDataset(self, *args, **kwargs):
        pass


class FixtureTrainer(SymGenTrainer):
    @staticmethod
    def setupSymGenModel(args, eqn, device, numGens, **kwargs):
        return FixtureGenerators(numGens).to(device)

    def _setupOptimizer(self, model, *args):
        return FixtureOptimizer(model, self._bk)

    def _initCurrentGenParams(self, model, **kwargs):
        self.initializations += 1


class SequentialCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.trainer = self.makeTrainer()
        setup = patch.object(SymGenTrainer, 'setupSymGenModel', FixtureTrainer.setupSymGenModel)
        setup.start()
        self.addCleanup(setup.stop)

    def makeTrainer(self):
        trainer = object.__new__(FixtureTrainer)
        trainer._savedCheckDir = self.temp.name
        trainer._modelPrefix = 'fixture'
        trainer._rank, trainer._worldSize = 0, 1
        trainer._device = torch.device('cpu')
        trainer._args = SimpleNamespace(**vars(TrainTestConf()), model_isSavedGenUnderTr=False)
        trainer._args.trainTest_dEpoches = 1
        trainer._eqn = None
        trainer._bk = BookKeeping()
        trainer._logFile = io.StringIO()
        trainer._lastSavedModel = None
        trainer._curOrbitDim = 0
        trainer._isRestored = False
        trainer._smplrEpoch = 0
        trainer._discoveryStopStatus = None
        trainer._dodQual = DODQualifier([DOD_SYM_RAW_RMS, DOD_NTR_TAIL], trainer._device)
        trainer._numBatches = 1
        trainer._valNumBatches = 1
        trainer._dataLoader = trainer._valDataLoader = None
        trainer.initializations = 0
        return trainer

    def archive(self, count=3):
        previous = None
        for gen in range(1, count + 1):
            self.trainer._curOrbitDim = gen
            self.trainer._bestRetainedBoundary = gen - 1
            model = FixtureGenerators(gen)
            if previous is not None:
                for idx in range(gen - 1):
                    model._generators[idx].load_state_dict(previous._generators[idx].state_dict())
            self.trainer._bk = BookKeeping()
            self.trainer._bk.addEntry('generator', gen)
            self.trainer._smplrEpoch = gen * 10
            optimizer = FixtureOptimizer(model, self.trainer._bk)
            torch.manual_seed(100 + gen)
            np.random.seed(100 + gen)
            random.seed(100 + gen)
            self.trainer._saveTheBestChkPnt(optimizer, gen, suffix=f'symGen{gen}')
            previous = model
        self.trainer._optimizer = optimizer
        return Path(self.temp.name) / self.trainer.lastSavedModel

    def assertRaisesMessage(self, exception, fragment, fn):
        with self.assertRaisesRegex(exception, fragment):
            fn()

    def test_fresh_session_and_marker_last(self):
        self.trainer._initDiscovery()
        self.assertEqual(self.trainer._curOrbitDim, 1)
        self.assertEqual(self.trainer.initializations, 1)
        self.assertIs(self.trainer._bk, self.trainer._optimizer._bookKeeping)
        import os
        with patch('disNonTriSym.trainTest.symGen_trainer.os.replace', wraps=os.replace) as replace:
            self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 1, 'symGen1')
        self.assertEqual(Path(replace.call_args_list[-1].args[1]).name, 'sequential_best.pth')

    def test_repeated_rename_same_path_and_preservation(self):
        directory = self.archive(2)
        earlier = {p.name: p.read_bytes() for p in directory.glob('*_gen#1.pth')}
        self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 7, suffix='symGen2')
        moved = Path(self.temp.name) / self.trainer.lastSavedModel
        self.assertFalse(directory.exists())
        self.assertEqual(earlier, {p.name: p.read_bytes() for p in moved.glob('*_gen#1.pth')})
        self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 7, suffix='symGen2')
        self.assertEqual(set(p.name for p in moved.iterdir()), {'model.pth', 'sequential_best.pth'} |
                         {f'{kind}_gen#{gen}.pth' for kind in ('rng', 'optimizer', 'trainer', 'bk')
                          for gen in (1, 2)})

    def test_new_generator_rng_prefix_and_bk(self):
        directory = self.archive(3)
        trainer = self.makeTrainer()
        trainer._lastSavedModel = directory.name
        trainer._curOrbitDim = 1
        oldBK = trainer._bk
        rng = torch.load(directory / 'rng_gen#1.pth', weights_only=False)
        tu.restoreRngState(rng)
        expected = FixtureGenerators(2)
        expectedOptimizerDraw = torch.rand(1)
        torch.manual_seed(999)
        trainer._initDiscovery()
        self.assertEqual(trainer._curOrbitDim, 2)
        self.assertIsNot(trainer._bk, oldBK)
        self.assertIs(trainer._bk, trainer._optimizer._bookKeeping)
        self.assertEqual(len(trainer._bk), 0)
        self.assertTrue(torch.equal(trainer._optimizer.constructorDraw, expectedOptimizerDraw))
        saved = torch.load(directory / 'model.pth', weights_only=True)
        for key, value in trainer._optimizer.model.state_dict().items():
            reference = saved[key] if key.startswith('_generators.0.') else expected.state_dict()[key]
            self.assertTrue(torch.equal(value, reference), key)
        earlier = {p.name: p.read_bytes() for p in directory.glob('*_gen#1.pth')}
        trainer._saveTheBestChkPnt(trainer._optimizer, 8, suffix='symGen2')
        branch = Path(self.temp.name) / trainer.lastSavedModel
        self.assertFalse(any(branch.glob('*_gen#3.pth')))
        self.assertEqual(earlier, {p.name: p.read_bytes() for p in branch.glob('*_gen#1.pth')})
        self.assertEqual(torch.load(branch / 'sequential_best.pth', weights_only=False)['numGens'], 2)

    def test_full_selection_identity_rng_and_following_session(self):
        directory = self.archive(3)
        trainer = self.makeTrainer()
        trainer._lastSavedModel = directory.name
        trainer._curOrbitDim = 2
        trainer._args.model_isSavedGenUnderTr = True
        trainer._initDiscovery()
        self.assertEqual(trainer.initializations, 0)
        self.assertEqual(trainer._curOrbitDim, 2)
        self.assertEqual(trainer._optimizer.payload, 2)
        self.assertEqual(trainer._smplrEpoch, 20)
        self.assertEqual(trainer._bk.getEntry('generator'), 2)
        self.assertIs(trainer._bk, trainer._optimizer._bookKeeping)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch.load(
            directory / 'rng_gen#2.pth', weights_only=False)['torch_cpu']))
        parameters = tuple(trainer._optimizer.model.parameters())
        files = trainer._discoveryCheckPointFiles(directory.name, 2, False)
        trainer._restoreDiscoveryCheckPoint(files, trainer._optimizer, r'_generators\.(?:0|1)\..*', False)
        self.assertTrue(all(a is b for a, b in zip(parameters, trainer._optimizer.model.parameters())))
        trainer._saveTheBestChkPnt(trainer._optimizer, 9, suffix='symGen2')
        self.assertFalse(any((Path(self.temp.name) / trainer.lastSavedModel).glob('*_gen#3.pth')))
        trainer._initDiscovery()
        self.assertEqual(trainer._curOrbitDim, 3)
        self.assertEqual(trainer.initializations, 1)
        self.assertEqual(len(trainer._bk), 0)

    def test_missing_files_no_fallback_and_model_only_requirements(self):
        directory = self.archive(2)
        (directory / 'optimizer_gen#1.pth').unlink()
        self.assertIsNotNone(self.trainer._discoveryCheckPointFiles(directory.name, 1, True))
        self.assertRaisesMessage(FileNotFoundError, 'optimizer_gen#1', lambda:
                                 self.trainer._discoveryCheckPointFiles(directory.name, 1, False))
        (directory / 'rng_gen#1.pth').unlink()
        torch.save(tu.captureRngState(), directory / 'rng.pth')
        self.assertRaisesMessage(FileNotFoundError, 'rng_gen#1', lambda:
                                 self.trainer._discoveryCheckPointFiles(directory.name, 1, True))

    def test_preflight_model_coverage_shapes_marker_and_rng(self):
        directory = self.archive(1)
        original = torch.load(directory / 'model.pth', weights_only=True)
        for state in ({}, dict(original, **{'_generators.0.weight': torch.zeros(1, 3)})):
            torch.save(state, directory / 'model.pth')
            before = torch.get_rng_state().clone()
            self.assertRaisesMessage(ValueError, 'schema mismatch', lambda:
                                     self.trainer._discoveryCheckPointFiles(directory.name, 1, True))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.save(original, directory / 'model.pth')
        self.assertRaisesMessage(ValueError, 'outside', lambda:
                                 self.trainer._discoveryCheckPointFiles(directory.name, 2, True))
        torch.save({'format': 'old', 'numGens': 1}, directory / 'sequential_best.pth')
        self.assertRaisesMessage(ValueError, 'Malformed', lambda:
                                 self.trainer._discoveryCheckPointFiles(directory.name, 1, True))

    def test_collisions_rename_error_and_serialization_failure(self):
        directory = self.archive(1)
        collision = Path(self.temp.name) / 'fixture_symGen1_4'
        collision.mkdir()
        self.assertRaisesMessage(FileExistsError, 'destination', lambda:
                                 self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 4, 'symGen1'))
        with patch('disNonTriSym.trainTest.symGen_trainer.os.rename', side_effect=OSError(errno.EXDEV, 'cross-device')):
            self.assertRaisesMessage(RuntimeError, 'Cannot rename', lambda:
                                     self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 5, 'symGen1'))
        before = {p.name: p.read_bytes() for p in directory.iterdir()}
        with patch.object(self.trainer._optimizer, 'state_dict', side_effect=RuntimeError('serialization failure')):
            self.assertRaisesMessage(RuntimeError, 'serialization failure', lambda:
                                     self.trainer._saveTheBestChkPnt(self.trainer._optimizer, 6, 'symGen1'))
        self.assertEqual(before, {p.name: p.read_bytes() for p in directory.iterdir()})

    def test_intermediate_format_restore_and_missing_history(self):
        self.trainer._curOrbitDim = 2
        self.trainer._optimizer = FixtureOptimizer(FixtureGenerators(2), self.trainer._bk)
        name = 'interm_fixture_gen#2_1'
        self.trainer._makeCheckPoint(name, self.trainer._optimizer)
        directory = Path(self.temp.name) / name
        self.assertEqual(set(p.name for p in directory.iterdir()),
                         {'model.pth', 'optimizer.pth', 'trainer.pth', 'rng.pth', 'bk.pth'})
        self.assertIsNone(self.trainer._discoveryCheckPointFiles(name, 2, False))
        restored = self.makeTrainer()
        restored._lastSavedModel = name
        restored._curOrbitDim = 2
        restored._args.model_isSavedGenUnderTr = True
        restored._initDiscovery()
        self.assertEqual(restored._optimizer.payload, 2)
        self.assertRaisesMessage(RuntimeError, 'missing generator-specific history', lambda:
                                 restored._saveTheBestChkPnt(restored._optimizer, 7, 'symGen2'))
        self.assertTrue(directory.exists())

    def test_failed_preflight_keeps_existing_session_objects(self):
        directory = self.archive(1)
        (directory / 'rng_gen#1.pth').unlink()
        beforeBK, beforeOptimizer = self.trainer._bk, self.trainer._optimizer
        self.assertRaisesMessage(FileNotFoundError, 'rng_gen#1', self.trainer._initDiscovery)
        self.assertIs(self.trainer._bk, beforeBK)
        self.assertIs(self.trainer._optimizer, beforeOptimizer)
        self.assertEqual(self.trainer._curOrbitDim, 1)

    def test_generator_one_intermediate_can_seed_archive(self):
        self.trainer._curOrbitDim = 1
        optimizer = FixtureOptimizer(FixtureGenerators(1), self.trainer._bk)
        name = 'interm_fixture_gen#1_0'
        self.trainer._makeCheckPoint(name, optimizer)
        self.trainer._lastSavedModel = name
        self.trainer._saveTheBestChkPnt(optimizer, 1, 'symGen1')
        self.assertTrue((Path(self.temp.name) / name / 'rng.pth').exists())
        best = Path(self.temp.name) / self.trainer.lastSavedModel
        self.assertTrue((best / 'rng_gen#1.pth').exists())
        self.assertFalse((best / 'rng.pth').exists())

    def test_old_best_format_is_rejected(self):
        name = 'old_best'
        self.trainer._curOrbitDim = 1
        optimizer = FixtureOptimizer(FixtureGenerators(1), self.trainer._bk)
        self.trainer._makeCheckPoint(name, optimizer)
        self.assertRaisesMessage(FileNotFoundError, 'missing marker', lambda:
                                 self.trainer._discoveryCheckPointFiles(name, 1, True))


if __name__ == '__main__':
    unittest.main()

"""Bounded RSP fixtures: no training, scientific datasets or reference grid chain."""
import copy
import io
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from disNonTriSym.config.model_conf import ModelConf
from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.data.base_dataset import BaseDataset
from disNonTriSym.eqn.jet_space import JetSpace
from disNonTriSym.eqn.waveEqn2D import WaveEqn2D
from disNonTriSym.trainTest.exceptions import DiscoveryExhausted
from disNonTriSym.trainTest.kan_dict_analysis import KANDictAnalysis
from disNonTriSym.trainTest.rank_stabilization_preflight import (
    RankStabilizationPreflight, RSPResult,
)
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.trainTest.sym_optim_kan_dict import SymOptimKANDict
from disNonTriSym.trainTest import trainTest_utils as tu


def modelArgs(**overrides):
    args = SimpleNamespace(**vars(ModelConf()), **vars(TrainTestConf()))
    args.model_kanFeatureOrder = 1
    args.model_kanGridSize = 2
    args.dist_worldSize = 1
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def waveAnchors(eqn, count=6):
    """Deterministic varied jets on the shell, limited to a handful of samples."""
    g = torch.Generator().manual_seed(902)
    points = torch.rand(count, eqn.jetSpace.D, generator=g, dtype=torch.double)
    points[:, :3] = points[:, :3] * 0.006 + torch.tensor([0.325, 0.325, 0.251])
    return eqn.projectToShell(points)


def datasetFixture(eqn, count=8, padding=False):
    on = waveAnchors(eqn, count)
    rows = torch.cat([torch.arange(count).unsqueeze(1), on, on + 100], dim=1)
    return BaseDataset(inputSrc=rows, isPadForDistSmplr=padding, worldSize=3 if padding else 1)


def rspFixture(**overrides):
    eqn = WaveEqn2D(isRetrOn=False)
    inputs = dict(eqn=eqn, dataset=datasetFixture(eqn), device=torch.device('cpu'),
                  modelFactory=Mock(side_effect=AssertionError('model should be mocked')),
                  startGridSize=1, numLevels=3, nominalGridSize=2, infNumSamples=4)
    inputs.update(overrides)
    return RankStabilizationPreflight(**inputs)


def optimFixture(eqn, model, anchors):
    optimizer = object.__new__(SymOptimKANDict)
    optimizer._module = model
    optimizer._eqn, optimizer._G = eqn, 1
    optimizer._kanRowChunkSize = 32
    optimizer._kanNullRelTolF, optimizer._kanNullRelTolA = 1e-10, 1e-8
    optimizer._infAnchorData = {'S_anch': anchors}
    optimizer._kanInitOffShellAnchors = anchors[:, :eqn.jetSpace.BSD].clone()
    return optimizer


class ChainAndApplicabilityTests(unittest.TestCase):
    def test_defaults_and_fixed_multiplier(self):
        conf = TrainTestConf()
        rsp = rspFixture(startGridSize=conf.trainTest_rspStartGridSize,
                         numLevels=conf.trainTest_rspNumLevels, nominalGridSize=8)
        self.assertEqual(rsp.gridSizes, (4, 8, 16))
        self.assertFalse(any('rsp' in k.lower() and ('tol' in k.lower() or 'factor' in k.lower())
                             for k in vars(conf)))

    def test_invalid_resolved_values(self):
        for key in ('startGridSize', 'numLevels', 'nominalGridSize', 'infNumSamples'):
            for value in (True, False, '4', None, 1.5, 4.0, 0, -1):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    rspFixture(**{key: value})
        for value in (1, 2):
            with self.assertRaises(ValueError):
                rspFixture(numLevels=value)
        for start, nominal in ((3, 8), (1, 4)):
            with self.assertRaises(ValueError):
                rspFixture(startGridSize=start, nominalGridSize=nominal)

    def test_yaml_values_reach_validation_and_cli_precedence(self):
        from disNonTriSym.config.config_mgr import ConfigMgr
        mgr = ConfigMgr()
        for name in ('trainTest_rspStartGridSize', 'trainTest_rspNumLevels'):
            for value in ('null', 'true', '"4"', '1.5', '0', '-1'):
                with self.subTest(name=name, value=value), tempfile.TemporaryDirectory() as folder:
                    path = Path(folder)/'fixture.yaml'
                    path.write_text(f'trainTestConf:\n  {name}: {value}\n')
                    args = SimpleNamespace(trainTest_rspStartGridSize=4, trainTest_rspNumLevels=3)
                    mgr._doReplaceWithYAML(path,args)
                    with self.assertRaises(ValueError):
                        rspFixture(startGridSize=args.trainTest_rspStartGridSize,
                                   numLevels=args.trainTest_rspNumLevels, nominalGridSize=8)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'fixture.yaml'
                path.write_text(f'trainTestConf:\n  {name}: null\n  trainTest_checkPntRestore: null\n')
                args = SimpleNamespace(**{name: 4, name+'_nonDefault': True,
                                          'trainTest_checkPntRestore': 'preserved'})
                mgr._doReplaceWithYAML(path,args)
                self.assertEqual(getattr(args,name),4)
                self.assertEqual(args.trainTest_checkPntRestore,'preserved')

    def test_constructor_has_no_evaluation_or_rng_effect(self):
        state = tu.captureRngState()
        with patch.object(RankStabilizationPreflight, '_collectAnchors') as collect:
            rsp = rspFixture()
        collect.assert_not_called()
        rsp._modelFactory.assert_not_called()
        assertRngEqual(self, state, tu.captureRngState())



class ModelAndAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.double)
        self.addCleanup(torch.set_default_dtype, self.dtype)
        self.eqn, self.args = WaveEqn2D(isRetrOn=False), modelArgs()
        self.points = waveAnchors(self.eqn)

    def model(self, grid=None, eqn=None):
        return SymGenTrainer.setupSymGenModel(self.args, eqn or self.eqn,
                                             torch.device('cpu'), 1, rank=-1, kanGridSize=grid)

    def test_override_metadata_and_full_dictionary(self):
        before = copy.deepcopy(vars(self.args))
        nominal, explicit, refined = self.model(), self.model(2), self.model(4)
        self.assertEqual(vars(self.args), before)
        self.assertEqual(nominal[0].kanGridSize, 2)
        self.assertTrue(nominal[0].isLinearDE)
        self.assertFalse(nominal[0].isFirstOrderDE)
        for name, tensor in nominal.state_dict().items():
            torch.testing.assert_close(tensor, explicit.state_dict()[name], rtol=0, atol=0)
        for prop in ('kanGridRange', 'kanSplineOrder', 'kanFeatureOrder', 'isLinearDE', 'isFirstOrderDE'):
            self.assertEqual(getattr(nominal[0], prop), getattr(refined[0], prop))
        coeffBefore = nominal[0].flatCoeff().clone()
        matrix = nominal[0].responseMatrix(self.points[:2], evalOrder=0, rowChunkSize=32)
        self.assertEqual(matrix.shape[1], coeffBefore.numel())
        nominal[0].setFlatCoeff(torch.linspace(-0.1, 0.2, coeffBefore.numel()))
        other = nominal[0].responseMatrix(self.points[:2], evalOrder=0, rowChunkSize=32)
        torch.testing.assert_close(matrix, other, rtol=0, atol=0)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in refined[0].parameters()))

    def test_original_equation_metadata_propagates(self):
        eqn = SimpleNamespace(isLinear=False, originalJS=JetSpace(['x','y','t'], 1),
                              jetSpace=self.eqn.jetSpace)
        # The wave calibration covers x,y,t, not a nonlinear x,y,t,u backend.
        # Inspect forwarding without claiming support for that different ansatz.
        with patch('disNonTriSym.model.generators.SymmetryGenerator',
                   return_value=torch.nn.Module()) as constructor:
            self.model(eqn=eqn)
        self.assertFalse(constructor.call_args.kwargs['isLinearDE'])
        self.assertTrue(constructor.call_args.kwargs['isFirstOrderDE'])
        # Even a prolonged current space must derive first-order status from originalJS.
        eqn.isLinear = True
        model = self.model(eqn=eqn)
        self.assertTrue(model[0].isLinearDE)
        self.assertTrue(model[0].isFirstOrderDE)

    def test_shared_analysis_matches_independent_affine_oracle_and_optimizer(self):
        model = self.model()
        analysis = KANDictAnalysis(self.eqn, model[0], self.points, rowChunkSize=32).analyze()
        n = model[0].flatCoeff().numel()
        bf = model[0].responseMatrix(self.points, evalOrder=2, rowChunkSize=32).view(len(self.points), -1, n)
        # Pre-refactor contraction and characteristic formulas, independently assembled.
        lf = torch.stack([self.eqn.jacobian(self.points)[i] @ bf[i]
                          for i in range(len(self.points))]).reshape(-1, n)
        bq = bf[:, 3, :] - (self.points[:, 4:7, None] * bf[:, :3, :]).sum(1)
        torch.testing.assert_close(analysis._kanLF, lf)
        torch.testing.assert_close(analysis._kanBQ, bq)
        _, singular, vh = torch.linalg.svd(lf, full_matrices=True)
        rank = int((singular / singular.max().clamp_min(1e-12) > 1e-10).sum())
        nf = vh[rank:].T
        torch.testing.assert_close(analysis._kanNF @ analysis._kanNF.T, nf @ nf.T)
        # d_u phi for the affine-in-u ansatz is exactly phi(u=1)-phi(u=0).
        base0 = self.points[:, :4].clone(); base0[:, 3] = 0
        base1 = base0.clone(); base1[:, 3] = 1
        b0 = model[0].responseMatrix(base0, evalOrder=0, rowChunkSize=32).view(-1, 4, n)
        b1 = model[0].responseMatrix(base1, evalOrder=0, rowChunkSize=32).view(-1, 4, n)
        cnonadd = torch.cat([b0[:, :3].reshape(-1,n), (b1[:, 3]-b0[:, 3])], dim=0)
        _, sa, va = torch.linalg.svd(cnonadd @ nf, full_matrices=True)
        ra = int((sa / sa.max().clamp_min(1e-12) > 1e-8).sum())
        ni, na = nf @ va[:ra].T, nf @ va[ra:].T
        torch.testing.assert_close(analysis._kanNInt @ analysis._kanNInt.T, ni @ ni.T)
        torch.testing.assert_close(analysis._kanNAdd @ analysis._kanNAdd.T, na @ na.T)
        sq = torch.linalg.svdvals(bq @ ni)
        rq = int((sq / sq.max().clamp_min(1e-12) > 1e-8).sum())
        self.assertEqual(analysis._kanRankQInt, rq)
        self.assertNotEqual(analysis._kanRankA, rq)
        optimizer = optimFixture(self.eqn, model, self.points)
        optimizer._buildRawResponseOperators()
        optimizer._buildNF()
        optimizer._buildAdditiveFreeBasis()
        for name in ('BF', 'LF', 'BQ', 'NF', 'NAdd', 'NInt'):
            torch.testing.assert_close(getattr(optimizer, '_kan'+name), getattr(analysis, '_kan'+name))
        self.assertEqual(optimizer._kanRankQInt, rq)
        self.assertEqual(optimizer._kanRankA, analysis._kanDimNInt)
        self.assertFalse(self.points.requires_grad)
        self.assertIsNone(self.points.grad)

    def test_equation_not_generator_owns_additive_decision(self):
        model = self.model()
        eqn = WaveEqn2D(isRetrOn=False)
        eqn._isLinear = False
        analysis = KANDictAnalysis(eqn, model[0], self.points, rowChunkSize=32).analyze()
        torch.testing.assert_close(analysis._kanNInt, analysis._kanNF)
        self.assertEqual(analysis._kanDimNAdd, 0)

    def test_empty_space_and_discovery_exception_preserved(self):
        model = self.model()
        analysis = KANDictAnalysis(self.eqn, model[0], self.points, rowChunkSize=32)
        n = model[0].flatCoeff().numel()
        analysis._kanLF = torch.eye(n)
        analysis._buildNF()
        analysis._kanBQ = torch.zeros(len(self.points), n)
        analysis._buildAdditiveFreeBasis()
        analysis._buildCharacteristicDiagnostics()
        self.assertEqual(analysis._kanRankQInt, 0)
        self.assertEqual(analysis._kanDimNInt, 0)
        optimizer = optimFixture(self.eqn, model, self.points)
        optimizer._kanLF = torch.eye(n)
        with self.assertRaises(DiscoveryExhausted):
            optimizer._buildNF()

    def test_rank_helpers_strict_floor_and_complete_kernel(self):
        for shape in ((2, 5), (5, 2), (0, 3), (3, 0)):
            matrix = torch.zeros(shape)
            ker, cmp, _, rank = KANDictAnalysis._kernelAndComplement(matrix)
            self.assertEqual(rank, 0)
            self.assertEqual(ker.shape, (shape[1], shape[1]))
            self.assertEqual(cmp.shape, (shape[1], 0))
        _, rank = KANDictAnalysis._responseRank(torch.diag(torch.tensor([1e-14, 1e-20])), 1e-8)
        self.assertEqual(rank, 1)  # 1e-20 / floor(1e-12) == cutoff, strictly excluded
        for tol in (1e-8, 1e-10):
            _, rank = KANDictAnalysis._responseRank(torch.diag(torch.tensor([1.0, tol])), tol)
            self.assertEqual(rank, 1)

    def test_nonfinite_response_rejected(self):
        model = self.model()
        invalid = self.points.clone(); invalid[0,0] = float('nan')
        with patch.object(model[0], 'responseMatrix', return_value=torch.full((len(self.points)*13,
                          model[0].flatCoeff().numel()), float('nan'))):
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                KANDictAnalysis(self.eqn, model[0], invalid).analyze()


def assertRngEqual(test, a, b):
    test.assertEqual(a['python'], b['python'])
    test.assertEqual(a['numpy'][0], b['numpy'][0])
    np.testing.assert_array_equal(a['numpy'][1], b['numpy'][1])
    test.assertEqual(a['numpy'][2:], b['numpy'][2:])
    test.assertTrue(torch.equal(a['torch_cpu'], b['torch_cpu']))
    if a['torch_cuda'] is not None:
        test.assertEqual(len(a['torch_cuda']), len(b['torch_cuda']))
        for x,y in zip(a['torch_cuda'], b['torch_cuda']):
            test.assertTrue(torch.equal(x,y))


class DecisionAndIsolationTests(unittest.TestCase):
    def test_rank_decision_and_warning_only(self):
        rsp = rspFixture()
        for ranks, stabilized, passed in (((3,3,3),True,True), ((0,0,0),True,False),
                                         ((2,3,3),False,False), ((3,3,2),False,False),
                                         ((3,2,3),False,False), ((4,3,2),False,False)):
            diagnostics = [{'rankAtTols': {'QInt': {'1e-8': r, '1e-10': r+1}}} for r in ranks]
            result = rsp._decide(ranks, (), diagnostics)
            self.assertEqual((result.stabilized,result.passed), (stabilized,passed))
            if ranks == (0,0,0):
                self.assertEqual(result.status, 'zero represented geometric rank')
            self.assertIn('Warning', result.reason)

    def test_anchor_single_collection_and_all_rng_restored(self):
        for ranks, failure in (((2,2,2),None), ((0,0,0),None), ((1,2,2),None),
                               ((2,2,2),RuntimeError('injected SVD failure'))):
            with self.subTest(ranks=ranks, failure=failure):
                rsp = rspFixture(dataset=datasetFixture(WaveEqn2D(), padding=True))
                state = tu.captureRngState()
                seen, snapshots = [], []
                def level(grid, anchors):
                    seen.append(anchors)
                    snapshots.append(anchors.clone())
                    self.assertFalse(anchors.requires_grad)
                    self.assertIsNone(anchors.grad)
                    random.random(); np.random.rand(); torch.rand(3)
                    if torch.cuda.is_available():
                        torch.rand(3,device='cuda')
                    if failure:
                        raise failure
                    self.assertTrue(torch.all(anchors[:, :3] < 1))
                    return ranks[len(seen)-1], {'rankAtTols': {}}
                with patch.object(rsp, '_collectAnchors', wraps=rsp._collectAnchors) as collect, \
                        patch.object(rsp, '_analyzeLevel', side_effect=level):
                    result = rsp.run()
                    self.assertIs(rsp.run(), result)
                    collect.assert_called_once()
                assertRngEqual(self, state, tu.captureRngState())
                self.assertTrue(all(a is seen[0] for a in seen))
                for a,b in zip(seen,snapshots):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                self.assertEqual(len(set(result.anchorIds)), 4)
                self.assertTrue(all(i < 8 for i in result.anchorIds))
                if failure:
                    self.assertEqual(result.status,'analysis failed')
                    self.assertIn('SVD',result.reason)
                actual = (random.random(),np.random.rand(),torch.rand(2))
                tu.restoreRngState(state)
                expected = (random.random(),np.random.rand(),torch.rand(2))
                self.assertEqual(actual[:2],expected[:2])
                torch.testing.assert_close(actual[2],expected[2],rtol=0,atol=0)
                tu.restoreRngState(state)

    def test_selection_matches_private_rng_and_does_not_iterate_loader(self):
        rsp = rspFixture()
        normal = DataLoader(rsp._dataset,batch_size=2,shuffle=True)
        sampler = DistributedSampler(rsp._dataset,num_replicas=1,rank=0)
        sampler.set_epoch(7)
        state = tu.captureRngState()
        expectedBatch = next(iter(normal))
        tu.restoreRngState(state)
        with patch.object(rsp,'_analyzeLevel',return_value=(2,{})), \
                patch.object(DataLoader,'__iter__',side_effect=AssertionError('normal loader traversed')):
            result = rsp.run()
        self.assertEqual(sampler.epoch,7)
        torch.testing.assert_close(next(iter(normal)),expectedBatch,rtol=0,atol=0)
        gen = torch.Generator().set_state(state['torch_cpu'].clone())
        self.assertEqual(result.anchorIds,tuple(torch.randperm(8,generator=gen)[:4].tolist()))
        tu.restoreRngState(state)

    def test_insufficient_anchors_constructs_no_models(self):
        rsp = rspFixture(infNumSamples=10)
        state = tu.captureRngState()
        result = rsp.run()
        self.assertEqual(result.status,'analysis failed')
        rsp._modelFactory.assert_not_called()
        assertRngEqual(self,state,tu.captureRngState())

    def test_general_equations_and_representation_flags_do_not_gate_analysis(self):
        class FixtureModel(list):
            pass

        for eqn in (WaveEqn2D(c=2), SimpleNamespace(
                isLinear=False, originalJS=JetSpace(['x','y'], 3),
                jetSpace=JetSpace(['x','y'], 3))):
            with self.subTest(eqn=type(eqn).__name__):
                rsp = rspFixture(eqn=eqn)
                # Deliberately differing convenience flags are diagnostic metadata.
                module = SimpleNamespace(invalidateLastEval=Mock(), isUseKANDict=True, kanGridSize=1,
                    isLinearDE=not eqn.isLinear, isFirstOrderDE=True,
                    kanGridRange=((-1,1),), kanSplineOrder=3, kanFeatureOrder=1)
                model = FixtureModel([module])
                model._kanGridTransfer = SimpleNamespace(
                    domainRange=((-0.5,0.5),), sampleSpacing=(0.1,),
                    calibrationPreset='different_fixture_preset')
                rsp._modelFactory = Mock(return_value=model)
                analysis = Mock(_kanRankQInt=2)
                analysis.analyze.return_value = analysis
                analysis.diagnostics.side_effect = lambda: {'rankAtTols': {}}
                anchors = torch.zeros(2,eqn.jetSpace.D)
                with patch.object(rsp,'_collectAnchors',return_value=(anchors,(0,1))), \
                        patch('disNonTriSym.trainTest.rank_stabilization_preflight.KANDictAnalysis',
                              return_value=analysis) as shared:
                    # Keep the structural grid-size check satisfied at every level.
                    def factory(grid):
                        module.kanGridSize = grid
                        return model
                    rsp._modelFactory.side_effect = factory
                    result = rsp.run()
                self.assertTrue(result.passed)
                self.assertEqual(result.geometricRanks,(2,2,2))
                self.assertEqual(shared.call_count,3)
                self.assertEqual(analysis.analyze.call_count,3)
                for diagnostic in result.diagnostics:
                    self.assertEqual(diagnostic['dictionary']['isLinearDE'],not eqn.isLinear)
                    self.assertTrue(diagnostic['dictionary']['isFirstOrderDE'])

    def test_temporary_real_level_does_not_retain_model(self):
        dtype = torch.get_default_dtype(); torch.set_default_dtype(torch.double)
        self.addCleanup(torch.set_default_dtype,dtype)
        rsp = rspFixture(infNumSamples=2)
        args = modelArgs()
        models = []
        import weakref
        def factory(grid):
            m = SymGenTrainer.setupSymGenModel(args,rsp._eqn,torch.device('cpu'),1,rank=-1,kanGridSize=grid)
            models.append(weakref.ref(m))
            return m
        rsp._modelFactory = factory
        anchors,_ = rsp._collectAnchors(torch.get_rng_state())
        flags = anchors.requires_grad
        rank,diagnostic = rsp._analyzeLevel(1,anchors)  # One tiny level only, never real 4/8/16.
        self.assertGreaterEqual(rank,0)
        self.assertIsNone(models[0]())
        self.assertEqual(anchors.requires_grad,flags)
        self.assertIsNone(anchors.grad)
        self.assertNotIsInstance(diagnostic['rankQInt'],torch.Tensor)


class TrainerLifecycleTests(unittest.TestCase):
    def trainer(self,result=None,resume=None):
        t = object.__new__(SymGenTrainer)
        t._lastSavedModel = resume
        t._rank,t._worldSize = 0,1
        t._logFile,t._eqn = io.StringIO(),WaveEqn2D()
        t._args = SimpleNamespace(model_upToDim=1,model_isSavedGenUnderTr=False)
        t._curOrbitDim,t._eqnRank,t._smplrEpoch = 0,1,9
        t._discoveryStopStatus = None
        t._isFirstOrderODE = False
        t._rsp = Mock()
        t._rsp.run.return_value = result
        t._initDiscovery = Mock(return_value=([],[],0))
        t._discover = Mock(return_value=True)
        t._endDiscovery = Mock()
        return t

    def test_fresh_pass_and_stop_before_discovery(self):
        for ranks in ((3,3,3),(0,0,0),(2,3,3)):
            rsp = rspFixture()
            result = rsp._decide(ranks,(),[{}]*3)
            t = self.trainer(result)
            events = []
            t._rsp.run.side_effect = lambda: (events.append('rsp') or result)
            t._initDiscovery.side_effect = lambda: (events.append('discovery') or ([],[],0))
            t._doTrain()
            self.assertEqual(events,['rsp','discovery'] if result.passed else ['rsp'])
            self.assertEqual(t._smplrEpoch,9)
            if not result.passed:
                t._endDiscovery.assert_not_called()
                t._doFinalizeTraining(0,1)
                self.assertIn('Sequential discovery did not start',t._logFile.getvalue())

    def test_resume_both_boundaries_skip_completely(self):
        for unfinished in (False,True):
            t = self.trainer(resume='existing')
            t._args.model_isSavedGenUnderTr = unfinished
            t._doTrain()
            t._rsp.run.assert_not_called()
            t._initDiscovery.assert_called_once()
            self.assertIn('checkpoint continuation',t._logFile.getvalue())

    def test_analysis_failure_stops_before_discovery(self):
        t = self.trainer(RSPResult((1,2,4),status='analysis failed',reason='structural fixture failure'))
        t._doTrain()
        t._initDiscovery.assert_not_called()

    def test_first_order_ode_stops_before_every_workflow_stage(self):
        for resume in (None, 'existing'):
            t = self.trainer(resume=resume)
            t._isFirstOrderODE = True
            t._setupOptimizer = Mock()
            t._makeCheckPoint = Mock()
            t._saveTheBestChkPnt = Mock()
            with patch('disNonTriSym.trainTest.symGen_trainer.DODQualifier') as dod:
                t._doTrain()
            t._rsp.run.assert_not_called()
            t._initDiscovery.assert_not_called()
            t._setupOptimizer.assert_not_called()
            t._makeCheckPoint.assert_not_called()
            t._saveTheBestChkPnt.assert_not_called()
            t._discover.assert_not_called()
            t._endDiscovery.assert_not_called()
            dod.assert_not_called()
            self.assertFalse(hasattr(t,'_optimizer'))
            self.assertEqual(t._discoveryStopStatus,'framework applicability')
            self.assertIn('First-order ODEs',t._logFile.getvalue())
            t._doFinalizeTraining(0,1)
            self.assertIn('Sequential discovery did not start',t._logFile.getvalue())
            self.assertNotIn('is completed',t._logFile.getvalue())

    def test_original_metadata_determines_first_order_ode_at_construction(self):
        from disNonTriSym.trainTest.trainer import Trainer
        for numInd, order, excluded in ((1,1,True),(1,2,False),(2,1,False),(3,2,False)):
            for hasOriginal in (True,False):
                with self.subTest(numInd=numInd,order=order,hasOriginal=hasOriginal):
                    original = JetSpace(['x','y','t'][:numInd],order)
                    eqn = SimpleNamespace(jetSpace=original,isLinear=False,c=2)
                    if hasOriginal:
                        eqn.originalJS = original
                        # Prolonged current order must not override the original equation order.
                        eqn.jetSpace = JetSpace(original.domainVars,order+1)
                    args = modelArgs(model_savedNumGens=0,trainTest_rspStartGridSize=1,
                                     model_kanCalibrationPreset='different_fixture_preset')
                    dataset = datasetFixture(WaveEqn2D())
                    def baseInit(t,args,device,**kwargs):
                        t._args,t._device,t._rank,t._worldSize = args,device,0,1
                        t._eqn,t._dataLoader = eqn,SimpleNamespace(dataset=dataset)
                        t._lastSavedModel = None
                    with patch.object(Trainer,'__init__',baseInit), \
                            patch.object(SymGenTrainer,'_findEqnRank',return_value=1), \
                            patch('disNonTriSym.trainTest.symGen_trainer.RankStabilizationPreflight',
                                  wraps=RankStabilizationPreflight) as constructor, \
                            patch.object(RankStabilizationPreflight,'run') as run:
                        trainer = SymGenTrainer(args)
                    self.assertEqual(trainer._isFirstOrderODE,excluded)
                    if excluded:
                        constructor.assert_not_called()
                        self.assertIsNone(trainer._rsp)
                    else:
                        constructor.assert_called_once()
                        self.assertIsInstance(trainer._rsp,RankStabilizationPreflight)
                    run.assert_not_called()

    def test_constructor_stores_lightweight_preflight_only_for_fresh(self):
        from disNonTriSym.trainTest.trainer import Trainer
        args = modelArgs(model_savedNumGens=0,trainTest_rspStartGridSize=1)
        eqn = WaveEqn2D()
        dataset = datasetFixture(eqn)
        def baseInit(t,args,device,**kwargs):
            t._args,t._device,t._rank,t._worldSize = args,device,0,1
            t._eqn,t._dataLoader = eqn,SimpleNamespace(dataset=dataset)
            t._lastSavedModel = None if args.model_savedNumGens == 0 else 'saved'
        with patch.object(Trainer,'__init__',baseInit), \
                patch.object(SymGenTrainer,'_findEqnRank',return_value=1), \
                patch.object(RankStabilizationPreflight,'run') as run:
            fresh = SymGenTrainer(args)
            self.assertIsInstance(fresh._rsp,RankStabilizationPreflight)
            self.assertFalse(fresh._rsp._hasRun)
            args.model_savedNumGens = 2
            args.trainTest_rspNumLevels = None  # Resumes do not validate RSP controls.
            resumed = SymGenTrainer(args)
            self.assertIsNone(resumed._rsp)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()

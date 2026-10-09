"""@brief Bounded production fixtures for RSP execution/storage equivalence."""
import gc
import unittest
import weakref
from unittest.mock import patch

import torch
from test_rank_stabilization_preflight import (
    ModelAndAnalysisTests, waveAnchors, rspFixture, assertRngEqual,
)
from disNonTriSym.trainTest.kan_dict_analysis import KANDictAnalysis
from disNonTriSym.trainTest import trainTest_utils as tu


class MemoryScalingTests(unittest.TestCase):
    """@brief Compare operators and subspaces without a scientific grid-chain run."""
    setUp = ModelAndAnalysisTests.setUp
    model = ModelAndAnalysisTests.model

    def test_chunked_operators_and_subspaces(self):
        self.args.model_kanFeatureOrder = 2
        model = self.model(1)
        points = waveAnchors(self.eqn, 5)
        old = KANDictAnalysis(self.eqn, model[0], points, rowChunkSize=32).analyze()
        new = KANDictAnalysis(self.eqn, model[0], points, rowChunkSize=7,
                             anchorChunkSize=2, operatorDevice='cpu').analyze()
        for name in ('BF', 'LF', 'BQ'):
            torch.testing.assert_close(getattr(old, '_kan'+name), getattr(new, '_kan'+name),
                                       rtol=1e-12, atol=1e-12)
        for name in ('NF', 'NAdd', 'NInt'):
            a, b = getattr(old, '_kan'+name), getattr(new, '_kan'+name)
            torch.testing.assert_close(a @ a.T, b @ b.T, rtol=1e-7, atol=1e-8)
        a, b = old._kanBQ @ old._kanNInt, new._kanBQ @ new._kanNInt
        # The response Gram matrix is invariant to rotations of the coefficient basis.
        torch.testing.assert_close(a @ a.T, b @ b.T, rtol=1e-7, atol=1e-8)
        self.assertEqual(old._kanRankQInt, new._kanRankQInt)
        streamed = KANDictAnalysis(self.eqn, model[0], points, rowChunkSize=7,
            anchorChunkSize=2, retainBF=False, operatorDevice='cpu').analyze()
        self.assertIsNone(streamed._kanBF)
        self.assertEqual(streamed.diagnostics()['shapes']['BF'], old._kanBF.shape)
        torch.testing.assert_close(old._kanLF, streamed._kanLF, rtol=1e-12, atol=1e-12)

    def test_nested_vjp_allocation_shape(self):
        """@brief Expose physical derivative batches beneath vmap on a tiny fixture."""
        from torch.utils._python_dispatch import TorchDispatchMode
        self.args.model_kanFeatureOrder = 2
        model = self.model(2)
        shapes = set()
        class Trace(TorchDispatchMode):
            def __torch_dispatch__(obj, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if str(func) == 'aten.zeros.default':
                    shapes.add(tuple(out.shape))
                return out
        with Trace():
            model[0].responseMatrix(self.points[:3], evalOrder=2, rowChunkSize=4)
        # K=2+3, three pair blocks and a three-direction derivative batch.
        self.assertIn((4, 3, 3, 3*5**2), shapes)

    def test_anchor_and_row_boundaries(self):
        model = self.model(1)
        for count in (1, 2, 3, 4, 5):
            points = waveAnchors(self.eqn, count)
            old = KANDictAnalysis(self.eqn, model[0], points, rowChunkSize=32)
            old._buildRawResponseOperators()
            for rows in (1, 13, 14):
                with self.subTest(count=count, rows=rows):
                    new = KANDictAnalysis(self.eqn, model[0], points,
                                          rowChunkSize=rows, anchorChunkSize=2)
                    seen = []
                    block = new._responseOperatorBlock
                    def record(local):
                        seen.append(local.detach().clone())
                        return block(local)
                    with patch.object(new, '_responseOperatorBlock', side_effect=record):
                        new._buildRawResponseOperators()
                    torch.testing.assert_close(torch.cat(seen), points, rtol=0, atol=0)
                    self.assertTrue(all(len(x) <= 2 for x in seen))
                    for name in ('BF', 'LF', 'BQ'):
                        torch.testing.assert_close(getattr(old, '_kan'+name),
                            getattr(new, '_kan'+name), rtol=1e-12, atol=1e-12)
                    self.assertFalse(points.requires_grad)
                    self.assertIsNone(points.grad)

    def test_production_streaming_at_anchor_boundaries(self):
        model = self.model(1)
        for count in (1, 2, 3, 4, 5):
            points = waveAnchors(self.eqn,count)
            retained = KANDictAnalysis(self.eqn,model[0],points,
                anchorChunkSize=2,rowChunkSize=32,operatorDevice='cpu')
            streamed = KANDictAnalysis(self.eqn,model[0],points,
                anchorChunkSize=2,rowChunkSize=32,operatorDevice='cpu',retainBF=False)
            retained._buildRawResponseOperators()
            streamed._buildRawResponseOperators()
            self.assertIsNone(streamed._kanBF)
            self.assertEqual(retained._kanBFShape,streamed._kanBFShape)
            for name in ('LF','BQ'):
                torch.testing.assert_close(getattr(retained,'_kan'+name),
                    getattr(streamed,'_kan'+name),rtol=0,atol=0)

    def test_first_block_allocates_once_and_preserves_fast_path(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        for count in (1, 2, 3, 4, 5):
            for retain in (True, False):
                with self.subTest(count=count, retain=retain):
                    anchors = torch.arange(count, dtype=torch.double).reshape(-1,1)
                    module = SimpleNamespace(invalidateLastEval=Mock())
                    analysis = KANDictAnalysis(self.eqn, module, anchors,
                        anchorChunkSize=2, retainBF=retain, operatorDevice='cpu')
                    blocks, seen = [], []
                    def block(local):
                        seen.append(local.clone())
                        # Explicit anchor-major rows and coefficient columns.
                        bf = (local[:,None,:]*10 + torch.arange(6).reshape(1,3,2)).reshape(-1,2)
                        lf, bq = local.expand(-1,2).clone(), local.expand(-1,2).clone()+100
                        blocks.append((bf,lf,bq))
                        return bf,lf,bq
                    with patch.object(analysis, '_responseOperatorBlock', side_effect=block), \
                            patch('torch.empty', wraps=torch.empty) as allocate:
                        analysis._buildRawResponseOperators()
                    self.assertEqual(allocate.call_count,0 if count<=2 else 2+int(retain))
                    self.assertEqual(analysis._kanBFShape,(3*count,2))
                    torch.testing.assert_close(torch.cat(seen),anchors,rtol=0,atol=0)
                    for idx,name in ((1,'LF'),(2,'BQ')):
                        torch.testing.assert_close(getattr(analysis,'_kan'+name),
                            torch.cat([b[idx] for b in blocks]),rtol=0,atol=0)
                    if retain:
                        torch.testing.assert_close(analysis._kanBF,
                            torch.cat([b[0] for b in blocks]),rtol=0,atol=0)
                    else:
                        self.assertIsNone(analysis._kanBF)
                    if count<=2:
                        self.assertIs(analysis._kanLF,blocks[0][1])
                        self.assertIs(analysis._kanBQ,blocks[0][2])
                        if retain:
                            self.assertIs(analysis._kanBF,blocks[0][0])

    def test_empty_anchors_fail_before_response_construction(self):
        model = self.model(1)
        for chunk in (None,2):
            analysis = KANDictAnalysis(self.eqn,model[0],self.points[:0],anchorChunkSize=chunk)
            with patch.object(analysis,'_responseOperatorBlock') as block:
                with self.assertRaisesRegex(ValueError,'at least one anchor'):
                    analysis._buildRawResponseOperators()
                block.assert_not_called()

    def test_rng_and_level_lifetime(self):
        import disNonTriSym.trainTest.rank_stabilization_preflight as rspmod
        refs, seen = [], []
        def factory(grid):
            gc.collect()
            self.assertTrue(all(r() is None for r in refs))
            model = self.model(1)  # bounded dictionary; structural requested grid metadata
            model[0]._kanGridSize = grid
            refs.append(weakref.ref(model))
            return model
        class TrackedAnalysis(KANDictAnalysis):
            def __init__(obj, *args, **kwargs):
                super().__init__(*args, **kwargs)
                refs.append(weakref.ref(obj))
            def _responseOperatorBlock(obj, local):
                seen.append(local.detach().clone())
                return super()._responseOperatorBlock(local)
        state = tu.captureRngState()
        rsp = rspFixture(modelFactory=factory)
        with patch.object(rspmod, 'RSP_ANCHOR_CHUNK_SIZE', 2), \
                patch.object(rspmod, 'KANDictAnalysis', TrackedAnalysis):
            result = rsp.run()
        self.assertNotEqual(result.status, 'analysis failed', result.reason)
        assertRngEqual(self, state, tu.captureRngState())
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.assertEqual(len(seen), 6)
        for offset in (2, 4):
            torch.testing.assert_close(torch.cat(seen[:2]), torch.cat(seen[offset:offset+2]),
                                       rtol=0, atol=0)
        second = rspFixture(modelFactory=factory)
        with patch.object(rspmod, 'RSP_ANCHOR_CHUNK_SIZE', 3), \
                patch.object(rspmod, 'KANDictAnalysis', TrackedAnalysis):
            secondResult = second.run()
        self.assertEqual(result.anchorIds, secondResult.anchorIds)
        torch.testing.assert_close(torch.cat(seen[:2]), torch.cat(seen[6:8]), rtol=0, atol=0)
        assertRngEqual(self, state, tu.captureRngState())
        fail = rspFixture(modelFactory=lambda grid: self.model(1))
        original = KANDictAnalysis._responseOperatorBlock
        calls = []
        def injected(obj, local):
            calls.append(1)
            if len(calls) == 2:
                torch.rand(1)
                raise RuntimeError('injected later chunk failure')
            return original(obj, local)
        with patch.object(rspmod, 'RSP_ANCHOR_CHUNK_SIZE', 2), \
                patch.object(KANDictAnalysis, '_responseOperatorBlock', injected):
            failed = fail.run()
        self.assertEqual(failed.status, 'analysis failed')
        self.assertIn('injected later chunk', failed.reason)
        assertRngEqual(self, state, tu.captureRngState())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_peak_reduction(self):
        """@brief Compare bounded autograd peaks; no large GPU or reference run required."""
        self.args.model_kanFeatureOrder = 2
        model = self.model(2).to('cuda')
        points = waveAnchors(self.eqn, 16).to('cuda')
        peaks = []
        for anchors, rows in ((None, 32), (2, 4)):
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            analysis = KANDictAnalysis(self.eqn, model[0], points,
                rowChunkSize=rows, anchorChunkSize=anchors, retainBF=False, operatorDevice='cpu')
            analysis._buildRawResponseOperators()
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated()-baseline)
            del analysis
        self.assertLess(peaks[1], peaks[0])


# Avoid discovering the imported fixture TestCase twice.
del ModelAndAnalysisTests

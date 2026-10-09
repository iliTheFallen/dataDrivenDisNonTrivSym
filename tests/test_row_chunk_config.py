"""@brief Independent workflow VJP-row controls on bounded production fixtures."""
import inspect
import unittest
from unittest.mock import patch
import torch
from test_rank_stabilization_preflight import modelArgs, rspFixture, waveAnchors, optimFixture
from disNonTriSym.eqn.waveEqn2D import WaveEqn2D
from disNonTriSym.trainTest.symGen_trainer import SymGenTrainer
from disNonTriSym.trainTest.sym_optim_kan_dict import SymOptimKANDict
from disNonTriSym.trainTest.kan_dict_analysis import KANDictAnalysis
from disNonTriSym.trainTest.rank_stabilization_preflight import RSP_ANCHOR_CHUNK_SIZE


class RowChunkConfigTests(unittest.TestCase):
    def test_validation_and_defaults(self):
        self.assertEqual(inspect.signature(SymOptimKANDict).parameters['rowChunkSize'].default,512)
        self.assertEqual(rspFixture()._rowChunkSize,128)
        for value in (0,-1,True,False,1.5,4.0,'32',None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    rspFixture(rowChunkSize=value)
                with self.assertRaisesRegex(ValueError,'trainTest_kanRowChunkSize'):
                    SymOptimKANDict(None,None,1,1,rowChunkSize=value)

    def test_trainer_forwarding_is_independent(self):
        from disNonTriSym.trainTest.trainer import Trainer
        from types import SimpleNamespace
        from test_rank_stabilization_preflight import datasetFixture
        eqn=WaveEqn2D()
        args=modelArgs(trainTest_rspStartGridSize=1,trainTest_kanRowChunkSize=17,
                       trainTest_rspRowChunkSize=64)
        def baseInit(t,args,device,**kw):
            t._args,t._device,t._rank,t._worldSize=args,device,-1,1
            t._eqn,t._dataLoader=eqn,SimpleNamespace(dataset=datasetFixture(eqn))
            t._lastSavedModel,t._valNumBatches,t._bk=None,1,None
        with patch.object(Trainer,'__init__',baseInit), \
                patch.object(SymGenTrainer,'_findEqnRank',return_value=1):
            trainer=SymGenTrainer(args)
        self.assertEqual(trainer._rsp._rowChunkSize,64)
        with patch('disNonTriSym.trainTest.symGen_trainer.SymOptimKANDict') as constructor:
            trainer._setupOptimizer(None,None,1,1,1)
            self.assertEqual(constructor.call_args.kwargs['rowChunkSize'],17)
            args.trainTest_rspRowChunkSize=32
            trainer._setupOptimizer(None,None,1,1,1)
            self.assertEqual(constructor.call_args.kwargs['rowChunkSize'],17)
            args.trainTest_kanRowChunkSize=512
            trainer._setupOptimizer(None,None,1,1,1)
            self.assertEqual(constructor.call_args.kwargs['rowChunkSize'],512)
        self.assertEqual(trainer._rsp._rowChunkSize,64)

    def test_rsp_rows_operators_device_and_anchor_policy(self):
        dtype=torch.get_default_dtype()
        torch.set_default_dtype(torch.double)
        self.addCleanup(torch.set_default_dtype,dtype)
        eqn=WaveEqn2D(isRetrOn=False)
        args=modelArgs(model_kanFeatureOrder=2)
        points=waveAnchors(eqn,3)
        reference=None
        defaultRows=modelArgs().trainTest_kanRowChunkSize
        self.assertEqual(defaultRows,512)
        for rows in (32,64,128):
            rsp=rspFixture(rowChunkSize=rows)
            model=SymGenTrainer.setupSymGenModel(args,eqn,torch.device('cpu'),1,rank=-1,kanGridSize=1)
            rsp._modelFactory=lambda grid:model
            with patch('disNonTriSym.trainTest.rank_stabilization_preflight.KANDictAnalysis',
                       wraps=KANDictAnalysis) as helper:
                rank,diagnostic=rsp._analyzeLevel(1,points)
            self.assertEqual(helper.call_args.kwargs['rowChunkSize'],rows)
            self.assertEqual(helper.call_args.kwargs['anchorChunkSize'],RSP_ANCHOR_CHUNK_SIZE)
            self.assertEqual(helper.call_args.kwargs['operatorDevice'],'cpu')
            self.assertEqual(next(model.parameters()).device.type,'cpu')
            optimizer=optimFixture(eqn,model,points)
            optimizer._kanRowChunkSize=defaultRows
            self.assertEqual(optimizer._operatorAnalysis()._kanRowChunkSize,512)
            with patch.object(model[0], 'responseMatrix', wraps=model[0].responseMatrix) as response:
                optimizer._buildRawResponseOperators()
            self.assertEqual(response.call_args.kwargs['rowChunkSize'],512)
            self.assertEqual(diagnostic['execution']['rowChunkSize'],rows)
            analysis=KANDictAnalysis(eqn,model[0],points,rowChunkSize=rows,
                anchorChunkSize=RSP_ANCHOR_CHUNK_SIZE,retainBF=False,operatorDevice='cpu').analyze()
            torch.testing.assert_close(analysis._kanLF,optimizer._kanLF,rtol=1e-12,atol=1e-12)
            self.assertEqual(analysis._kanLF.device.type,'cpu')
            self.assertEqual(analysis._kanNInt.device.type,'cpu')
            if reference is not None:
                torch.testing.assert_close(analysis._kanLF,reference._kanLF,rtol=1e-12,atol=1e-12)
                torch.testing.assert_close(analysis._kanBQ,reference._kanBQ,rtol=1e-12,atol=1e-12)
                self.assertEqual(rank,reference._kanRankQInt)
            reference=analysis

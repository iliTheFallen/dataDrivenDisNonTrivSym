"""@brief Scalar KANDict step diagnostics with unchanged per-sample statistics."""
from collections import OrderedDict
from types import SimpleNamespace
import math
import unittest
from unittest.mock import Mock, patch
import torch
from disNonTriSym.eqn import eqn_utils as eu
from disNonTriSym.trainTest.optimizer import Optimizer, OptimMode, OptimModeDict
from disNonTriSym.trainTest.symmetry_optimizer import (
    SymmetryOptimizer, J_INF_SYM, J_LIN_IND, C_NON_CNST, C_ANTI_SLTN,
)
from disNonTriSym.trainTest.cust_symGen_optim import CustSymGenOptimizer


class ScalarDiagnosticTests(unittest.TestCase):
    def fixture(self, epoch):
        obj=object.__new__(SymmetryOptimizer)
        obj._eqn=SimpleNamespace(jetSpace=SimpleNamespace(BSD=4))
        obj._jacGen=torch.arange(4*100*6,dtype=torch.double).reshape(4,100,6)/10000
        obj._optimMode=OptimMode.TRAINING
        obj._epoch,obj._warmup,obj._tauF=epoch,2,80
        obj._gFloor=torch.zeros(3,4,dtype=torch.double)
        obj._rowConc=torch.zeros(3,dtype=torch.double)
        obj._colConc=torch.zeros(3,dtype=torch.double)
        return obj

    def test_mean_and_all_side_effects(self):
        for epoch in (0,20):
            obj=self.fixture(epoch)
            j=obj._jacGen[...,:4]
            jb=j.permute(1,0,2)
            floor=1e-3 if epoch<=2 else 1e-3*math.exp(-(epoch-2)/80)
            expected=eu.softConstraint(-torch.linalg.matrix_norm(jb,ord='fro',dim=(1,2)),
                                       margin=-floor,sharpness=50.0)
            with patch('disNonTriSym.trainTest.symmetry_optimizer.eu.softConstraint',
                       wraps=eu.softConstraint) as soft:
                scalar=obj._nonCnstCnstr()
            self.assertEqual(scalar.ndim,0)
            self.assertEqual(soft.call_args.args[0].shape,(100,))
            torch.testing.assert_close(scalar,expected.mean(),rtol=0,atol=0)
            idx=OptimModeDict[obj.optimMode.name]
            torch.testing.assert_close(obj._gFloor[idx],j.norm(p=2,dim=-1).mean(dim=1))
            for dims,actual in (((0,2),obj._rowConc[idx]),((0,1),obj._colConc[idx])):
                energy=jb.pow(2).sum(dim=dims)
                probability=(energy+1e-12)/(energy.sum()+4e-12)
                torch.testing.assert_close(actual,probability.pow(2).sum())

    def test_production_mixture_uses_generic_assembly_and_stats(self):
        obj=self.fixture(20)
        obj._device=torch.device('cpu')
        obj._activeSamples=torch.zeros(100,4)
        obj._initStep=Mock()
        obj._endStep=Mock()
        obj._stackFinalResult=Mock(return_value=([],[]))
        obj._costFuncs=OrderedDict()
        obj._constraints=OrderedDict()
        obj._isSimpleBenchmarkOn=False
        obj._doBookKeeping=Mock()
        obj.isCCActive=Mock(return_value=True)
        obj._stepDiags=OrderedDict([(J_INF_SYM,lambda *_:torch.tensor(2.)),
            (J_LIN_IND,lambda *_:None),(C_NON_CNST,obj._nonCnstCnstr),
            (C_ANTI_SLTN,lambda *_:None)])
        Optimizer.__call__(obj,torch.zeros(100,5))
        self.assertTrue(all(x.ndim==0 for x in obj._lastDiagList))
        self.assertEqual(torch.stack(obj._lastDiagList).shape,(4,))
        obj._getDetachedLastCCs=Mock(return_value=([torch.tensor(0.)],[]))
        obj._optimGroups=OrderedDict([('fixture',[])])
        obj.isOptimGrpActive=Mock(return_value=True)
        obj.getOptimGrpCCIdxList=Mock(return_value=[])
        obj.getOptimGrpStepDiagIdxList=Mock(return_value=list(range(4)))
        obj._numStepDiags=4
        obj._stepDiagsCosts=torch.zeros(12)
        obj._stepDiagsNumSteps=torch.zeros(12)
        Optimizer._updateOptimStats(obj)
        start=OptimModeDict[obj.optimMode.name]*4
        torch.testing.assert_close(obj._stepDiagsNumSteps[start:start+4],torch.tensor([1.,0.,1.,0.]))
        # Custom generators continue to inherit the same generic assembly/statistics.
        self.assertIs(CustSymGenOptimizer.__call__,Optimizer.__call__)
        self.assertIs(CustSymGenOptimizer._updateOptimStats,Optimizer._updateOptimStats)

    def test_custom_generator_diagnostics_remain_scalar(self):
        obj=object.__new__(CustSymGenOptimizer)
        obj._approx=torch.tensor([1.,2.,3.])
        obj._target=torch.tensor([2.,3.,4.])
        obj._residual=obj._approx-obj._target
        obj._eps=1e-12
        values=[obj._relRMSDiag(),obj._cosSimDiag(),obj._absRMSDiag(),
                obj._targetRMSDiag(),obj._approxRMSDiag()]
        self.assertTrue(all(value.ndim==0 for value in values))
        torch.testing.assert_close(values[0],torch.sqrt(obj._residual.square().mean()) /
                                  torch.sqrt(obj._target.square().mean()))
        torch.testing.assert_close(values[1],torch.dot(obj._approx,obj._target) /
                                  (obj._approx.norm()*obj._target.norm()))
        self.assertEqual(torch.stack(values).shape,(5,))

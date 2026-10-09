"""
@file rank_stabilization_preflight.py
@brief Fresh-run gate for represented Q-response rank under fixed grid refinement.
@note Finite sampled stabilization is not a completeness or integrability proof.
"""
from dataclasses import dataclass, field
import hashlib

import torch

from disNonTriSym.config.trainTest_conf import TrainTestConf
from disNonTriSym.data import data_utils as du
from disNonTriSym.trainTest.kan_dict_analysis import (
    KANDictAnalysis, 
    KAN_NULL_REL_TOL_F, 
    KAN_NULL_REL_TOL_A
)
from disNonTriSym.trainTest import trainTest_utils as tu


# Internal sample/storage policy; VJP row chunks are configured independently.
RSP_ANCHOR_CHUNK_SIZE = 64


@dataclass
class RSPResult:
    """
    @brief Compact preflight result without models, tensors or coefficient bases.
    """
    gridSizes: tuple
    geometricRanks: tuple = ()
    stabilized: bool = False
    passed: bool = False
    status: str = "not run"
    reason: str = ""
    anchorIds: tuple = ()
    diagnostics: tuple = ()
    policy: dict = field(default_factory=lambda: {
        "determiningRelTol": KAN_NULL_REL_TOL_F,
        "additiveRelTol": KAN_NULL_REL_TOL_A,
        "qRelTol": KAN_NULL_REL_TOL_A,
        "denominatorFloor": 1e-12, 
        "comparison": ">",
        "rowChunkSize": TrainTestConf.trainTest_rspRowChunkSize,
        "anchorChunkSize": RSP_ANCHOR_CHUNK_SIZE,
        "operatorDevice": "cpu", 
        "retainBF": False
    })

    def logSummary(self):
        """
        @return Concise status, ranks and anchor identity for the existing log.
        """
        identity = hashlib.sha256(repr(self.anchorIds).encode()).hexdigest()[:16]
        return (
            f"RSP {self.status}: grids={self.gridSizes}, geometricRanks={self.geometricRanks}, "
            f"stabilized={self.stabilized}, passed={self.passed}; {self.reason}; "
            f"anchors={len(self.anchorIds)}, anchorIdHash={identity}; policy={self.policy}"
        )


class RankStabilizationPreflight(object):
    """
    @brief Analyze one untrained real generator per grid, before discovery.
    @note Only grid size changes. run() restores all existing global RNG states.
    """

    def __init__(
        self, 
        eqn, 
        dataset, 
        device, 
        modelFactory, 
        startGridSize=4, 
        numLevels=3, 
        nominalGridSize=8, 
        infNumSamples=2000,
        rowChunkSize=TrainTestConf.trainTest_rspRowChunkSize
    ):
        """
        @brief Store inputs and validate the chain without sampling/evaluation.
        @param eqn Authoritative equation instance.
        @param dataset Already filtered training dataset; no loader is traversed.
        @param device Production response device; dtype follows dataset/model policy.
        @param modelFactory Callable(gridSize) returning one real temporary Generators.
        @param startGridSize Positive integer core interval count.
        @param numLevels Integer at least three; refinement factor is always two.
        @param nominalGridSize Must appear in the chain with a strictly finer level.
        @param infNumSamples Positive integer number of fixed determining/Q anchors.
        @param rowChunkSize Positive configured VJP/response-row batch size, not sample count.
        """
        for name, value in (
            ("trainTest_rspStartGridSize", startGridSize),
            ("trainTest_rspNumLevels", numLevels), 
            ("model_kanGridSize", nominalGridSize), 
            ("trainTest_infAnchorSamples", infNumSamples),
            ("trainTest_rspRowChunkSize", rowChunkSize)
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer (not a boolean/string/float/null).")
        if numLevels < 3:
            raise ValueError("trainTest_rspNumLevels must be at least 3.")
        self.gridSizes = tuple(startGridSize * 2**i for i in range(numLevels))
        if nominalGridSize not in self.gridSizes:
            raise ValueError("model_kanGridSize must occur in the RSP chain.")
        if self.gridSizes[-1] <= nominalGridSize:
            raise ValueError("RSP requires a grid strictly finer than model_kanGridSize.")

        self._eqn     = eqn
        self._dataset = dataset
        self._device  = device

        self._modelFactory  = modelFactory
        self._infNumSamples = infNumSamples
        self._rowChunkSize = rowChunkSize
        self._hasRun        = False
        self.result         = None

    def _collectAnchors(self, cpuRngState):
        """
        @return (fixed detached on-shell jets, selected dataset row IDs).
        @note One private permutation; normal sampler/loader and global RNG untouched.
        """
        size = self._dataset.origDataSize
        if self._infNumSamples > size:
            raise ValueError(f"RSP needs {self._infNumSamples} real anchors; dataset has {size}.")
        generator = torch.Generator(device="cpu")
        generator.set_state(cpuRngState.clone())
        rows = torch.randperm(size, generator=generator)[:self._infNumSamples].tolist()
        anchors, ids = [], []
        for start in range(0, len(rows), 128):
            batch = torch.stack([self._dataset[i] for i in rows[start:start+128]])
            ids.extend(int(i) for i in batch[:, 0].tolist())
            points, _ = du.splitIntoOrig_Pert(
                du.undoIdxDimension(batch), 
                self._eqn.jetSpace.D, 
                hasIdxDim=False
            )
            anchors.append(points)
        fixed = torch.cat(anchors, dim=0).detach().clone().to(self._device)
        if not torch.isfinite(fixed).all():
            raise ValueError("RSP on-shell anchors contain nonfinite values.")
        return fixed, tuple(ids)

    @staticmethod
    def _memorySnapshot(gridSize, phase, device):
        """@return CUDA allocator scalars at phase boundaries; None on CPU.
        @note Reports allocated/reserved/peak bytes without per-chunk log traffic.
        """
        if device.type != "cuda":
            return None
        snapshot = {
            "phase": phase,
            "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device),
            "peakAllocated": torch.cuda.max_memory_allocated(device),
        }
        print(f"RSP grid {gridSize} CUDA {phase}: "
              f"allocated={snapshot['allocated']/2**30:.3f} GiB, "
              f"reserved={snapshot['reserved']/2**30:.3f} GiB, "
              f"peak={snapshot['peakAllocated']/2**30:.3f} GiB", flush=True)
        return snapshot

    def _analyzeLevel(self, gridSize, anchors):
        """
        @return (geometric rank, compact diagnostics); release temporary model.
        @note Autograd remains enabled; no optimizer, initialization or discovery.
        """
        device = torch.device(self._device)
        memory = []
        def phase(name):
            snapshot = self._memorySnapshot(gridSize, name, device)
            if snapshot is not None:
                memory.append(snapshot)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        phase("before")
        model = module = analysis = transfer = None
        try:
            model = self._modelFactory(gridSize)
            if len(model) != 1 or not model[0].isUseKANDict:
                raise ValueError("RSP requires one real production KANDict generator.")
            module = model[0]
            if module.kanGridSize != gridSize:
                raise ValueError("Temporary model does not use the requested RSP grid size.")
            analysis = KANDictAnalysis(
                self._eqn, 
                module, 
                anchors,
                rowChunkSize=self._rowChunkSize,
                anchorChunkSize=RSP_ANCHOR_CHUNK_SIZE,
                retainBF=False, 
                operatorDevice="cpu"
            )
            analysis.analyze(phaseCallback=phase)
            diagnostics           = analysis.diagnostics()
            diagnostics["dtype"]  = str(anchors.dtype)
            diagnostics["device"] = str(anchors.device)
            transfer              = model._kanGridTransfer
            diagnostics["dictionary"] = {
                "domain": transfer.domainRange, 
                "spacing": transfer.sampleSpacing,
                "gridRange": module.kanGridRange, 
                "gridSize": module.kanGridSize,
                "splineOrder": module.kanSplineOrder, 
                "featureOrder": module.kanFeatureOrder,
                "isLinearDE": module.isLinearDE, 
                "isFirstOrderDE": module.isFirstOrderDE
            }
            diagnostics["execution"] = {
                "anchorChunkSize": RSP_ANCHOR_CHUNK_SIZE,
                "rowChunkSize": self._rowChunkSize,
                "retainBF": False, "operatorDevice": "cpu",
            }
            if device.type == "cuda":
                diagnostics["cudaMemory"] = memory
            return analysis._kanRankQInt, diagnostics
        finally:
            # The analysis owns dense bases/operators and also references the module.
            # Drop ALL owners before the next level, not just the container reference.
            if module is not None:
                module.invalidateLastEval()
            analysis = module = transfer = model = None
            phase("cleanup")

    def _decide(self, ranks, ids, diagnostics):
        """@return All-level primary plateau decision; alternate cutoffs only warn."""
        stabilized = len(ranks) == len(self.gridSizes) and len(set(ranks)) == 1
        passed     = stabilized and ranks[0] > 0
        status     = (
            "passed" if passed else "zero represented geometric rank" 
            if stabilized else "represented geometric rank not stabilized"
        )
        reason = (
            "All primary geometric ranks agree." if stabilized 
            else "Primary geometric ranks disagree across the refinement chain."
        )
        if stabilized and not passed:
            reason += " No represented geometric direction is available for discovery."
        if any(
            any(value != rank 
                for key, value in diag.get("rankAtTols", {}).get("QInt", {}).items() 
                if key in ("1e-10", "1e-12")
            ) for rank, diag in zip(ranks, diagnostics)
        ):
            reason += " Warning: Q response rank is sensitive to finer diagnostic cutoffs; primary gate unchanged."
        return RSPResult(
            self.gridSizes, 
            tuple(ranks), 
            stabilized, 
            passed, 
            status, 
            reason, 
            tuple(ids), 
            tuple(diagnostics)
        )

    def run(self):
        """
        @return Cached compact result; execute at most once per object.
        @note Restores Python/NumPy/CPU/all-CUDA RNG in finally, including failures.
        Analysis exceptions become explicit failure results, never discovery exhaustion.
        """
        if self._hasRun:
            return self.result
        state = tu.captureRngState()
        ranks, diagnostics, ids = [], [], ()
        try:
            anchors, ids = self._collectAnchors(state["torch_cpu"])
            for gridSize in self.gridSizes:
                rank, diagnostic = self._analyzeLevel(gridSize, anchors)
                ranks.append(rank)
                diagnostics.append(diagnostic)
            self.result = self._decide(ranks, ids, diagnostics)
        except Exception as exc:
            self.result = RSPResult(
                self.gridSizes, 
                tuple(ranks), 
                status="analysis failed",
                reason=f"{type(exc).__name__}: {exc}", 
                anchorIds=ids,
                diagnostics=tuple(diagnostics)
            )
        finally:
            tu.restoreRngState(state)
        self.result.policy["rowChunkSize"] = self._rowChunkSize
        self._hasRun = True
        return self.result

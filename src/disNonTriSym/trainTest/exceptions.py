
class DiscoveryStop(RuntimeError):
    """Base class for the two distinct sequential-discovery stop outcomes."""


class DiscoveryExhausted(DiscoveryStop):
    """
    Clean exhaustion: zero novelty dimension or no visible realized direction
    within the prescribed initialization budget.
    """
    pass


class DiscoveryRecoveryFailure(DiscoveryStop):
    """A visible represented direction remains, but recovery did not succeed."""

    def __init__(self, genIdx: int, reason: str):
        self.genIdx = genIdx
        self.reason = reason
        super().__init__(f"Recovery failure for generator #{genIdx}: {reason}")

class KANDictAllowedSubspaceExhausted(DiscoveryExhausted):
    """
    Raised when the allowed KANDict coefficient subspace Im(T) has no detectable
    visible response under the normalization/visibility map B_norm.
    """

    def __init__(
        self,
        genIdx: int,
        dimT: int,
        bestVisibleRMS: float,
        visibleTol: float,
        message: str=None,
    ):
        if message is None:
            message = (
                "No visible KANDict coefficient direction remains inside Im(T). "
                f"genIdx={genIdx}, dimT={dimT}, "
                f"bestVisibleRMS={bestVisibleRMS:.4e}, visibleTol={visibleTol:.4e}. "
                "The numerically resolvable represented directions are exhausted."
            )

        super().__init__(message)

        self.genIdx         = genIdx
        self.dimT           = dimT
        self.bestVisibleRMS = bestVisibleRMS
        self.visibleTol     = visibleTol

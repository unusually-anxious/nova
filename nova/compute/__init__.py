"""Linux Compute Backend layer (v1.2 Phase 1).

Execution + containment only.  Policy/approvals/budgets live in NOVA Core;
model inference lives in nova.core.inference_backend.  The three layers
are independently configurable and replaceable (blueprint section 3).
"""
from nova.compute.types import (  # noqa: F401
    PROTOCOL_NAME, PROTOCOL_VERSION, TOOL_CATALOG_VERSION,
    ApprovalRecord, BackendKind, Capabilities, ComputeError, CostEstimate,
    IsolationTier, LifecycleState,
)

__all__ = [
    "PROTOCOL_NAME", "PROTOCOL_VERSION", "TOOL_CATALOG_VERSION",
    "ApprovalRecord", "BackendKind", "Capabilities", "ComputeError",
    "CostEstimate", "IsolationTier", "LifecycleState",
]

"""Multi-agent specifications, verifiable arbitration, and coordination."""

from .arbiter import VerifiableArbiter
from .coordinator import MultiAgentCoordinator
from .spec import (
    AgentProposal,
    AgentSpec,
    ArbiterVerdict,
    CoordinationReport,
)

__all__ = [
    "AgentProposal",
    "AgentSpec",
    "ArbiterVerdict",
    "CoordinationReport",
    "MultiAgentCoordinator",
    "VerifiableArbiter",
]

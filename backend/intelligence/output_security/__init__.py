"""
backend.intelligence.output_security
=====================================
Phase 6A – Output Security Layer for AISecOps.

Public API::

    from backend.intelligence.output_security import (
        OutputSecurityEngine,
        OutputSecurityResult,
        OutputPolicyConfig,
        process_output,
        get_output_engine,
    )
"""
from .validator import OutputValidator, ValidationResult
from .sanitizer import OutputSanitizer, SanitizedResult
from .tool_guard import ToolGuard, ToolGuardResult
from .policy_engine import (
    OutputPolicyEngine,
    OutputPolicyConfig,
    PolicyDecision,
    VERDICT_ALLOW,
    VERDICT_SANITIZE,
    VERDICT_BLOCK,
)
from .output_engine import (
    OutputSecurityEngine,
    OutputSecurityResult,
    get_output_engine,
    process_output,
)

__all__ = [
    # Validator
    "OutputValidator",
    "ValidationResult",
    # Sanitizer
    "OutputSanitizer",
    "SanitizedResult",
    # Tool guard
    "ToolGuard",
    "ToolGuardResult",
    # Policy
    "OutputPolicyEngine",
    "OutputPolicyConfig",
    "PolicyDecision",
    "VERDICT_ALLOW",
    "VERDICT_SANITIZE",
    "VERDICT_BLOCK",
    # Orchestrator
    "OutputSecurityEngine",
    "OutputSecurityResult",
    "get_output_engine",
    "process_output",
]

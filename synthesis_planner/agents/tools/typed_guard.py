"""Typed Domain-Acknowledgment Guard Contract and Decision Disambiguation.

Versioned replacement for loose string-matching guard protocols.
Distinguishes four explicit operational outcomes:
1. PHYSICAL_REJECTION: Route violates fundamental physical laws (thermo uphill, redox phase destruction, open-flow chalcogen boil-off).
2. PROTOCOL_BLOCK: Route blocked due to API/caller omission, unacknowledged domain warnings, or schema mismatch.
3. REVIEW_REQUIRED: Route conditionally approved, but contains finite-temperature missing data or cation oxidation warnings.
4. SUPPORTED_BY_AVAILABLE_CHECKS: Route evaluated across all mandatory domains with zero warnings, zero unknowns, and zero missing data.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, Field


class PhysicalDomain(str, Enum):
    THERMODYNAMICS = "thermodynamics"
    VOLATILITY = "volatility"
    REDOX = "redox"
    KINETICS = "kinetics"
    COMPETING_PHASES = "competing_phases"


class DecisionOutcome(str, Enum):
    PHYSICAL_REJECTION = "PHYSICAL_REJECTION"
    PROTOCOL_BLOCK = "PROTOCOL_BLOCK"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    SUPPORTED_BY_AVAILABLE_CHECKS = "SUPPORTED_BY_AVAILABLE_CHECKS"


class TypedDomainAcknowledgment(BaseModel):
    """Typed domain risk acknowledgment from the calling agent/user."""
    domain: PhysicalDomain
    acknowledged_verdict: str = Field(description="The verdict being acknowledged: 'warn' or 'unknown'")
    rationale: str = Field(min_length=10, description="Scientific justification for proceeding despite domain uncertainty")
    mitigation_strategy: Optional[str] = Field(default=None, description="Lab mitigation, e.g., closed crucible or sealed ampoule")


class TypedGuardEvaluationInput(BaseModel):
    """Input to the typed guard evaluation."""
    route_id: str
    target_formula: str
    checks: Dict[str, Dict[str, str]] = Field(description="Dictionary of domain checks with 'verdict' and 'summary'")
    mandatory_domains: List[PhysicalDomain] = Field(
        default_factory=lambda: [PhysicalDomain.THERMODYNAMICS, PhysicalDomain.VOLATILITY, PhysicalDomain.REDOX]
    )
    acknowledgments: List[TypedDomainAcknowledgment] = Field(default_factory=list)
    chemical_invariant_valid: bool = True
    chemical_invariant_message: Optional[str] = None


class TypedGuardEvaluationResult(BaseModel):
    """Result of typed guard evaluation."""
    outcome: DecisionOutcome
    is_binary_accepted: bool
    hard_physical_blocks: List[str] = Field(default_factory=list)
    protocol_blocks: List[str] = Field(default_factory=list)
    unacknowledged_domains: List[PhysicalDomain] = Field(default_factory=list)
    acknowledged_risks: List[TypedDomainAcknowledgment] = Field(default_factory=list)
    summary: str
    operational_enforcement_notice: str = (
        "ADVISORY NOTICE: Prediction requires human review. No automated laboratory hardware is connected or gated."
    )


def evaluate_typed_guard(inp: TypedGuardEvaluationInput) -> TypedGuardEvaluationResult:
    """Evaluates route checks against the typed domain-acknowledgment contract."""
    hard_blocks: List[str] = []
    protocol_blocks: List[str] = []

    # 1. Chemical invariant check
    if not inp.chemical_invariant_valid:
        msg = f"Chemical invariant failure: {inp.chemical_invariant_message}"
        hard_blocks.append(msg)

    # 2. Check for physical hard failures vs missing evaluations
    failing_domains: Set[PhysicalDomain] = set()
    warning_domains: Set[PhysicalDomain] = set()

    for dom in inp.mandatory_domains:
        domain_str = dom.value
        if domain_str not in inp.checks:
            protocol_blocks.append(f"Mandatory domain not evaluated: {domain_str}")
            continue

        chk = inp.checks[domain_str]
        v = chk.get("verdict", "unknown").lower()
        summary = chk.get("summary", "")

        if v == "fail":
            hard_blocks.append(f"{domain_str} physical failure: {summary}")
            failing_domains.add(dom)
        elif v in ("warn", "unknown"):
            warning_domains.add(dom)

    # If physical hard blocks exist, it is strictly a PHYSICAL_REJECTION
    if hard_blocks:
        return TypedGuardEvaluationResult(
            outcome=DecisionOutcome.PHYSICAL_REJECTION,
            is_binary_accepted=False,
            hard_physical_blocks=hard_blocks,
            protocol_blocks=protocol_blocks,
            summary="Route rejected due to fatal physical contradiction (thermodynamics, redox, or volatility)."
        )

    # 3. Check domain acknowledgments
    ack_map = {ack.domain: ack for ack in inp.acknowledgments}
    unacknowledged: List[PhysicalDomain] = [dom for dom in warning_domains if dom not in ack_map]

    if protocol_blocks or unacknowledged:
        reasons = list(protocol_blocks)
        if unacknowledged:
            reasons.append(f"Unacknowledged warnings/unknowns in domains: {[d.value for d in unacknowledged]}")
        return TypedGuardEvaluationResult(
            outcome=DecisionOutcome.PROTOCOL_BLOCK,
            is_binary_accepted=False,
            protocol_blocks=reasons,
            unacknowledged_domains=unacknowledged,
            acknowledged_risks=list(inp.acknowledgments),
            summary="Route blocked by protocol interface (missing evaluations or unacknowledged domain uncertainties)."
        )

    # 4. If all warning domains are acknowledged
    if warning_domains:
        return TypedGuardEvaluationResult(
            outcome=DecisionOutcome.REVIEW_REQUIRED,
            is_binary_accepted=True,
            acknowledged_risks=list(inp.acknowledgments),
            summary="Route conditionally recommended pending expert review (contains finite-T data gaps or cation warnings)."
        )

    # 5. All checks strictly pass without warnings or missing data
    return TypedGuardEvaluationResult(
        outcome=DecisionOutcome.SUPPORTED_BY_AVAILABLE_CHECKS,
        is_binary_accepted=True,
        summary="Route fully supported across all evaluated physical domains."
    )


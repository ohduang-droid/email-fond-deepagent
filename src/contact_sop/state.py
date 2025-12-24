"""
State Definitions for Contact SOP Judgment System

This module defines the state objects used for the Contact SOP workflow,
managing the judgment process across multiple steps.
"""

import operator
from typing import Optional, Literal
from typing_extensions import Annotated, TypedDict

from deep_research.contact_sop.schemas import (
    TargetInput,
    PersonInfo,
    ContactInfo,
    EvidenceCollection,
    JudgmentResult,
    EvidenceItem,
    EmailCandidate,
)


class StepResult(TypedDict):
    """Result from a single step execution."""
    step_num: int
    success: bool
    person: Optional[PersonInfo]
    contact: Optional[ContactInfo]
    evidence: list[EvidenceItem]
    domain_found: Optional[str]
    error: Optional[str]


class ContactSOPState(TypedDict):
    """
    Main state for the Contact SOP judgment workflow.
    
    Tracks the entire judgment process from input to final decision.
    """
    # Input
    target: TargetInput
    
    # Execution state
    current_step: int  # 1-5
    steps_executed: Annotated[list[int], operator.add]
    stop_reason: str
    
    # Step success flags (for routing)
    step_0_success: bool  # Hunter Domain Search succeeded
    leadiq_success: bool  # LeadIQ/Hunter step succeeded
    
    # Discovered information
    person: Optional[PersonInfo]
    contact: ContactInfo
    evidence: EvidenceCollection
    
    # Domain tracking (for email guessing)
    verified_domain: Optional[str]
    domain_confidence: Literal["high", "low", "none"]
    
    # Email candidates from Step 5
    email_candidates: list[EmailCandidate]
    
    # Final result
    result: Optional[JudgmentResult]
    
    # Error tracking
    errors: Annotated[list[str], operator.add]


class ContactSOPInputState(TypedDict):
    """Input state for the Contact SOP workflow."""
    target: TargetInput


class ContactSOPOutputState(TypedDict):
    """Output state for the Contact SOP workflow."""
    result: JudgmentResult
    person: Optional[PersonInfo]
    contact: ContactInfo
    evidence: EvidenceCollection
    steps_executed: list[int]
    stop_reason: str


def create_initial_state(target: TargetInput) -> ContactSOPState:
    """Create initial state from target input."""
    from deep_research.contact_sop.schemas import (
        ContactInfo, EvidenceCollection, DirectReach, EmailInfo
    )
    
    return ContactSOPState(
        target=target,
        current_step=1,
        steps_executed=[],
        stop_reason="",
        step_0_success=False,
        leadiq_success=False,
        person=None,
        contact=ContactInfo(
            direct_reach=DirectReach(),
            email=EmailInfo(),
            email_candidates=[]
        ),
        evidence=EvidenceCollection(),
        verified_domain=None,
        domain_confidence="none",
        email_candidates=[],
        result=None,
        errors=[],
    )

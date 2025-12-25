"""
Pydantic Schema Definitions for Contact SOP

This module defines all structured data models for the Contact SOP judgment system,
matching the required JSON output format.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ===== INPUT SCHEMAS =====

class TargetInput(BaseModel):
    """Input target for Contact SOP judgment."""
    newsletter_url: str = Field(default="", description="URL of the newsletter")
    newsletter_name: str = Field(default="", description="Name of the newsletter")
    company_name: str = Field(default="", description="Company name if known")


# ===== PERSON SCHEMAS =====

class ProfileLinks(BaseModel):
    """Links to person's profiles across platforms."""
    linkedin: str = Field(default="")
    x: str = Field(default="")
    substack: str = Field(default="")
    website: str = Field(default="")


class PersonInfo(BaseModel):
    """Information about the identified person."""
    full_name: str = Field(default="")
    role_original: str = Field(default="", description="Original role text from source")
    role_normalized: str = Field(default="", description="Normalized role category")
    role_allowed: bool = Field(default=False, description="Whether role is in allowed list")
    profile_links: ProfileLinks = Field(default_factory=ProfileLinks)


# ===== CONTACT SCHEMAS =====

class DirectReach(BaseModel):
    """Direct messaging path information."""
    has_person_dm_path: bool = Field(default=False)
    dm_platform: Literal["linkedin", "x", "substack", "none"] = Field(default="none")
    dm_url: str = Field(default="")


class EmailInfo(BaseModel):
    """Email information found."""
    email_found: str = Field(default="")
    email_type: Literal["person", "bucket", "unknown"] = Field(default="unknown")
    is_bucket_disallowed: bool = Field(default=False)


class EmailCandidate(BaseModel):
    """A guessed email candidate."""
    email: str = Field(description="The guessed email address")
    confidence: Literal["high", "med", "low"] = Field(description="Confidence level")
    pattern: str = Field(default="", description="Pattern used for guessing")
    verification_score: int = Field(default=0, description="Hunter.io verification score (0-100)")


class ContactInfo(BaseModel):
    """Contact information collected."""
    direct_reach: DirectReach = Field(default_factory=DirectReach)
    email: EmailInfo = Field(default_factory=EmailInfo)
    email_candidates: list[EmailCandidate] = Field(default_factory=list)


# ===== EVIDENCE SCHEMAS =====

class EvidenceItem(BaseModel):
    """A single piece of evidence with source."""
    url: str = Field(description="Source URL")
    snippet: str = Field(description="Relevant text snippet from the page")
    locator: str = Field(default="", description="CSS selector or position indicator")


class EvidenceCollection(BaseModel):
    """Collection of all evidence gathered."""
    step_winner: float = Field(default=0, description="Which step provided winning evidence (can be float for sub-steps)")
    role: list[EvidenceItem] = Field(default_factory=list, description="Evidence for role")
    contact: list[EvidenceItem] = Field(default_factory=list, description="Evidence for contact")
    identity: list[EvidenceItem] = Field(default_factory=list, description="Evidence for identity")


# ===== TRACE SCHEMAS =====

class ExecutionTrace(BaseModel):
    """Trace of execution steps."""
    steps_executed: list[float] = Field(default_factory=list)
    stop_reason: Literal[
        "step0_succeeded", "step1_succeeded", "step15_succeeded", "step2_succeeded", "step3_succeeded", 
        "step4_succeeded", "step45_succeeded", "step5_succeeded", 
        "exhausted_all_steps", "hard_rule_blocked", "error"
    ] = Field(default="exhausted_all_steps")


# ===== RESULT SCHEMAS =====

class JudgmentResult(BaseModel):
    """Final judgment result."""
    status: Literal["pass", "fail", "unknown"] = Field(description="Final status")
    s5_score: int = Field(ge=0, le=3, description="S5 score from 0 to 3")
    decision_reason: str = Field(default="", description="Explanation of the decision")


# ===== MAIN OUTPUT SCHEMA =====

class ContactSOPOutput(BaseModel):
    """Complete output of Contact SOP judgment."""
    target: dict = Field(description="Input target info")
    result: JudgmentResult = Field(description="Final judgment result")
    person: Optional[PersonInfo] = Field(default=None, description="Person information if found")
    contact: ContactInfo = Field(default_factory=ContactInfo, description="Contact information")
    evidence: EvidenceCollection = Field(default_factory=EvidenceCollection, description="Evidence collected")
    trace: ExecutionTrace = Field(default_factory=ExecutionTrace, description="Execution trace")
    
    def to_dict(self) -> dict:
        """Convert to dictionary matching required JSON format."""
        return {
            "target": {"input": self.target},
            "result": self.result.model_dump(),
            "person": self.person.model_dump() if self.person else None,
            "contact": self.contact.model_dump(),
            "evidence": self.evidence.model_dump(),
            "trace": self.trace.model_dump(),
        }

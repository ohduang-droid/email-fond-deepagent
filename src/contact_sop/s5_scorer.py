"""
S5 Scoring Calculator for Contact SOP

Calculates the S5 score (0-3) based on person, contact, and evidence information.
Determines final judgment status.
"""

from typing import Optional, Tuple, Literal

from deep_research.contact_sop.schemas import (
    PersonInfo,
    ContactInfo,
    EvidenceCollection,
    JudgmentResult,
)


def calculate_s5(
    person: Optional[PersonInfo],
    contact: ContactInfo,
) -> Tuple[int, str]:
    """
    Calculate S5 score based on discovered information.
    
    S5 Scoring Rules:
    - 3: Has specific person's email or can directly DM
    - 2: Locked person + allowed role + profile, email can be reasonably guessed
    - 1: Only bucket email / contact form / non-person-level reach
    - 0: Completely unreachable
    
    Args:
        person: Person information if found
        contact: Contact information collected
        
    Returns:
        Tuple of (s5_score, reason)
    """
    # Check for S5 = 3: Person-level email or DM
    if contact.email.email_type == "person" and contact.email.email_found:
        return 3, f"Found person-level email: {contact.email.email_found}"
    
    if contact.direct_reach.has_person_dm_path:
        return 3, f"Found direct DM path on {contact.direct_reach.dm_platform}"
    
    # Check for S5 = 2: Locked person + allowed role + can guess email
    if person and person.role_allowed and person.full_name:
        # Need profile link and email candidates
        has_profile = bool(
            person.profile_links.linkedin or 
            person.profile_links.x or 
            person.profile_links.substack or 
            person.profile_links.website
        )
        has_candidates = len(contact.email_candidates) > 0
        
        if has_profile and has_candidates:
            return 2, f"Locked person '{person.full_name}' with role '{person.role_normalized}', email can be guessed"
        elif has_profile:
            return 2, f"Locked person '{person.full_name}' with role '{person.role_normalized}', has profile but no domain for email guess"
    
    # Check for S5 = 1: Bucket email or form only
    if contact.email.email_type == "bucket" and contact.email.email_found:
        return 1, f"Only bucket email found: {contact.email.email_found}"
    
    # If we have a person but role not allowed
    if person and not person.role_allowed:
        if contact.email.email_found:
            return 1, f"Person found but role '{person.role_original}' not in allowed list"
        return 1, f"Person found but role not allowed and no contact info"
    
    # S5 = 0: Nothing found
    return 0, "No reachable contact found"


def determine_status(s5_score: int) -> Literal["pass", "fail", "unknown"]:
    """
    Determine judgment status based on S5 score.
    
    Rules:
    - S5 >= 2: pass (can proceed to outreach)
    - S5 < 2: fail (do not proceed)
    
    Args:
        s5_score: The calculated S5 score
        
    Returns:
        Status string
    """
    if s5_score >= 2:
        return "pass"
    else:
        return "fail"


def create_judgment(
    person: Optional[PersonInfo],
    contact: ContactInfo,
) -> JudgmentResult:
    """
    Create final judgment result.
    
    Args:
        person: Person information if found
        contact: Contact information collected
        
    Returns:
        JudgmentResult with score and status
    """
    s5_score, reason = calculate_s5(person, contact)
    status = determine_status(s5_score)
    
    return JudgmentResult(
        status=status,
        s5_score=s5_score,
        decision_reason=reason,
    )


def is_qualified_evidence_chain(
    person: Optional[PersonInfo],
    contact: ContactInfo,
) -> bool:
    """
    Check if we have a qualified evidence chain to stop searching.
    
    Qualified = Person + Allowed Role + Person-level EMAIL (not just DM)
    
    We only stop early if we find a person-level email.
    DM paths are good but we still want to find email if possible.
    
    Args:
        person: Person information if found
        contact: Contact information collected
        
    Returns:
        True if we can stop (have person email), False if should continue
    """
    # Only stop if we have person-level email
    # DM paths (LinkedIn, X) are good but not enough to stop
    if contact.email.email_type == "person" and contact.email.email_found:
        return True
    
    return False

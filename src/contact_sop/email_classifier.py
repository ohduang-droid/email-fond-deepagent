"""
Email Classifier for Contact SOP

Classifies emails as person-level or bucket emails, and generates
email candidates based on name and domain.
"""

import re
from typing import Literal, Optional, Tuple

from deep_research.contact_sop.schemas import EmailCandidate


# ===== BUCKET EMAIL BLACKLIST (Hard-coded per SOP) =====

BUCKET_EMAIL_PREFIXES = [
    # Primary disallowed (per SOP)
    "sales",
    "info",
    "hello",
    "support",
    # Additional generic mailboxes
    "inbox",
    "contact",
    "team",
    "press",
    "media",
    "general",
    "admin",
    "help",
    "enquiries",
    "inquiries",
    "feedback",
    "newsletter",
    "subscriptions",
    "office",
    "mail",
    "service",
    "customer",
    "noreply",
    "no-reply",
    "notifications",
    "billing",
    "accounts",
    "hr",
    "careers",
    "jobs",
    "partners",
    "partnerships",
    "marketing",
    "pr",
    "legal",
    "privacy",
    "security",
    "abuse",
    "webmaster",
    "postmaster",
]


def is_bucket_email(email: str) -> bool:
    """
    Check if an email is a bucket/generic email that doesn't point to a specific person.
    
    Args:
        email: Email address to check
        
    Returns:
        True if this is a bucket email, False otherwise
    """
    if not email:
        return False
    
    email_lower = email.lower().strip()
    
    # Extract local part (before @)
    local_part = email_lower.split("@")[0] if "@" in email_lower else email_lower
    
    # Check against blacklist
    for prefix in BUCKET_EMAIL_PREFIXES:
        if local_part == prefix or local_part.startswith(f"{prefix}.") or local_part.startswith(f"{prefix}_"):
            return True
    
    return False


def classify_email(email: str) -> Tuple[Literal["person", "bucket", "unknown"], bool]:
    """
    Classify an email type.
    
    Args:
        email: Email address to classify
        
    Returns:
        Tuple of (email_type, is_bucket_disallowed)
    """
    if not email:
        return "unknown", False
    
    if is_bucket_email(email):
        return "bucket", True
    
    # Check if it looks like a person email (first.last@ or first@ or f.last@)
    email_lower = email.lower().strip()
    local_part = email_lower.split("@")[0] if "@" in email_lower else email_lower
    
    # Patterns that suggest person-level email
    person_patterns = [
        r'^[a-z]+\.[a-z]+$',           # first.last
        r'^[a-z]+$',                     # first (single name)
        r'^[a-z]\.[a-z]+$',              # f.last
        r'^[a-z]+[a-z]+$',               # firstlast (no separator)
        r'^[a-z]+_[a-z]+$',              # first_last
        r'^[a-z]+-[a-z]+$',              # first-last
    ]
    
    for pattern in person_patterns:
        if re.match(pattern, local_part):
            return "person", False
    
    return "unknown", False


def extract_name_parts(full_name: str) -> Tuple[str, str]:
    """
    Extract first and last name from full name.
    
    Args:
        full_name: Full name string
        
    Returns:
        Tuple of (first_name, last_name)
    """
    if not full_name:
        return "", ""
    
    parts = full_name.strip().split()
    if len(parts) == 0:
        return "", ""
    elif len(parts) == 1:
        return parts[0].lower(), ""
    else:
        return parts[0].lower(), parts[-1].lower()


def generate_email_candidates(
    full_name: str, 
    domain: str,
    domain_confidence: Literal["high", "low"]
) -> list[EmailCandidate]:
    """
    Generate email candidates based on name and domain.
    
    Args:
        full_name: Person's full name
        domain: Verified domain
        domain_confidence: Confidence in the domain
        
    Returns:
        List of email candidates with confidence levels
    """
    if not full_name or not domain:
        return []
    
    first, last = extract_name_parts(full_name)
    if not first:
        return []
    
    # Clean domain (remove http/https and trailing slashes)
    domain = domain.lower().strip()
    if domain.startswith("http://"):
        domain = domain[7:]
    if domain.startswith("https://"):
        domain = domain[8:]
    if domain.startswith("www."):
        domain = domain[4:]
    domain = domain.rstrip("/").split("/")[0]
    
    candidates = []
    
    # Base confidence depends on domain confidence
    base_confidence = "med" if domain_confidence == "high" else "low"
    high_confidence = "high" if domain_confidence == "high" else "med"
    
    if last:
        # Most common patterns when we have full name
        candidates.extend([
            EmailCandidate(
                email=f"{first}.{last}@{domain}",
                confidence=high_confidence,
                pattern="first.last"
            ),
            EmailCandidate(
                email=f"{first}{last}@{domain}",
                confidence=base_confidence,
                pattern="firstlast"
            ),
            EmailCandidate(
                email=f"{first[0]}{last}@{domain}",
                confidence=base_confidence,
                pattern="flast"
            ),
            EmailCandidate(
                email=f"{first}@{domain}",
                confidence=base_confidence,
                pattern="first"
            ),
        ])
    else:
        # Only first name available
        candidates.append(
            EmailCandidate(
                email=f"{first}@{domain}",
                confidence=base_confidence,
                pattern="first"
            )
        )
    
    return candidates


def extract_email_from_text(text: str) -> list[str]:
    """
    Extract email addresses from text.
    
    Args:
        text: Text that may contain emails
        
    Returns:
        List of extracted email addresses
    """
    if not text:
        return []
    
    # Email regex pattern
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    
    matches = re.findall(pattern, text)
    
    # Filter out obviously invalid ones
    valid_emails = []
    for email in matches:
        # Skip image files and common false positives
        if any(email.lower().endswith(ext) for ext in ['.png', '.jpg', '.gif', '.svg']):
            continue
        valid_emails.append(email.lower())
    
    return list(set(valid_emails))

"""
Role Normalizer for Contact SOP

Maps original role text to normalized role categories and determines
if the role is in the allowed list for outreach.
"""

import re
from typing import Optional, Tuple


# ===== ALLOWED ROLES (Hard-coded per SOP) =====

ALLOWED_ROLES = {
    "founder_ceo": [
        "founder", "co-founder", "cofounder", 
        "ceo", "chief executive", "chief executive officer",
        "gm", "general manager",
        "owner", "principal",
    ],
    "head_growth": [
        "head of growth", "director of growth", "vp growth", "vp of growth",
        "growth lead", "growth director", "chief growth officer", "cgo",
    ],
    "head_partnerships": [
        "head of partnerships", "director of partnerships", 
        "head of bizdev", "head of business development",
        "director of business development", "partnerships lead",
        "vp partnerships", "vp business development",
        "chief partnership officer", "chief business development officer",
    ],
    "head_subscriptions": [
        "head of subscriptions", "director of subscriptions",
        "head of audience", "director of audience",
        "head of revenue", "director of revenue",
        "vp subscriptions", "vp audience", "vp revenue",
        "audience development", "subscription lead",
    ],
}

# Flatten for quick lookup
_ROLE_LOOKUP: dict[str, str] = {}
for normalized, variants in ALLOWED_ROLES.items():
    for variant in variants:
        _ROLE_LOOKUP[variant.lower()] = normalized


def normalize_role(role_original: str) -> Tuple[str, bool]:
    """
    Normalize a role to standard category.
    
    Args:
        role_original: Original role text from source
        
    Returns:
        Tuple of (normalized_role, is_allowed)
        - normalized_role: The standardized role category or empty string
        - is_allowed: Whether the role is in the allowed list
    """
    if not role_original:
        return "", False
    
    role_lower = role_original.lower().strip()
    
    # Direct match
    if role_lower in _ROLE_LOOKUP:
        return _ROLE_LOOKUP[role_lower], True
    
    # Partial match - check if any allowed role variant is contained in the text
    for variant, normalized in _ROLE_LOOKUP.items():
        if variant in role_lower:
            return normalized, True
    
    # Check for compound roles (e.g., "Co-founder & Head of Content")
    # Split by common delimiters and check each part
    parts = re.split(r'[&,/]|\band\b', role_lower)
    for part in parts:
        part = part.strip()
        if part in _ROLE_LOOKUP:
            return _ROLE_LOOKUP[part], True
        # Partial match within part
        for variant, normalized in _ROLE_LOOKUP.items():
            if variant in part:
                return normalized, True
    
    # Not in allowed list
    return "", False


def is_role_allowed(role_normalized: str) -> bool:
    """Check if a normalized role is in the allowed list."""
    return role_normalized in ALLOWED_ROLES


def get_allowed_role_patterns() -> list[str]:
    """Get all allowed role patterns for search queries."""
    patterns = []
    for normalized, variants in ALLOWED_ROLES.items():
        patterns.extend(variants)
    return patterns

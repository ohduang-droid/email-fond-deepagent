"""
Hunter.io API Client for Contact SOP

Provides email finding and verification using Hunter.io API.
"""

import os
import httpx
from typing import Optional, Tuple, List
from dataclasses import dataclass

from deep_research.contact_sop.logger import get_logger


# ===== CONFIGURATION =====

HUNTER_API_BASE = "https://api.hunter.io/v2"
HUNTER_TIMEOUT = 25.0  # Hunter can take up to 20s for verification

_hunter_api_key: Optional[str] = None


def get_hunter_api_key() -> str:
    """Get Hunter.io API key from environment."""
    global _hunter_api_key
    if _hunter_api_key is None:
        _hunter_api_key = os.environ.get("HUNTER_API_KEY", "")
    return _hunter_api_key


def is_hunter_available() -> bool:
    """Check if Hunter.io API is configured."""
    return bool(get_hunter_api_key())


# ===== DATA CLASSES =====

@dataclass
class HunterEmailResult:
    """Result from Hunter Email Finder."""
    email: str
    score: int  # 0-100 confidence score
    first_name: str
    last_name: str
    position: str
    domain: str
    company: str
    linkedin_url: Optional[str]
    twitter: Optional[str]
    phone_number: Optional[str]
    sources: List[dict]
    verification_status: Optional[str]  # valid, accept_all, unknown
    
    @property
    def is_valid(self) -> bool:
        return self.verification_status == "valid"
    
    @property
    def is_high_confidence(self) -> bool:
        return self.score >= 80


@dataclass
class HunterVerificationResult:
    """Result from Hunter Email Verifier."""
    email: str
    status: str  # valid, invalid, accept_all, webmail, disposable, unknown
    score: int
    result: str  # deliverable, undeliverable, risky
    is_gibberish: bool
    is_disposable: bool
    is_webmail: bool
    mx_records: bool
    smtp_server: bool
    smtp_check: bool
    accept_all: bool
    sources: List[dict]
    
    @property
    def is_deliverable(self) -> bool:
        return self.result == "deliverable"
    
    @property
    def is_valid(self) -> bool:
        return self.status == "valid"


@dataclass
class HunterDomainContact:
    """A contact from Hunter domain search."""
    email: str
    email_type: str  # personal, generic
    confidence: int
    first_name: str
    last_name: str
    position: str
    position_raw: str
    seniority: str
    department: str
    linkedin_url: str
    verification_status: str  # valid, invalid, unknown
    sources: List[dict]
    
    @property
    def is_personal(self) -> bool:
        return self.email_type == "personal"
    
    @property
    def is_verified(self) -> bool:
        return self.verification_status == "valid"
    
    @property
    def full_name(self) -> str:
        if self.first_name and self.last_name:
            return f"{self.first_name} {self.last_name}"
        return self.first_name or self.last_name or ""


@dataclass
class HunterDomainSearchResult:
    """Result from Hunter domain search."""
    domain: str
    organization: str
    pattern: str  # Email pattern like "{first}" or "{first}.{last}"
    contacts: List[HunterDomainContact]
    total_results: int
    accept_all: bool  # Domain accepts all emails


async def domain_search(
    domain: str,
    limit: int = 10,
    department: str = None,
    seniority: str = None,
    email_type: str = None
) -> Tuple[Optional[HunterDomainSearchResult], Optional[str]]:
    """
    Search for all emails at a domain using Hunter.io Domain Search API.
    
    Args:
        domain: Company domain (e.g., "socialcapital.com")
        limit: Max results (default 10)
        department: Filter by department (executive, hr, marketing, etc.)
        seniority: Filter by seniority (junior, senior, executive)
        email_type: Filter by type (personal, generic)
    
    Returns:
        Tuple of (HunterDomainSearchResult, error_message)
    """
    logger = get_logger()
    api_key = get_hunter_api_key()
    
    if not api_key:
        return None, "Hunter.io API key not configured"
    
    logger.info(f"🔍 Hunter Domain Search: {domain}")
    
    params = {
        "domain": domain,
        "api_key": api_key,
        "limit": limit
    }
    
    if department:
        params["department"] = department
    if seniority:
        params["seniority"] = seniority
    if email_type:
        params["type"] = email_type
    
    try:
        from deep_research.contact_sop.cost_tracker import track_hunter_domain_search
        track_hunter_domain_search()  # Track the API call
        
        async with httpx.AsyncClient(timeout=HUNTER_TIMEOUT) as client:
            response = await client.get(
                f"{HUNTER_API_BASE}/domain-search",
                params=params
            )
            
            if response.status_code != 200:
                error_data = response.json()
                errors = error_data.get("errors", [])
                error_msg = errors[0].get("details", str(response.status_code)) if errors else str(response.status_code)
                return None, f"Hunter API error: {error_msg}"
            
            data = response.json().get("data", {})
            meta = response.json().get("meta", {})
            
            emails = data.get("emails", [])
            if not emails:
                return None, "No emails found for domain"
            
            # Parse contacts
            contacts = []
            for email_data in emails:
                verification = email_data.get("verification", {})
                
                contact = HunterDomainContact(
                    email=email_data.get("value", ""),
                    email_type=email_data.get("type", "unknown"),
                    confidence=email_data.get("confidence", 0),
                    first_name=email_data.get("first_name", "") or "",
                    last_name=email_data.get("last_name", "") or "",
                    position=email_data.get("position", "") or "",
                    position_raw=email_data.get("position_raw", "") or "",
                    seniority=email_data.get("seniority", "") or "",
                    department=email_data.get("department", "") or "",
                    linkedin_url=email_data.get("linkedin", "") or "",
                    verification_status=verification.get("status", "unknown"),
                    sources=email_data.get("sources", [])
                )
                contacts.append(contact)
            
            result = HunterDomainSearchResult(
                domain=data.get("domain", domain),
                organization=data.get("organization", ""),
                pattern=data.get("pattern", ""),
                contacts=contacts,
                total_results=meta.get("results", len(contacts)),
                accept_all=data.get("accept_all", False)
            )
            
            logger.info(f"📊 Hunter Domain Search: Found {len(contacts)} contacts for {domain}")
            
            return result, None
            
    except httpx.TimeoutException:
        return None, "Hunter API timeout"
    except Exception as e:
        return None, f"Hunter API error: {str(e)}"


def filter_decision_makers(
    contacts: List[HunterDomainContact],
    max_contacts: int = 5
) -> List[HunterDomainContact]:
    """Filter contacts to find decision makers with allowed roles.
    
    Returns role-matched contacts first, then any verified personal emails if none matched.
    """
    
    allowed_keywords = [
        "founder", "ceo", "chief executive", "general manager", "gm",
        "growth", "head of growth", "director of growth",
        "partnerships", "business development", "bizdev",
        "subscriptions", "audience", "revenue", "cfo", "coo", "cto",
        "partner", "director", "head", "vp", "vice president",
        "owner", "co-founder", "cofounder"
    ]
    
    role_matched = []
    verified_personal = []  # Fallback: any verified personal email
    
    for contact in contacts:
        # Skip generic emails
        if not contact.is_personal:
            continue
        
        # Track all verified personal emails as fallback
        if contact.is_verified:
            verified_personal.append(contact)
        
        position_lower = (contact.position or contact.position_raw or "").lower()
        seniority_lower = (contact.seniority or "").lower()
        department_lower = (contact.department or "").lower()
        
        # Check if role matches
        is_match = False
        for keyword in allowed_keywords:
            if keyword in position_lower:
                is_match = True
                break
        
        # Also match executive seniority or department
        if seniority_lower == "executive" or department_lower == "executive":
            is_match = True
        
        # Also match senior seniority
        if seniority_lower == "senior":
            is_match = True
        
        if is_match and contact.is_verified:
            role_matched.append(contact)
            if len(role_matched) >= max_contacts:
                break
    
    # Return role matches if we have them, otherwise return any verified personal
    if role_matched:
        return role_matched
    
    # No role matches, return verified personal emails (up to max_contacts)
    return verified_personal[:max_contacts]


# ===== API FUNCTIONS =====

async def find_email(
    domain: str,
    first_name: str = "",
    last_name: str = "",
    full_name: str = "",
    company: str = "",
    linkedin_handle: str = "",
    max_duration: int = 10
) -> Tuple[Optional[HunterEmailResult], Optional[str]]:
    """
    Find email using Hunter.io Email Finder API.
    
    Args:
        domain: Company domain (e.g., "socialcapital.com")
        first_name: Person's first name
        last_name: Person's last name
        full_name: Full name (alternative to first/last)
        company: Company name (optional if domain provided)
        linkedin_handle: LinkedIn handle (optional)
        max_duration: Max request duration (3-20 seconds)
    
    Returns:
        Tuple of (HunterEmailResult, error_message)
    """
    logger = get_logger()
    api_key = get_hunter_api_key()
    
    if not api_key:
        return None, "Hunter.io API key not configured"
    
    # Build params
    params = {
        "api_key": api_key,
        "max_duration": max_duration
    }
    
    # Domain or company required
    if domain:
        params["domain"] = domain
    elif company:
        params["company"] = company
    elif linkedin_handle:
        params["linkedin_handle"] = linkedin_handle
    else:
        return None, "Must provide domain, company, or linkedin_handle"
    
    # Name required (unless using linkedin_handle)
    if not linkedin_handle:
        if first_name and last_name:
            params["first_name"] = first_name
            params["last_name"] = last_name
        elif full_name:
            params["full_name"] = full_name
        else:
            return None, "Must provide first_name+last_name or full_name"
    
    logger.info(f"Hunter.io Email Finder: {domain or company} - {full_name or f'{first_name} {last_name}'}")
    
    try:
        from deep_research.contact_sop.cost_tracker import track_hunter_email_finder
        track_hunter_email_finder()  # Track the API call
        
        async with httpx.AsyncClient(timeout=HUNTER_TIMEOUT) as client:
            response = await client.get(
                f"{HUNTER_API_BASE}/email-finder",
                params=params
            )
            
            if response.status_code == 451:
                return None, "Email owner requested data removal (GDPR)"
            
            if response.status_code != 200:
                error_data = response.json()
                errors = error_data.get("errors", [])
                error_msg = errors[0].get("details", str(response.status_code)) if errors else str(response.status_code)
                return None, f"Hunter API error: {error_msg}"
            
            data = response.json().get("data", {})
            
            if not data.get("email"):
                return None, "No email found"
            
            # Parse verification if available
            verification = data.get("verification", {})
            
            result = HunterEmailResult(
                email=data.get("email", ""),
                score=data.get("score", 0),
                first_name=data.get("first_name", ""),
                last_name=data.get("last_name", ""),
                position=data.get("position", ""),
                domain=data.get("domain", ""),
                company=data.get("company", ""),
                linkedin_url=data.get("linkedin_url"),
                twitter=data.get("twitter"),
                phone_number=data.get("phone_number"),
                sources=data.get("sources", []),
                verification_status=verification.get("status")
            )
            
            logger.contact_found("Hunter Email", f"{result.email} (score: {result.score})")
            return result, None
            
    except httpx.TimeoutException:
        return None, "Hunter API timeout"
    except Exception as e:
        return None, f"Hunter API error: {str(e)}"


async def verify_email(email: str) -> Tuple[Optional[HunterVerificationResult], Optional[str]]:
    """
    Verify an email using Hunter.io Email Verifier API.
    
    Args:
        email: Email address to verify
    
    Returns:
        Tuple of (HunterVerificationResult, error_message)
    """
    logger = get_logger()
    api_key = get_hunter_api_key()
    
    if not api_key:
        return None, "Hunter.io API key not configured"
    
    logger.info(f"Hunter.io Email Verifier: {email}")
    
    params = {
        "email": email,
        "api_key": api_key
    }
    
    try:
        from deep_research.contact_sop.cost_tracker import track_hunter_email_verifier
        track_hunter_email_verifier()  # Track the API call
        
        async with httpx.AsyncClient(timeout=HUNTER_TIMEOUT) as client:
            response = await client.get(
                f"{HUNTER_API_BASE}/email-verifier",
                params=params
            )
            
            # 202 means still processing - we could retry but for now treat as unknown
            if response.status_code == 202:
                return None, "Verification in progress"
            
            if response.status_code == 451:
                return None, "Email owner requested data removal (GDPR)"
            
            if response.status_code != 200:
                return None, f"Hunter API error: {response.status_code}"
            
            data = response.json().get("data", {})
            
            result = HunterVerificationResult(
                email=data.get("email", email),
                status=data.get("status", "unknown"),
                score=data.get("score", 0),
                result=data.get("result", "risky"),
                is_gibberish=data.get("gibberish", False),
                is_disposable=data.get("disposable", False),
                is_webmail=data.get("webmail", False),
                mx_records=data.get("mx_records", False),
                smtp_server=data.get("smtp_server", False),
                smtp_check=data.get("smtp_check", False),
                accept_all=data.get("accept_all", False),
                sources=data.get("sources", [])
            )
            
            status_emoji = "✅" if result.is_valid else "⚠️" if result.status == "accept_all" else "❌"
            logger.info(f"{status_emoji} Verification: {email} -> {result.status} (score: {result.score})")
            
            return result, None
            
    except httpx.TimeoutException:
        return None, "Hunter API timeout"
    except Exception as e:
        return None, f"Hunter API error: {str(e)}"


async def find_and_verify_email(
    domain: str,
    first_name: str = "",
    last_name: str = "",
    full_name: str = ""
) -> Tuple[Optional[str], int, Optional[str]]:
    """
    Find email and verify it in one call.
    
    Returns:
        Tuple of (email, confidence_score, error_message)
        confidence_score: 0-100, combining Hunter score and verification
    """
    logger = get_logger()
    
    # First find the email
    find_result, find_error = await find_email(
        domain=domain,
        first_name=first_name,
        last_name=last_name,
        full_name=full_name
    )
    
    if find_error or not find_result:
        return None, 0, find_error
    
    # If Hunter already verified during find, use that
    if find_result.verification_status == "valid":
        logger.info(f"Email {find_result.email} already verified by Hunter (score: {find_result.score})")
        return find_result.email, find_result.score, None
    
    # Otherwise verify separately
    verify_result, verify_error = await verify_email(find_result.email)
    
    if verify_error:
        # Still return the email but with lower confidence
        return find_result.email, find_result.score // 2, None
    
    # Combine scores
    if verify_result.is_valid:
        final_score = max(find_result.score, verify_result.score)
    elif verify_result.status == "accept_all":
        final_score = min(find_result.score, 70)  # Cap at 70 for accept_all
    else:
        final_score = 0  # Invalid or unknown
    
    return find_result.email, final_score, None


# ===== UTILITY FUNCTIONS =====

def split_full_name(full_name: str) -> Tuple[str, str]:
    """Split full name into first and last name."""
    parts = full_name.strip().split()
    if len(parts) >= 2:
        return parts[0], " ".join(parts[1:])
    elif len(parts) == 1:
        return parts[0], ""
    return "", ""

"""
LeadIQ API Client for Contact SOP

Provides company contact search by domain using LeadIQ GraphQL API.
"""

import os
import httpx
from typing import Optional, List
from dataclasses import dataclass

from deep_research.contact_sop.logger import get_logger


# ===== CONFIGURATION =====

LEADIQ_API_URL = "https://api.leadiq.com/graphql"
LEADIQ_TIMEOUT = 30.0

_leadiq_api_key: Optional[str] = None


def get_leadiq_api_key() -> str:
    """Get LeadIQ API key from environment."""
    global _leadiq_api_key
    if _leadiq_api_key is None:
        _leadiq_api_key = os.environ.get("LEADIQ_API_KEY", "")
    return _leadiq_api_key


def is_leadiq_available() -> bool:
    """Check if LeadIQ API is configured."""
    return bool(get_leadiq_api_key())


# ===== DATA CLASSES =====

@dataclass
class LeadIQContact:
    """A contact from LeadIQ."""
    id: str
    name: str
    first_name: str
    last_name: str
    title: str
    role: str
    seniority: str
    linkedin_url: str
    country: str
    # Email fields - may be "hidden" if not unlocked
    verified_work_emails: List[str]
    verified_likely_work_emails: List[str]
    work_emails: List[str]
    personal_emails: List[str]
    # Company info
    company_name: str
    company_domain: str
    
    @property
    def has_verified_email(self) -> bool:
        """Check if we have a real (non-hidden) verified email."""
        emails = self.verified_work_emails + self.verified_likely_work_emails
        return any(e and e.lower() != "hidden" and "@" in e for e in emails)
    
    @property
    def best_verified_email(self) -> Optional[str]:
        """Get the best verified email if available (non-hidden)."""
        for email in self.verified_work_emails + self.verified_likely_work_emails:
            if email and email.lower() != "hidden" and "@" in email:
                return email
        return None


@dataclass
class LeadIQSearchResult:
    """Result from LeadIQ company search."""
    total_people: int
    contacts: List[LeadIQContact]
    company_name: str
    company_domain: str


# ===== GRAPHQL QUERY =====

SEARCH_QUERY = """
query Flat($input: FlatSearchInput!) {
  flatAdvancedSearch(input: $input) {
    totalPeople
    people {
      id
      name
      firstName
      lastName
      title
      role
      seniority
      linkedinUrl
      country
      state
      city
      workEmails
      verifiedWorkEmails
      verifiedLikelyWorkEmails
      personalEmails
      company {
        id
        name
        domain
        industry
        employeeCount
      }
    }
  }
}
"""


# ===== API FUNCTIONS =====

async def search_contacts_by_domain(
    domain: str,
    limit: int = 25,
    skip: int = 0
) -> tuple[Optional[LeadIQSearchResult], Optional[str]]:
    """
    Search for contacts at a company by domain.
    
    Args:
        domain: Company domain (e.g., "socialcapital.com")
        limit: Maximum contacts to return
        skip: Number of results to skip (for pagination)
    
    Returns:
        Tuple of (LeadIQSearchResult, error_message)
    """
    logger = get_logger()
    api_key = get_leadiq_api_key()
    
    if not api_key:
        return None, "LeadIQ API key not configured"
    
    logger.info(f"🔍 LeadIQ: Searching contacts for {domain}")
    
    variables = {
        "input": {
            "companyFilter": {
                "domains": [domain]
            },
            "limit": limit,
            "skip": skip,
            "sortContactsBy": ["SeniorityDesc"]  # Senior people first
        }
    }
    
    headers = {
        "Authorization": f"Basic {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "query": SEARCH_QUERY,
        "variables": variables
    }
    
    try:
        from deep_research.contact_sop.cost_tracker import track_leadiq_call
        track_leadiq_call()  # Track the API call
        
        async with httpx.AsyncClient(timeout=LEADIQ_TIMEOUT) as client:
            response = await client.post(
                LEADIQ_API_URL,
                headers=headers,
                json=payload
            )
            
            if response.status_code != 200:
                return None, f"LeadIQ API error: {response.status_code}"
            
            data = response.json()
            
            # Check for GraphQL errors
            if "errors" in data:
                error_msg = data["errors"][0].get("message", "Unknown error")
                return None, f"LeadIQ GraphQL error: {error_msg}"
            
            # Parse response
            search_data = data.get("data", {}).get("flatAdvancedSearch", {})
            total_people = search_data.get("totalPeople", 0)
            people = search_data.get("people", [])
            
            if not people:
                return None, "No contacts found"
            
            # Parse contacts
            contacts = []
            company_name = ""
            company_domain = domain
            
            for person in people:
                company = person.get("company", {}) or {}
                if not company_name and company.get("name"):
                    company_name = company.get("name", "")
                
                contact = LeadIQContact(
                    id=person.get("id", ""),
                    name=person.get("name", ""),
                    first_name=person.get("firstName", ""),
                    last_name=person.get("lastName", ""),
                    title=person.get("title", ""),
                    role=person.get("role", ""),
                    seniority=person.get("seniority", ""),
                    linkedin_url=person.get("linkedinUrl", ""),
                    country=person.get("country", ""),
                    verified_work_emails=person.get("verifiedWorkEmails") or [],
                    verified_likely_work_emails=person.get("verifiedLikelyWorkEmails") or [],
                    work_emails=person.get("workEmails") or [],
                    personal_emails=person.get("personalEmails") or [],
                    company_name=company.get("name", ""),
                    company_domain=company.get("domain", domain)
                )
                contacts.append(contact)
            
            logger.info(f"📊 LeadIQ: Found {total_people} total, {len(contacts)} returned")
            
            result = LeadIQSearchResult(
                total_people=total_people,
                contacts=contacts,
                company_name=company_name,
                company_domain=company_domain
            )
            
            return result, None
            
    except httpx.TimeoutException:
        return None, "LeadIQ API timeout"
    except Exception as e:
        return None, f"LeadIQ API error: {str(e)}"


async def find_decision_makers(
    domain: str,
    allowed_roles: List[str] = None,
    max_contacts: int = 5
) -> tuple[List[LeadIQContact], Optional[str]]:
    """
    Find decision makers at a company who match allowed roles.
    
    Args:
        domain: Company domain
        allowed_roles: List of allowed role keywords (lowercase)
        max_contacts: Maximum contacts to return
    
    Returns:
        Tuple of (list of matching contacts, error_message)
    """
    logger = get_logger()
    
    if allowed_roles is None:
        allowed_roles = [
            "founder", "ceo", "chief executive", "general manager", "gm",
            "growth", "head of growth", "director of growth",
            "partnerships", "business development", "bizdev",
            "subscriptions", "audience", "revenue"
        ]
    
    # Search for contacts
    result, error = await search_contacts_by_domain(domain, limit=25)
    
    if error or not result:
        return [], error
    
    # Filter by role using keyword matching
    matching_contacts = []
    
    for contact in result.contacts:
        title_lower = contact.title.lower() if contact.title else ""
        role_lower = contact.role.lower() if contact.role else ""
        seniority_lower = contact.seniority.lower() if contact.seniority else ""
        
        # Check if any allowed role keyword matches
        is_match = False
        for role_keyword in allowed_roles:
            if (role_keyword in title_lower or 
                role_keyword in role_lower or
                role_keyword in seniority_lower):
                is_match = True
                break
        
        # Also match high seniority levels
        if seniority_lower in ["c-level", "executive", "director", "vp", "vice president"]:
            is_match = True
        
        if is_match:
            matching_contacts.append(contact)
            logger.info(f"✅ LeadIQ match: {contact.name} - {contact.title}")
            
            if len(matching_contacts) >= max_contacts:
                break
    
    if not matching_contacts:
        # If no role matches, return top contacts by seniority anyway
        logger.warning("No exact role matches, using top contacts by seniority")
        matching_contacts = result.contacts[:max_contacts]
    
    return matching_contacts, None

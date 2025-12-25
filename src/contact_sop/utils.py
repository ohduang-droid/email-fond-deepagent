"""
Utility Functions for Contact SOP

Common utilities for search, parsing, and data extraction.
"""

import re
from typing import Optional, Literal
from urllib.parse import urlparse, quote_plus

from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from tavily import TavilyClient

from deep_research.contact_sop.schemas import EvidenceItem


# ===== CONFIGURATION =====

_tavily_client = None

def get_tavily_client():
    """Get or create Tavily client (lazy initialization)."""
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = TavilyClient()
    return _tavily_client


# ===== SEARCH FUNCTIONS =====

def search_platform(
    query: str, 
    site: Optional[str] = None,
    max_results: int = 5
) -> list[dict]:
    """
    Search for information, optionally restricted to a specific site.
    
    Args:
        query: Search query
        site: Site restriction (e.g., "linkedin.com", "x.com")
        max_results: Maximum results to return
        
    Returns:
        List of search result dictionaries
    """
    # Build query with site restriction
    if site:
        full_query = f"site:{site} {query}"
    else:
        full_query = query
    
    try:
        from deep_research.contact_sop.cost_tracker import track_tavily_call
        track_tavily_call()  # Track the API call
        
        response = get_tavily_client().search(
            query=full_query,
            max_results=max_results,
            include_raw_content=True,
        )
        
        results = []
        for item in response.get("results", []):
            results.append({
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "raw_content": item.get("raw_content", ""),
            })
        
        return results
        
    except Exception as e:
        return [{"error": str(e)}]


def search_linkedin(query: str, max_results: int = 5) -> list[dict]:
    """Search LinkedIn for a person or company."""
    return search_platform(query, site="linkedin.com", max_results=max_results)


def search_x(query: str, max_results: int = 5) -> list[dict]:
    """Search X (Twitter) for a person or account."""
    return search_platform(query, site="x.com", max_results=max_results)


def search_substack(query: str, max_results: int = 5) -> list[dict]:
    """Search Substack for newsletter or author."""
    return search_platform(query, site="substack.com", max_results=max_results)


def search_general(query: str, max_results: int = 5) -> list[dict]:
    """General web search."""
    return search_platform(query, site=None, max_results=max_results)


# ===== URL UTILITIES =====

def is_linkedin_profile(url: str) -> bool:
    """Check if URL is a LinkedIn profile page."""
    if not url:
        return False
    return "linkedin.com/in/" in url.lower()


def is_linkedin_company(url: str) -> bool:
    """Check if URL is a LinkedIn company page."""
    if not url:
        return False
    return "linkedin.com/company/" in url.lower()


def is_x_profile(url: str) -> bool:
    """Check if URL is an X/Twitter profile page."""
    if not url:
        return False
    url_lower = url.lower()
    return ("x.com/" in url_lower or "twitter.com/" in url_lower) and "/status/" not in url_lower


def is_substack_author(url: str) -> bool:
    """Check if URL is a Substack author/about page."""
    if not url:
        return False
    url_lower = url.lower()
    return "substack.com" in url_lower and ("/about" in url_lower or "/p/" not in url_lower)


def extract_linkedin_name(url: str) -> Optional[str]:
    """Extract name from LinkedIn profile URL."""
    if not is_linkedin_profile(url):
        return None
    
    # URL format: linkedin.com/in/firstname-lastname-123abc/
    match = re.search(r'linkedin\.com/in/([a-zA-Z0-9-]+)', url)
    if match:
        slug = match.group(1)
        # Remove trailing numbers/IDs
        name_parts = slug.rstrip('0123456789').rstrip('-').split('-')
        # Convert to name
        return ' '.join(part.capitalize() for part in name_parts if part)
    
    return None


def extract_x_handle(url: str) -> Optional[str]:
    """Extract handle from X/Twitter URL."""
    if not url:
        return None
    
    match = re.search(r'(?:x\.com|twitter\.com)/([a-zA-Z0-9_]+)', url)
    if match:
        handle = match.group(1)
        # Skip common non-profile paths
        if handle.lower() in ['home', 'explore', 'search', 'notifications', 'messages', 'i', 'settings']:
            return None
        return handle
    
    return None


def build_search_query_for_newsletter(
    newsletter_name: str,
    company_name: str = "",
    role_keywords: list[str] = None,
    domain: str = ""
) -> str:
    """
    Build an effective search query for finding newsletter contacts.
    
    Args:
        newsletter_name: Name of the newsletter
        company_name: Company name if known
        role_keywords: Optional role keywords to include
        domain: Company domain (e.g., "going.com") as fallback for company context
        
    Returns:
        Search query string
    """
    parts = []
    
    if newsletter_name:
        parts.append(f'"{newsletter_name}"')
    
    if company_name and company_name != newsletter_name:
        parts.append(company_name)
    
    # ALWAYS use domain context if available, not just as fallback
    # This helps disambiguate common names (e.g. "Michael Howell" + "capitalwars")
    if domain:
        # Extract company name from domain (e.g., "capitalwars.substack.com" -> "capitalwars")
        domain_parts = domain.split('.')
        # Handle subdomains like capitalwars.substack.com -> capitalwars
        if len(domain_parts) >= 3 and domain_parts[-2] == "substack":
            company_from_domain = domain_parts[-3]
        else:
            company_from_domain = domain_parts[0]
            
        # Avoid duplication if already in name
        if company_from_domain.lower() not in (newsletter_name or "").lower():
            parts.append(f'("{company_from_domain}" OR "{domain}")')
    
    if role_keywords:
        role_part = " OR ".join(f'"{kw}"' for kw in role_keywords[:3])
        parts.append(f"({role_part})")
    
    return " ".join(parts)


# ===== TEXT EXTRACTION =====

def extract_name_from_text(text: str) -> Optional[str]:
    """
    Try to extract a person's name from text.
    
    Args:
        text: Text that may contain a name
        
    Returns:
        Extracted name or None
    """
    if not text:
        return None
    
    # Common patterns for names
    # Pattern: "by [Name]" or "By [Name]"
    by_match = re.search(r'\b[Bb]y\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
    if by_match:
        return by_match.group(1)
    
    # Pattern: "Author: [Name]"
    author_match = re.search(r'[Aa]uthor:?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
    if author_match:
        return author_match.group(1)
    
    # Pattern: "Written by [Name]"
    written_match = re.search(r'[Ww]ritten\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
    if written_match:
        return written_match.group(1)
    
    return None


def extract_role_from_text(text: str) -> Optional[str]:
    """
    Try to extract a role/title from text.
    
    Args:
        text: Text that may contain a role
        
    Returns:
        Extracted role or None
    """
    if not text:
        return None
    
    # Common role patterns
    role_patterns = [
        r'\b(CEO|Founder|Co-founder|Cofounder)\b',
        r'\b(Head of \w+)\b',
        r'\b(Director of \w+)\b',
        r'\b(VP of \w+)\b',
        r'\b(Chief \w+ Officer)\b',
        r'\b(Manager)\b',
        r'\b(Editor)\b',
        r'\b(Writer)\b',
        r'\b(Author)\b',
    ]

    for pattern in role_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).title()
    return None


PLATFORM_DOMAINS_BLOCKLIST = {
    "substack.com", "beehiiv.com", "medium.com", "ghost.io", "wordpress.com",
    "blogspot.com", "wix.com", "squarespace.com", "weebly.com", "shopify.com",
    "myshopify.com", "patreon.com", "gumroad.com", "convertkit.com",
    "mailchimp.com", "tinyletter.com", "hubspot.com",
    # Public email providers (should be caught elsewhere but safe to add)
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "protonmail.com"
}


def is_valid_corporate_domain(domain: str) -> bool:
    """Check if domain is a valid corporate domain (not email provider/platform)."""
    if not domain or "." not in domain:
        return False
        
    domain = domain.lower().strip()
    
    # Check exact match
    if domain in PLATFORM_DOMAINS_BLOCKLIST:
        return False
        
    # Check subdomains of platforms (e.g. capitalwars.substack.com)
    parts = domain.split(".")
    if len(parts) >= 2:
        root_domain = ".".join(parts[-2:])
        if root_domain in PLATFORM_DOMAINS_BLOCKLIST:
            return False
            
    return True


def check_domain_has_mx(domain: str) -> bool:
    """
    Check if domain has MX records using system 'host' command.
    Used to verify if a domain can actually receive email.
    """
    import subprocess
    import shutil
    
    # Check if 'host' command exists
    if not shutil.which("host"):
        # If no host command, fail safe (assume True to not block everything if tool missing)
        return True
        
    try:
        # Run host -t MX <domain>
        # Timeout after 3 seconds
        result = subprocess.run(
            ["host", "-t", "MX", domain], 
            capture_output=True, 
            text=True, 
            timeout=3
        )
        output = result.stdout.lower()
        if "mail is handled by" in output:
            return True
        return False
    except Exception:
        return False


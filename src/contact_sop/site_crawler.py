"""
Site Crawler for Contact SOP

Crawls websites to discover contact, about, team, and press pages.
"""

import asyncio
from typing import List, Set, Optional, Tuple
from urllib.parse import urlparse, urljoin
import re

from deep_research.contact_sop.logger import get_logger
from deep_research.contact_sop.evidence_verifier import fetch_page, extract_links_from_page


# ===== CONFIGURATION =====

MAX_PAGES_PER_SITE = 15
MAX_CRAWL_DEPTH = 2
CRAWL_DELAY = 0.5  # seconds between requests


# ===== PRIORITY PATTERNS =====

# High priority pages for finding contact info
CONTACT_PAGE_PATTERNS = [
    r'/contact',
    r'/about',
    r'/team',
    r'/people',
    r'/leadership',
    r'/management',
    r'/press',
    r'/media',
    r'/newsroom',
    r'/company',
    r'/who-we-are',
    r'/our-team',
    r'/staff',
    r'/founders',
    r'/executives',
]

# Keywords in link text that indicate contact pages
CONTACT_LINK_KEYWORDS = [
    'contact',
    'about',
    'team',
    'people',
    'leadership',
    'management',
    'press',
    'media',
    'company',
    'who we are',
    'our team',
    'staff',
    'founders',
    'meet',
]


def is_contact_page(url: str) -> bool:
    """Check if URL is likely a contact-related page."""
    url_lower = url.lower()
    return any(re.search(pattern, url_lower) for pattern in CONTACT_PAGE_PATTERNS)


def score_link(url: str, text: str) -> int:
    """
    Score a link based on how likely it leads to contact info.
    Higher score = more likely to have contact info.
    """
    score = 0
    url_lower = url.lower()
    text_lower = text.lower()
    
    # URL patterns
    for pattern in CONTACT_PAGE_PATTERNS:
        if re.search(pattern, url_lower):
            score += 10
    
    # Link text keywords
    for keyword in CONTACT_LINK_KEYWORDS:
        if keyword in text_lower:
            score += 5
    
    # Negative patterns (skip these)
    skip_patterns = [
        r'/blog',
        r'/news/',
        r'/article',
        r'/post/',
        r'/product',
        r'/pricing',
        r'/login',
        r'/signup',
        r'/register',
        r'/career',
        r'/job',
        r'/terms',
        r'/privacy',
        r'/cookie',
        r'/legal',
    ]
    
    for pattern in skip_patterns:
        if re.search(pattern, url_lower):
            score -= 20
    
    return score


# ===== CRAWLING FUNCTIONS =====

async def discover_contact_pages(
    base_url: str,
    max_pages: int = MAX_PAGES_PER_SITE,
    max_depth: int = MAX_CRAWL_DEPTH
) -> List[dict]:
    """
    Crawl a website to discover contact-related pages.
    
    Args:
        base_url: Starting URL (usually homepage or about page)
        max_pages: Maximum pages to crawl
        max_depth: Maximum crawl depth
    
    Returns:
        List of discovered page dicts with {url, title, score, content}
    """
    logger = get_logger()
    logger.info(f"🕷️ Starting site crawl: {base_url}")
    
    parsed = urlparse(base_url)
    base_domain = parsed.netloc
    
    visited: Set[str] = set()
    discovered: List[dict] = []
    to_visit: List[Tuple[str, int]] = [(base_url, 0)]  # (url, depth)
    
    while to_visit and len(visited) < max_pages:
        url, depth = to_visit.pop(0)
        
        # Skip if already visited
        if url in visited:
            continue
        
        # Skip external links
        url_domain = urlparse(url).netloc
        if url_domain != base_domain:
            continue
        
        visited.add(url)
        
        # Fetch page
        logger.info(f"🔗 Crawling: {url} (depth: {depth})")
        html, error = await fetch_page(url)
        
        if error or not html:
            continue
        
        # Score this page
        page_score = score_link(url, "")
        
        # Check if this looks like a contact page
        if is_contact_page(url) or page_score > 0:
            discovered.append({
                "url": url,
                "score": page_score,
                "html": html,
                "depth": depth
            })
            logger.info(f"📄 Found contact page: {url} (score: {page_score})")
        
        # If not at max depth, find more links
        if depth < max_depth:
            links = extract_links_from_page(html, url)
            
            # Score and prioritize links
            scored_links = []
            for link in links:
                href = link.get("href", "")
                text = link.get("text", "")
                
                if not href or href in visited:
                    continue
                
                link_score = score_link(href, text)
                if link_score > -10:  # Skip obviously bad links
                    scored_links.append((href, link_score))
            
            # Sort by score and add to queue
            scored_links.sort(key=lambda x: x[1], reverse=True)
            for href, _ in scored_links[:10]:  # Limit links per page
                if href not in visited:
                    to_visit.append((href, depth + 1))
        
        # Rate limiting
        await asyncio.sleep(CRAWL_DELAY)
    
    # Sort discovered pages by score
    discovered.sort(key=lambda x: x["score"], reverse=True)
    
    logger.info(f"🕷️ Crawl complete: visited {len(visited)} pages, found {len(discovered)} contact pages")
    return discovered


async def extract_emails_from_site(base_url: str) -> List[str]:
    """
    Crawl a site and extract all email addresses.
    
    Args:
        base_url: Starting URL
    
    Returns:
        List of unique email addresses found
    """
    logger = get_logger()
    
    # Discover contact pages
    pages = await discover_contact_pages(base_url)
    
    # Extract emails from each page
    all_emails: Set[str] = set()
    
    for page in pages:
        html = page.get("html", "")
        if not html:
            continue
        
        from deep_research.contact_sop.evidence_verifier import extract_emails_from_page
        emails = extract_emails_from_page(html)
        
        for email in emails:
            all_emails.add(email.lower())
    
    logger.info(f"📧 Found {len(all_emails)} emails from site crawl")
    return list(all_emails)


async def find_contact_page_for_domain(domain: str) -> Optional[str]:
    """
    Find the contact page URL for a domain.
    
    Args:
        domain: Domain name (e.g., "socialcapital.com")
    
    Returns:
        URL of contact page or None
    """
    logger = get_logger()
    
    # Common contact page paths to try
    common_paths = [
        "/contact",
        "/contact-us",
        "/about/contact",
        "/about",
        "/about-us",
        "/team",
        "/about/team",
        "/people",
        "/company",
        "/press",
    ]
    
    base_url = f"https://{domain}"
    
    for path in common_paths:
        url = f"{base_url}{path}"
        logger.info(f"🔍 Trying: {url}")
        
        html, error = await fetch_page(url)
        if html and not error:
            logger.info(f"✅ Found: {url}")
            return url
    
    return None


# ===== INTEGRATION FUNCTION =====

async def deep_search_for_emails(
    domain: str,
    person_name: str = ""
) -> List[dict]:
    """
    Comprehensive email search on a domain.
    
    1. Crawl site for contact pages
    2. Extract emails from all pages
    3. Filter by person name if provided
    
    Args:
        domain: Domain to search
        person_name: Optional person name to filter by
    
    Returns:
        List of {email, source_url, confidence} dicts
    """
    logger = get_logger()
    logger.info(f"🔍 Deep email search on {domain}")
    
    base_url = f"https://{domain}"
    
    # Crawl for contact pages
    pages = await discover_contact_pages(base_url, max_pages=10, max_depth=2)
    
    if not pages:
        # Try www subdomain
        base_url = f"https://www.{domain}"
        pages = await discover_contact_pages(base_url, max_pages=10, max_depth=2)
    
    # Extract and score emails
    found_emails = []
    
    for page in pages:
        html = page.get("html", "")
        url = page.get("url", "")
        
        if not html:
            continue
        
        from deep_research.contact_sop.evidence_verifier import extract_emails_from_page
        from deep_research.contact_sop.email_classifier import classify_email
        
        emails = extract_emails_from_page(html)
        
        for email in emails:
            email_type, is_bucket = classify_email(email)
            
            # Calculate confidence
            confidence = 50  # Base confidence
            
            if email_type == "person" and not is_bucket:
                confidence = 80
            elif is_bucket:
                confidence = 20
            
            # Boost if page is high-value
            if page.get("score", 0) > 5:
                confidence += 10
            
            # Check if email matches person name
            if person_name:
                name_parts = person_name.lower().split()
                email_local = email.split("@")[0].lower()
                
                if any(part in email_local for part in name_parts):
                    confidence = min(95, confidence + 20)
                    logger.contact_found("Matching Email", email)
            
            found_emails.append({
                "email": email,
                "source_url": url,
                "confidence": confidence,
                "email_type": email_type,
                "is_bucket": is_bucket
            })
    
    # Sort by confidence and dedupe
    seen = set()
    unique_emails = []
    for e in sorted(found_emails, key=lambda x: x["confidence"], reverse=True):
        if e["email"] not in seen:
            seen.add(e["email"])
            unique_emails.append(e)
    
    logger.info(f"📧 Deep search found {len(unique_emails)} unique emails")
    return unique_emails

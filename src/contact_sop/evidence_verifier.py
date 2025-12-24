"""
Evidence Verifier for Contact SOP

Fetches URLs and verifies that claimed snippets actually exist on the page.
Provides evidence that is "reviewable" - can be checked by humans.
"""

import re
import asyncio
from typing import Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from deep_research.contact_sop.schemas import EvidenceItem


# ===== CONFIGURATION =====

DEFAULT_TIMEOUT = 15.0
MAX_CONTENT_LENGTH = 500000  # 500KB max
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


async def fetch_page(url: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Fetch a web page content.
    
    Args:
        url: URL to fetch
        
    Returns:
        Tuple of (html_content, error_message)
    """
    try:
        async with httpx.AsyncClient(
            timeout=DEFAULT_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT}
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            
            # Check content length
            content_length = len(response.content)
            if content_length > MAX_CONTENT_LENGTH:
                return None, f"Content too large: {content_length} bytes"
            
            return response.text, None
            
    except httpx.TimeoutException:
        return None, f"Timeout fetching {url}"
    except httpx.HTTPStatusError as e:
        return None, f"HTTP error {e.response.status_code} for {url}"
    except Exception as e:
        return None, f"Error fetching {url}: {str(e)}"


def extract_text_from_html(html: str) -> str:
    """
    Extract all text content from HTML.
    
    Args:
        html: Raw HTML content
        
    Returns:
        Extracted text content
    """
    if not html:
        return ""
    
    soup = BeautifulSoup(html, "lxml")
    
    # Remove script and style elements
    for script in soup(["script", "style", "nav", "footer", "header"]):
        script.decompose()
    
    # Get text
    text = soup.get_text(separator=" ", strip=True)
    
    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text


def verify_snippet_in_page(html: str, snippet: str, fuzzy: bool = True) -> Tuple[bool, str]:
    """
    Verify that a snippet exists in the page.
    
    Args:
        html: Raw HTML content
        snippet: Text snippet to find
        fuzzy: Allow fuzzy matching (ignore case, extra whitespace)
        
    Returns:
        Tuple of (found, locator_hint)
    """
    if not html or not snippet:
        return False, ""
    
    text = extract_text_from_html(html)
    
    if fuzzy:
        # Normalize both for comparison
        text_normalized = re.sub(r'\s+', ' ', text.lower().strip())
        snippet_normalized = re.sub(r'\s+', ' ', snippet.lower().strip())
        
        if snippet_normalized in text_normalized:
            # Find approximate position
            pos = text_normalized.find(snippet_normalized)
            # Create a locator hint (character position)
            return True, f"text_position:{pos}"
    else:
        if snippet in text:
            pos = text.find(snippet)
            return True, f"text_position:{pos}"
    
    return False, ""


def find_element_with_text(html: str, text: str) -> Optional[str]:
    """
    Find the element containing specific text and return a CSS-like locator.
    
    Args:
        html: Raw HTML content
        text: Text to find
        
    Returns:
        CSS-like locator string or None
    """
    if not html or not text:
        return None
    
    soup = BeautifulSoup(html, "lxml")
    text_lower = text.lower().strip()
    
    # Search in common elements
    for tag in ["h1", "h2", "h3", "p", "span", "div", "a", "li"]:
        for element in soup.find_all(tag):
            element_text = element.get_text(strip=True).lower()
            if text_lower in element_text:
                # Build a locator
                classes = element.get("class", [])
                element_id = element.get("id", "")
                
                if element_id:
                    return f"{tag}#{element_id}"
                elif classes:
                    return f"{tag}.{'.'.join(classes[:2])}"
                else:
                    return tag
    
    return None


async def fetch_and_verify(url: str, expected_snippet: str) -> Tuple[bool, EvidenceItem]:
    """
    Fetch a URL and verify the snippet exists.
    
    Args:
        url: URL to fetch
        expected_snippet: Snippet expected to be on the page
        
    Returns:
        Tuple of (verified, evidence_item)
    """
    html, error = await fetch_page(url)
    
    if error:
        return False, EvidenceItem(
            url=url,
            snippet=expected_snippet,
            locator=f"error: {error}"
        )
    
    found, locator = verify_snippet_in_page(html, expected_snippet)
    
    if not found:
        # Try to find a CSS locator anyway
        css_locator = find_element_with_text(html, expected_snippet)
        if css_locator:
            locator = f"css: {css_locator}"
    
    return found, EvidenceItem(
        url=url,
        snippet=expected_snippet,
        locator=locator if found else "not_found"
    )


def extract_links_from_page(html: str, base_url: str) -> list[dict]:
    """
    Extract all links from a page.
    
    Args:
        html: Raw HTML content
        base_url: Base URL for resolving relative links
        
    Returns:
        List of {href, text, context} dictionaries
    """
    if not html:
        return []
    
    soup = BeautifulSoup(html, "lxml")
    parsed_base = urlparse(base_url)
    links = []
    
    for a in soup.find_all("a", href=True):
        href = a.get("href", "")
        text = a.get_text(strip=True)
        
        # Skip empty or javascript links
        if not href or href.startswith("javascript:") or href == "#":
            continue
        
        # Resolve relative URLs
        if href.startswith("/"):
            href = f"{parsed_base.scheme}://{parsed_base.netloc}{href}"
        elif not href.startswith("http"):
            href = f"{parsed_base.scheme}://{parsed_base.netloc}/{href}"
        
        # Get context (surrounding text)
        parent = a.parent
        context = parent.get_text(strip=True)[:200] if parent else ""
        
        links.append({
            "href": href,
            "text": text,
            "context": context
        })
    
    return links


def extract_emails_from_page(html: str) -> list[str]:
    """
    Extract all email addresses from a page.
    
    Args:
        html: Raw HTML content
        
    Returns:
        List of email addresses found
    """
    if not html:
        return []
    
    text = extract_text_from_html(html)
    
    # Also check href="mailto:" links
    soup = BeautifulSoup(html, "lxml")
    mailto_links = []
    for a in soup.find_all("a", href=True):
        href = a.get("href", "")
        if href.startswith("mailto:"):
            email = href[7:].split("?")[0]  # Remove query params
            mailto_links.append(email.lower())
    
    # Find emails in text
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    text_emails = re.findall(pattern, text)
    
    # Combine and dedupe
    all_emails = list(set(mailto_links + [e.lower() for e in text_emails]))
    
    # Filter out common false positives
    filtered = []
    for email in all_emails:
        if any(email.endswith(ext) for ext in ['.png', '.jpg', '.gif', '.svg', '.webp']):
            continue
        filtered.append(email)
    
    return filtered


def extract_domain(url: str) -> str:
    """
    Extract domain from URL.
    
    Args:
        url: URL to parse
        
    Returns:
        Domain string
    """
    if not url:
        return ""
    
    # Handle cases where URL doesn't have scheme
    if not url.startswith("http"):
        url = "https://" + url
    
    parsed = urlparse(url)
    domain = parsed.netloc
    
    # Remove www prefix
    if domain.startswith("www."):
        domain = domain[4:]
    
    return domain

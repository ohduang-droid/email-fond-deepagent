"""
Enhanced search utilities for Contact SOP

Improved search strategies for finding contact information.
"""

from typing import Optional
from tavily import TavilyClient

from deep_research.contact_sop.logger import get_logger


def search_for_email_on_domain(domain: str, person_name: str = "") -> list[dict]:
    """
    Dedicated email search on a specific domain.
    
    Uses advanced search depth and multiple query strategies to find emails.
    
    Args:
        domain: Domain to search (e.g., "socialcapital.com")
        person_name: Optional person name to include in search
        
    Returns:
        List of search results
    """
    logger = get_logger()
    client = TavilyClient()
    
    # Multiple search strategies
    queries = [
        f'site:{domain} email contact',
        f'site:{domain} "@{domain}"',
        f'site:{domain} contact us',
        f'site:{domain} press media contact',
    ]
    
    if person_name:
        queries.insert(0, f'site:{domain} "{person_name}" email')
    
    all_results = []
    seen_urls = set()
    
    for query in queries:
        logger.info(f"Email search: {query}")
        try:
            response = client.search(
                query=query,
                max_results=5,
                search_depth="advanced",  # Use advanced for better content extraction
                include_raw_content=True,
            )
            
            for item in response.get("results", []):
                url = item.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append({
                        "url": url,
                        "title": item.get("title", ""),
                        "content": item.get("content", ""),
                        "raw_content": item.get("raw_content", ""),
                    })
        except Exception as e:
            logger.warning(f"Email search failed for query '{query}': {e}")
            continue
    
    logger.info(f"Found {len(all_results)} unique pages with potential email info")
    return all_results


def search_contact_pages(domain: str, company_name: str = "") -> list[dict]:
    """
    Search for contact/about/team/press pages on a domain.
    
    Args:
        domain: Domain to search
        company_name: Optional company name
        
    Returns:
        List of search results prioritized by page type
    """
    logger = get_logger()
    client = TavilyClient()
    
    # Prioritized page types
    page_types = [
        "contact",
        "about",
        "team", 
        "press",
        "media",
        "leadership",
    ]
    
    all_results = []
    seen_urls = set()
    
    for page_type in page_types:
        query = f'site:{domain} {page_type}'
        if company_name:
            query = f'{company_name} site:{domain} {page_type}'
        
        logger.info(f"Searching for {page_type} page: {query}")
        
        try:
            response = client.search(
                query=query,
                max_results=3,
                search_depth="advanced",
                include_raw_content=True,
            )
            
            for item in response.get("results", []):
                url = item.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append({
                        "url": url,
                        "title": item.get("title", ""),
                        "content": item.get("content", ""),
                        "raw_content": item.get("raw_content", ""),
                        "page_type": page_type,  # Track which type of page this is
                    })
        except Exception as e:
            logger.warning(f"Search failed for {page_type} page: {e}")
            continue
    
    logger.info(f"Found {len(all_results)} contact-related pages")
    return all_results


def search_with_advanced_depth(query: str, max_results: int = 5, include_domains: list[str] = None) -> list[dict]:
    """
    Search with advanced depth for better content extraction.
    
    Args:
        query: Search query
        max_results: Maximum results
        include_domains: Optional list of domains to focus on
        
    Returns:
        List of search results
    """
    client = TavilyClient()
    
    try:
        params = {
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_raw_content": True,
        }
        
        if include_domains:
            params["include_domains"] = include_domains
        
        response = client.search(**params)
        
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

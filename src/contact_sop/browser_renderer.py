"""
Browser Renderer for Contact SOP

Uses Playwright to render JavaScript-heavy pages like X/Twitter and LinkedIn.
"""

import asyncio
from typing import Optional, Tuple, List
from urllib.parse import urlparse

from deep_research.contact_sop.logger import get_logger


# ===== CONFIGURATION =====

BROWSER_TIMEOUT = 30000  # 30 seconds
NAVIGATION_TIMEOUT = 20000  # 20 seconds
PAGE_LOAD_WAIT = 2000  # Wait 2 seconds after load for dynamic content


# ===== LAZY PLAYWRIGHT IMPORT =====

_playwright = None
_browser = None


async def _get_browser():
    """Get or create browser instance (lazy initialization)."""
    global _playwright, _browser
    
    if _browser is None:
        try:
            from playwright.async_api import async_playwright
            _playwright = await async_playwright().start()
            _browser = await _playwright.chromium.launch(
                headless=True,
                args=[
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--disable-dev-shm-usage',
                    '--disable-accelerated-2d-canvas',
                    '--no-first-run',
                    '--no-zygote',
                    '--disable-gpu'
                ]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to launch browser: {e}. Run 'playwright install chromium' to install.")
    
    return _browser


async def close_browser():
    """Close browser instance."""
    global _playwright, _browser
    
    if _browser:
        await _browser.close()
        _browser = None
    
    if _playwright:
        await _playwright.stop()
        _playwright = None


# ===== RENDERING FUNCTIONS =====

async def render_page(
    url: str,
    wait_for_selector: Optional[str] = None,
    wait_time: int = PAGE_LOAD_WAIT
) -> Tuple[Optional[str], Optional[str]]:
    """
    Render a JavaScript page using Playwright.
    
    Args:
        url: URL to render
        wait_for_selector: Optional CSS selector to wait for
        wait_time: Additional wait time after load (ms)
    
    Returns:
        Tuple of (html_content, error_message)
    """
    logger = get_logger()
    logger.info(f"🌐 Browser rendering: {url}")
    
    try:
        browser = await _get_browser()
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080}
        )
        
        page = await context.new_page()
        
        # Navigate to page
        await page.goto(url, wait_until="networkidle", timeout=NAVIGATION_TIMEOUT)
        
        # Wait for specific selector if provided
        if wait_for_selector:
            try:
                await page.wait_for_selector(wait_for_selector, timeout=5000)
            except:
                pass  # Continue even if selector not found
        
        # Additional wait for dynamic content
        await asyncio.sleep(wait_time / 1000)
        
        # Get page content
        html = await page.content()
        
        await context.close()
        
        logger.info(f"✅ Rendered {len(html)} bytes from {url}")
        return html, None
        
    except Exception as e:
        logger.error(f"Browser render failed: {e}")
        return None, str(e)


async def render_x_profile(x_url: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Render an X/Twitter profile page.
    
    Args:
        x_url: X profile URL
    
    Returns:
        Tuple of (html_content, error_message)
    """
    # X-specific: wait for tweets to load
    return await render_page(
        x_url,
        wait_for_selector='[data-testid="tweet"]',
        wait_time=3000
    )


async def render_linkedin_profile(linkedin_url: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Render a LinkedIn profile page.
    Note: LinkedIn heavily blocks scrapers, this may not work well.
    
    Args:
        linkedin_url: LinkedIn profile URL
    
    Returns:
        Tuple of (html_content, error_message)
    """
    return await render_page(
        linkedin_url,
        wait_for_selector='.pv-top-card',
        wait_time=2000
    )


async def render_contact_page(url: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Render a contact/about page that may have dynamic content.
    
    Args:
        url: Page URL
    
    Returns:
        Tuple of (html_content, error_message)
    """
    return await render_page(
        url,
        wait_for_selector='form, [href^="mailto:"], .team, .contact',
        wait_time=2000
    )


# ===== UTILITY FUNCTIONS =====

def should_use_browser(url: str) -> bool:
    """
    Determine if a URL should be rendered with browser.
    
    Returns True for:
    - X/Twitter URLs
    - LinkedIn URLs
    - Known JavaScript-heavy sites
    """
    parsed = urlparse(url.lower())
    domain = parsed.netloc
    
    # Sites that require JavaScript rendering
    js_required = [
        "x.com",
        "twitter.com",
        "linkedin.com",
        "facebook.com",
        "instagram.com",
    ]
    
    return any(site in domain for site in js_required)


async def smart_fetch(url: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Smart fetch: use browser if needed, otherwise use httpx.
    
    Args:
        url: URL to fetch
    
    Returns:
        Tuple of (html_content, error_message)
    """
    if should_use_browser(url):
        return await render_page(url)
    else:
        # Fall back to regular HTTP fetch
        from deep_research.contact_sop.evidence_verifier import fetch_page
        return await fetch_page(url)


# ===== BATCH RENDERING =====

async def render_pages(urls: List[str], max_concurrent: int = 3) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """
    Render multiple pages concurrently.
    
    Args:
        urls: List of URLs to render
        max_concurrent: Maximum concurrent renders
    
    Returns:
        List of (url, html_content, error_message) tuples
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def render_with_limit(url: str):
        async with semaphore:
            html, error = await render_page(url)
            return url, html, error
    
    tasks = [render_with_limit(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions
    final_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            final_results.append((urls[i], None, str(result)))
        else:
            final_results.append(result)
    
    return final_results

"""
Step Executors for Contact SOP

Each step executor handles a specific platform/source for finding contact information.
Step 1: LinkedIn
Step 2: Substack
Step 3: X (Twitter)
Step 4: Website
Step 5: Email Guess
"""

import json
import asyncio
from abc import ABC, abstractmethod
from typing import Optional, Tuple

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from deep_research.contact_sop.state import ContactSOPState, StepResult
from deep_research.contact_sop.schemas import (
    PersonInfo, ContactInfo, ProfileLinks, DirectReach, EmailInfo,
    EvidenceItem, EmailCandidate
)
from deep_research.contact_sop.role_normalizer import normalize_role
from deep_research.contact_sop.email_classifier import (
    classify_email, is_bucket_email, generate_email_candidates, extract_email_from_text
)
from deep_research.contact_sop.evidence_verifier import (
    fetch_page, verify_snippet_in_page, extract_emails_from_page,
    extract_links_from_page, extract_text_from_html, extract_domain
)
from deep_research.contact_sop.utils import (
    search_linkedin, search_x, search_substack, search_general,
    is_linkedin_profile, is_x_profile, extract_linkedin_name, extract_x_handle,
    build_search_query_for_newsletter, extract_name_from_text, extract_role_from_text
)
from deep_research.contact_sop.prompts import (
    person_identification_prompt, role_extraction_prompt,
    contact_extraction_prompt, substack_author_prompt
)
from deep_research.contact_sop.logger import get_logger


# ===== CONFIGURATION =====

_extraction_model = None

def get_extraction_model():
    """Get or create extraction model (lazy initialization)."""
    global _extraction_model
    if _extraction_model is None:
        # Use gpt-4o-mini for content extraction
        _extraction_model = init_chat_model(model="openai:gpt-4o-mini")
    return _extraction_model


# ===== BASE EXECUTOR =====

class BaseStepExecutor(ABC):
    """Base class for step executors."""
    
    step_num: int = 0
    step_name: str = ""
    
    @abstractmethod
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute this step and return results."""
        pass
    
    def _create_empty_result(self, error: Optional[str] = None) -> StepResult:
        """Create an empty result."""
        return StepResult(
            step_num=self.step_num,
            success=False,
            person=None,
            contact=None,
            evidence=[],
            domain_found=None,
            error=error
        )
    
    async def _extract_with_llm(self, prompt: str, content: str, url: str, **kwargs) -> dict:
        """Use LLM to extract structured information."""
        formatted_prompt = prompt.format(
            content=content[:15000],  # Limit content length
            url=url,
            **kwargs
        )
        
        try:
            response = await get_extraction_model().ainvoke([HumanMessage(content=formatted_prompt)])
            
            # Parse JSON from response
            response_text = response.content
            
            # Try to extract JSON from the response
            if "```json" in response_text:
                json_match = response_text.split("```json")[1].split("```")[0]
                return json.loads(json_match)
            elif "{" in response_text:
                # Find the JSON object
                start = response_text.index("{")
                end = response_text.rindex("}") + 1
                return json.loads(response_text[start:end])
            
            return {}
            
        except Exception as e:
            return {"error": str(e)}


# ===== STEP 1: LINKEDIN =====

class LinkedInExecutor(BaseStepExecutor):
    """Step 1: Search LinkedIn for person with allowed role."""
    
    step_num = 1
    step_name = "linkedin"
    
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute LinkedIn search step."""
        logger = get_logger()
        logger.step_start(1, "LinkedIn Search")
        
        target = state["target"]
        
        # Get domain from state (set by Step 0)
        domain = state.get("verified_domain", "")
        
        # Build search query with domain context
        query = build_search_query_for_newsletter(
            newsletter_name=target.newsletter_name,
            company_name=target.company_name,
            role_keywords=["founder", "CEO", "head of growth", "partnerships"],
            domain=domain
        )
        
        logger.search(query, "LinkedIn")
        
        # Search LinkedIn
        results = search_linkedin(query, max_results=5)
        
        if not results or "error" in results[0]:
            error_msg = results[0].get("error", "Unknown error") if results else "No results"
            logger.error(f"LinkedIn search failed: {error_msg}")
            logger.step_result(False, "Search failed")
            return self._create_empty_result("LinkedIn search failed")
        
        # Filter for profiles
        profile_results = [r for r in results if is_linkedin_profile(r.get("url", ""))]
        logger.search_results(len(profile_results), "LinkedIn profiles")
        
        if not profile_results:
            logger.warning("No LinkedIn profiles found in results")
            logger.step_result(False, "No profiles found")
            return self._create_empty_result("No LinkedIn profiles found")
        
        # Process each result in parallel
        tasks = [self._process_linkedin_result(r, target) for r in profile_results]
        processed = await asyncio.gather(*tasks)
        
        # Find the best result
        for result in processed:
            if result and result.get("success"):
                person = result["person"]
                contact = result["contact"]
                evidence = result["evidence"]
                company_domain = result.get("company_domain", "")
                
                logger.person_found(person.full_name, person.role_original, person.role_allowed)
                logger.contact_found("LinkedIn DM", person.profile_links.linkedin)
                
                if company_domain:
                    logger.info(f"📍 Company domain from LinkedIn: {company_domain}")
                
                logger.step_result(True, f"Found {person.full_name} with allowed role")
                
                return StepResult(
                    step_num=self.step_num,
                    success=True,
                    person=person,
                    contact=contact,
                    evidence=evidence,
                    domain_found=company_domain or None,  # Use company domain from LinkedIn
                    error=None
                )
        
        logger.step_result(False, "No valid matches with allowed roles")
        return self._create_empty_result("No valid LinkedIn matches found")
    
    async def _process_linkedin_result(self, result: dict, target) -> Optional[dict]:
        """Process a single LinkedIn search result."""
        logger = get_logger()
        url = result.get("url", "")
        content = result.get("raw_content") or result.get("content", "")
        
        if not url or not content:
            return None
        
        logger.processing(url)
        
        # Fetch actual page for verification
        html, error = await fetch_page(url)
        if error:
            logger.warning(f"Failed to fetch page: {error}, using search result content")
            html = content
        
        text = extract_text_from_html(html) if html else content
        
        # Extract person info using LLM
        logger.llm_extraction("role_extraction")
        extraction = await self._extract_with_llm(
            role_extraction_prompt,
            text,
            url,
            name=extract_linkedin_name(url) or "Unknown"
        )
        
        if not extraction or extraction.get("error"):
            logger.warning(f"LLM extraction failed for {url}")
            return None
        
        role_original = extraction.get("role_original", "")
        role_normalized, role_allowed = normalize_role(role_original)
        
        if not role_allowed:
            logger.info(f"Role not allowed: {role_original}")
            return None
        
        # Extract company domain from LLM extraction
        company_domain = extraction.get("organization_domain", "")
        organization = extraction.get("organization", "")
        
        # Clean up domain (remove http://, www., etc)
        if company_domain:
            company_domain = company_domain.lower().strip()
            if company_domain.startswith("http"):
                company_domain = extract_domain(company_domain)
            if company_domain.startswith("www."):
                company_domain = company_domain[4:]
            logger.info(f"📍 Extracted company domain: {company_domain} ({organization})")
        
        # Build person info
        person = PersonInfo(
            full_name=extraction.get("name") or extract_linkedin_name(url) or "",
            role_original=role_original,
            role_normalized=role_normalized,
            role_allowed=role_allowed,
            profile_links=ProfileLinks(linkedin=url)
        )
        
        # Check for DM capability (LinkedIn requires connection usually)
        contact = ContactInfo(
            direct_reach=DirectReach(
                has_person_dm_path=True,  # LinkedIn profiles can receive connection requests
                dm_platform="linkedin",
                dm_url=url
            ),
            email=EmailInfo(),
            email_candidates=[]
        )
        
        # Build evidence
        evidence = [
            EvidenceItem(
                url=url,
                snippet=extraction.get("evidence_snippet", role_original)[:500],
                locator="linkedin_profile"
            )
        ]
        
        return {
            "success": True,
            "person": person,
            "contact": contact,
            "evidence": evidence,
            "company_domain": company_domain,  # Pass domain to caller
            "organization": organization
        }


# ===== STEP 2: SUBSTACK =====

class SubstackExecutor(BaseStepExecutor):
    """Step 2: Search Substack for author and external links."""
    
    step_num = 2
    step_name = "substack"
    
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute Substack search step."""
        logger = get_logger()
        logger.step_start(2, "Substack Search")
        
        target = state["target"]
        
        # First, try to get the about page from the newsletter URL
        domain_found = None
        
        if target.newsletter_url and "substack.com" in target.newsletter_url:
            # Try about page
            base_url = target.newsletter_url.rstrip("/")
            about_url = f"{base_url}/about"
            
            html, error = await fetch_page(about_url)
            if html:
                result = await self._process_substack_page(about_url, html, target)
                if result and result.get("success"):
                    return StepResult(
                        step_num=self.step_num,
                        success=True,
                        person=result["person"],
                        contact=result["contact"],
                        evidence=result["evidence"],
                        domain_found=result.get("domain_found"),
                        error=None
                    )
        
        # Fall back to search
        query = f'"{target.newsletter_name}" author OR founder'
        logger.search(query, "Substack")
        results = search_substack(query, max_results=5)
        
        if not results or "error" in results[0]:
            logger.step_result(False, "Substack search failed")
            return self._create_empty_result("Substack search failed")
        
        for r in results:
            url = r.get("url", "")
            content = r.get("raw_content") or r.get("content", "")
            
            if not url:
                continue
            
            html, _ = await fetch_page(url)
            result = await self._process_substack_page(url, html or content, target)
            
            if result and result.get("success"):
                return StepResult(
                    step_num=self.step_num,
                    success=True,
                    person=result["person"],
                    contact=result["contact"],
                    evidence=result["evidence"],
                    domain_found=result.get("domain_found"),
                    error=None
                )
        
        logger.step_result(False, "No valid Substack matches found")
        return self._create_empty_result("No valid Substack matches found")
    
    async def _process_substack_page(self, url: str, html: str, target) -> Optional[dict]:
        """Process a Substack page."""
        logger = get_logger()
        
        if not html:
            return None
        
        logger.processing(url)
        text = extract_text_from_html(html)
        
        # Extract using LLM
        logger.llm_extraction("substack_author")
        extraction = await self._extract_with_llm(
            substack_author_prompt,
            text,
            url
        )
        
        if not extraction or extraction.get("error"):
            return None
        
        author_info = extraction.get("author", {})
        if not author_info.get("name"):
            return None
        
        # Check external links for domain
        external_links = extraction.get("external_links", [])
        domain_found = None
        linkedin_url = ""
        x_url = ""
        website_url = ""
        
        for link in external_links:
            link_url = link.get("url", "")
            platform = link.get("platform", "").lower()
            
            if platform == "linkedin" or "linkedin.com" in link_url:
                linkedin_url = link_url
            elif platform == "x" or "x.com" in link_url or "twitter.com" in link_url:
                x_url = link_url
            elif platform == "website" or (platform == "other" and "." in link_url):
                website_url = link_url
                domain_found = extract_domain(link_url)
        
        # Determine role
        is_founder = author_info.get("is_founder", False)
        role_original = "Founder" if is_founder else "Author"
        role_normalized, role_allowed = normalize_role(role_original)
        
        if not role_allowed:
            # Author alone might not be in allowed list, but if they're the owner...
            role_allowed = is_founder
            if is_founder:
                role_normalized = "founder_ceo"
        
        person = PersonInfo(
            full_name=author_info.get("name", ""),
            role_original=role_original,
            role_normalized=role_normalized,
            role_allowed=role_allowed,
            profile_links=ProfileLinks(
                linkedin=linkedin_url,
                x=x_url,
                substack=url,
                website=website_url
            )
        )
        
        # Check for email
        contact_info = extraction.get("contact", {})
        email_found = contact_info.get("email_found", "")
        
        # Handle LLM returning invalid strings
        invalid_email_strings = ["none", "null", "n/a", "false", "true", "no", "yes", 
                                 "not found", "not available", "not provided", "no email",
                                 "no personal email", "no personal email found"]
        if email_found and (email_found.lower() in invalid_email_strings or "@" not in email_found):
            email_found = ""
        
        is_system_email = contact_info.get("is_substack_system_email", True)
        
        logger.info(f"Email found: '{email_found}', is_system: {is_system_email}")
        
        email_type, is_bucket = classify_email(email_found) if email_found and not is_system_email else ("unknown", False)
        
        contact = ContactInfo(
            direct_reach=DirectReach(
                has_person_dm_path=bool(linkedin_url or x_url),
                dm_platform="linkedin" if linkedin_url else ("x" if x_url else "none"),
                dm_url=linkedin_url or x_url or ""
            ),
            email=EmailInfo(
                email_found=email_found if (email_found and not is_system_email) else "",
                email_type=email_type,
                is_bucket_disallowed=is_bucket
            ),
            email_candidates=[]
        )
        
        evidence = [
            EvidenceItem(
                url=url,
                snippet=author_info.get("bio_snippet", "")[:500] or author_info.get("evidence", "")[:500],
                locator="substack_about"
            )
        ]
        
        # Only return success if we found a person-level email (not just DM or role)
        has_person_email = bool(email_found and not is_system_email and email_type == "person" and not is_bucket)
        
        if has_person_email:
            logger.contact_found("Person Email", email_found)
        if role_allowed:
            logger.person_found(person.full_name, person.role_original, role_allowed)
        
        logger.info(f"Substack result: person_email={has_person_email}, role_allowed={role_allowed}")
        
        return {
            "success": has_person_email,  # Only success if we have person email
            "person": person,
            "contact": contact,
            "evidence": evidence,
            "domain_found": domain_found
        }


# ===== STEP 3: X (TWITTER) =====

class XExecutor(BaseStepExecutor):
    """Step 3: Search X for identity confirmation and contact info."""
    
    step_num = 3
    step_name = "x"
    
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute X/Twitter search step."""
        logger = get_logger()
        logger.step_start(3, "X/Twitter Search")
        
        target = state["target"]
        
        # Use existing person info if available
        existing_person = state.get("person")
        
        query = target.newsletter_name
        if existing_person and existing_person.full_name:
            query = f'"{existing_person.full_name}" {target.newsletter_name}'
        
        logger.search(query, "X/Twitter")
        results = search_x(query, max_results=5)
        
        if not results or "error" in results[0]:
            logger.step_result(False, "X search failed")
            return self._create_empty_result("X search failed")
        
        for r in results:
            url = r.get("url", "")
            content = r.get("raw_content") or r.get("content", "")
            
            if not is_x_profile(url):
                continue
            
            # Fetch the profile page
            html, _ = await fetch_page(url)
            text = extract_text_from_html(html) if html else content
            
            # Look for email in bio
            emails = extract_email_from_text(text)
            person_email = None
            for email in emails:
                email_type, is_bucket = classify_email(email)
                if email_type == "person" and not is_bucket:
                    person_email = email
                    break
            
            # Extract any external links (link-in-bio)
            links = extract_links_from_page(html, url) if html else []
            website_url = ""
            domain_found = None
            
            for link in links:
                href = link.get("href", "")
                # Look for personal website links
                if href and "t.co" not in href and "twitter.com" not in href and "x.com" not in href:
                    if not any(s in href.lower() for s in ["facebook", "instagram", "youtube", "tiktok"]):
                        website_url = href
                        domain_found = extract_domain(href)
                        break
            
            # Build or update person info
            handle = extract_x_handle(url)
            
            if existing_person:
                person = PersonInfo(
                    full_name=existing_person.full_name,
                    role_original=existing_person.role_original,
                    role_normalized=existing_person.role_normalized,
                    role_allowed=existing_person.role_allowed,
                    profile_links=ProfileLinks(
                        linkedin=existing_person.profile_links.linkedin,
                        x=url,
                        substack=existing_person.profile_links.substack,
                        website=website_url or existing_person.profile_links.website
                    )
                )
            else:
                # Try to extract name from profile
                name = extract_name_from_text(text) or handle or ""
                role = extract_role_from_text(text) or ""
                role_normalized, role_allowed = normalize_role(role)
                
                person = PersonInfo(
                    full_name=name,
                    role_original=role,
                    role_normalized=role_normalized,
                    role_allowed=role_allowed,
                    profile_links=ProfileLinks(x=url, website=website_url)
                )
            
            # Contact info
            contact = ContactInfo(
                direct_reach=DirectReach(
                    has_person_dm_path=True,  # X profiles can receive DMs if open
                    dm_platform="x",
                    dm_url=url
                ),
                email=EmailInfo(
                    email_found=person_email or "",
                    email_type="person" if person_email else "unknown",
                    is_bucket_disallowed=False
                ),
                email_candidates=[]
            )
            
            evidence = [
                EvidenceItem(
                    url=url,
                    snippet=text[:300] if text else f"X profile: @{handle}",
                    locator="x_profile"
                )
            ]
            
            # Success if we found person email or have DM path with allowed role
            success = bool(person_email) or (person.role_allowed and contact.direct_reach.has_person_dm_path)
            
            if success:
                return StepResult(
                    step_num=self.step_num,
                    success=True,
                    person=person,
                    contact=contact,
                    evidence=evidence,
                    domain_found=domain_found,
                    error=None
                )
        
        logger.step_result(False, "No valid X matches found")
        return self._create_empty_result("No valid X matches found")


# ===== STEP 4: WEBSITE =====

class WebsiteExecutor(BaseStepExecutor):
    """Step 4: Search official website for team/about info."""
    
    step_num = 4
    step_name = "website"
    
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute website search step."""
        logger = get_logger()
        logger.step_start(4, "Website Search")
        
        target = state["target"]
        existing_person = state.get("person")
        verified_domain = state.get("verified_domain")
        
        # If we have a verified domain, do targeted email search
        if verified_domain and existing_person and existing_person.full_name:
            logger.info(f"Performing targeted email search on {verified_domain}")
            email_result = await self._search_for_email(verified_domain, existing_person.full_name, target)
            if email_result and email_result.get("success"):
                logger.step_result(True, f"Found person email on {verified_domain}")
                return StepResult(
                    step_num=self.step_num,
                    success=True,
                    person=email_result["person"],
                    contact=email_result["contact"],
                    evidence=email_result["evidence"],
                    domain_found=verified_domain,
                    error=None
                )
        
        # Try to find official website
        query = f'"{target.newsletter_name}" site OR about OR team'
        if target.company_name:
            query = f'{target.company_name} about OR team'
        
        logger.search(query, "General Web")
        results = search_general(query, max_results=5)
        
        if not results or "error" in results[0]:
            logger.step_result(False, "Website search failed")
            return self._create_empty_result("Website search failed")
        
        # Filter for likely official pages
        target_pages = []
        for r in results:
            url = r.get("url", "").lower()
            # Skip social media and known platforms
            if any(s in url for s in ["linkedin.com", "x.com", "twitter.com", "facebook.com", "substack.com"]):
                continue
            # Prefer about/team/contact/press pages
            if any(s in url for s in ["/about", "/team", "/press", "/contact", "/media", "/leadership"]):
                target_pages.append(r)
        
        if not target_pages:
            target_pages = results[:3]  # Fall back to top results
        
        # Also search specifically for contact pages if we have a domain
        if verified_domain:
            logger.info(f"Searching for contact pages on {verified_domain}")
            contact_query = f'site:{verified_domain} (contact OR press OR media)'
            contact_results = search_general(contact_query, max_results=5)
            for r in contact_results:
                if r.get("url") and r not in target_pages:
                    target_pages.append(r)
        
        logger.info(f"Processing {len(target_pages)} pages for contact info")
        
        for r in target_pages:
            url = r.get("url", "")
            if not url:
                continue
            
            logger.processing(url)
            html, error = await fetch_page(url)
            if error or not html:
                logger.warning(f"Failed to fetch {url}")
                continue
            
            text = extract_text_from_html(html)
            domain_found = extract_domain(url)
            
            # First, try to extract emails directly from the page
            emails_on_page = extract_emails_from_page(html)
            logger.info(f"Found {len(emails_on_page)} emails on page")
            
            # Check if any are person-level emails
            for email in emails_on_page:
                email_type, is_bucket = classify_email(email)
                
                if email_type == "person" and not is_bucket and existing_person:
                    logger.contact_found("Person Email", email)
                    
                    contact = ContactInfo(
                        direct_reach=DirectReach(),
                        email=EmailInfo(
                            email_found=email,
                            email_type=email_type,
                            is_bucket_disallowed=is_bucket
                        ),
                        email_candidates=[]
                    )
                    
                    evidence = [
                        EvidenceItem(
                            url=url,
                            snippet=f"Found email {email} on contact page",
                            locator="website_contact"
                        )
                    ]
                    
                    logger.step_result(True, f"Found person email: {email}")
                    return StepResult(
                        step_num=self.step_num,
                        success=True,
                        person=existing_person,
                        contact=contact,
                        evidence=evidence,
                        domain_found=domain_found,
                        error=None
                    )
            
            # If no direct email, try LLM extraction for person info
            logger.llm_extraction("person_identification")
            extraction = await self._extract_with_llm(
                person_identification_prompt,
                text,
                url,
                newsletter_name=target.newsletter_name,
                company_name=target.company_name or target.newsletter_name
            )
            
            if not extraction or extraction.get("error"):
                continue
            
            people = extraction.get("people", [])
            
            for p in people:
                name = p.get("full_name", "")
                role = p.get("role", "")
                
                if not name or not role:
                    continue
                
                role_normalized, role_allowed = normalize_role(role)
                
                if not role_allowed:
                    continue
                
                # Check for email
                email = p.get("email", "")
                email_type, is_bucket = classify_email(email)
                
                person = PersonInfo(
                    full_name=name,
                    role_original=role,
                    role_normalized=role_normalized,
                    role_allowed=role_allowed,
                    profile_links=ProfileLinks(
                        linkedin=p.get("linkedin", ""),
                        x=p.get("x_handle", ""),
                        website=url
                    )
                )
                
                contact = ContactInfo(
                    direct_reach=DirectReach(),
                    email=EmailInfo(
                        email_found=email if not is_bucket else "",
                        email_type=email_type,
                        is_bucket_disallowed=is_bucket
                    ),
                    email_candidates=[]
                )
                
                evidence = [
                    EvidenceItem(
                        url=url,
                        snippet=p.get("evidence_snippet", "")[:500],
                        locator="website_team"
                    )
                ]
                
                # Success if we found person-level email
                if email_type == "person" and not is_bucket:
                    logger.person_found(name, role, role_allowed)
                    logger.contact_found("Email", email)
                    logger.step_result(True, f"Found {name} with email")
                    return StepResult(
                        step_num=self.step_num,
                        success=True,
                        person=person,
                        contact=contact,
                        evidence=evidence,
                        domain_found=domain_found,
                        error=None
                    )
                
                # Partial success - found person with role but no person email
                return StepResult(
                    step_num=self.step_num,
                    success=False,  # Not full success without person email
                    person=person,
                    contact=contact,
                    evidence=evidence,
                    domain_found=domain_found,
                    error=None
                )
        
        logger.step_result(False, "No valid website matches found")
        return self._create_empty_result("No valid website matches found")
    
    async def _search_for_email(self, domain: str, person_name: str, target) -> Optional[dict]:
        """Dedicated email search on domain."""
        logger = get_logger()
        
        # Search for contact pages with emails
        queries = [
            f'site:{domain} "{person_name}" email',
            f'site:{domain} contact "@{domain}"',
            f'site:{domain} press media contact',
        ]
        
        for query in queries:
            logger.info(f"Email search: {query}")
            results = search_general(query, max_results=3)
            
            for r in results:
                url = r.get("url", "")
                if not url:
                    continue
                
                html, _ = await fetch_page(url)
                if not html:
                    continue
                
                # Extract emails from page
                emails = extract_emails_from_page(html)
                
                for email in emails:
                    email_type, is_bucket = classify_email(email)
                    
                    if email_type == "person" and not is_bucket:
                        logger.contact_found("Person Email", email)
                        return {
                            "success": True,
                            "person": None,  # Will use existing person
                            "contact": ContactInfo(
                                direct_reach=DirectReach(),
                                email=EmailInfo(
                                    email_found=email,
                                    email_type=email_type,
                                    is_bucket_disallowed=is_bucket
                                ),
                                email_candidates=[]
                            ),
                            "evidence": [
                                EvidenceItem(
                                    url=url,
                                    snippet=f"Found email {email}",
                                    locator="website_email_search"
                                )
                            ]
                        }
        
        return None


# ===== STEP 5: EMAIL GUESS =====

class EmailGuessExecutor(BaseStepExecutor):
    """Step 5: Generate email candidates based on name + domain."""
    
    step_num = 5
    step_name = "email_guess"
    
    async def execute(self, state: ContactSOPState) -> StepResult:
        """Execute email guess step."""
        logger = get_logger()
        logger.step_start(5, "Email Guess")
        
        person = state.get("person")
        existing_contact = state.get("contact", ContactInfo())
        
        # If we already have a person email, skip guessing
        if existing_contact.email.email_type == "person" and existing_contact.email.email_found:
            logger.info(f"Already have person email: {existing_contact.email.email_found}")
            logger.step_result(True, "Using existing person email")
            return StepResult(
                step_num=self.step_num,
                success=True,
                person=person,
                contact=existing_contact,
                evidence=[],
                domain_found=state.get("verified_domain"),
                error=None
            )
        
        if not person or not person.full_name:
            logger.step_result(False, "No person identified")
            return self._create_empty_result("No person identified for email guess")
        
        if not person.role_allowed:
            logger.step_result(False, "Role not allowed")
            return self._create_empty_result("Person role not in allowed list")
        
        # Get verified domain
        domain = state.get("verified_domain")
        domain_confidence = state.get("domain_confidence", "none")
        
        if not domain:
            # Try to extract from input URL as last resort
            target = state.get("target")
            if target and target.newsletter_url:
                domain = extract_domain(target.newsletter_url)
                domain_confidence = "low"
        
        if not domain:
            logger.step_result(False, "No domain available")
            return self._create_empty_result("No domain available for email guess")
        
        # Generate candidates
        candidates = generate_email_candidates(
            person.full_name,
            domain,
            domain_confidence
        )
        
        if not candidates:
            logger.step_result(False, "Could not generate candidates")
            return self._create_empty_result("Could not generate email candidates")
        
        logger.info(f"Generated {len(candidates)} email candidates for {person.full_name}")
        
        # Verify candidates using Hunter.io
        verified_candidates = await self._verify_candidates_with_hunter(candidates, logger)
        
        # Find best verified email
        best_email = None
        best_score = 0
        
        for candidate in verified_candidates:
            # Check if this candidate has a verification score
            if hasattr(candidate, 'verification_score') and candidate.verification_score:
                if candidate.verification_score > best_score and candidate.verification_score >= 50:
                    best_score = candidate.verification_score
                    best_email = candidate.email
        
        # Update contact with candidates and best verified email
        contact = existing_contact.model_copy()
        contact.email_candidates = verified_candidates
        
        if best_email:
            logger.contact_found("Verified Email", f"{best_email} (score: {best_score})")
            contact.email = EmailInfo(
                email_found=best_email,
                email_type="person",
                is_bucket_disallowed=False
            )
        
        evidence = [
            EvidenceItem(
                url=f"https://{domain}",
                snippet=f"Email candidates generated for {person.full_name} @ {domain}" + 
                       (f", verified: {best_email}" if best_email else ""),
                locator="email_guess"
            )
        ]
        
        logger.step_result(True, f"Generated {len(verified_candidates)} candidates" + 
                          (f", verified: {best_email}" if best_email else ""))
        
        return StepResult(
            step_num=self.step_num,
            success=True,  # We have candidates with person + allowed role
            person=person,
            contact=contact,
            evidence=evidence,
            domain_found=domain,
            error=None
        )
    
    async def _verify_candidates_with_hunter(
        self, 
        candidates: list[EmailCandidate], 
        logger
    ) -> list[EmailCandidate]:
        """Verify email candidates using Hunter.io API."""
        from deep_research.contact_sop.hunter_api import verify_email, is_hunter_available
        
        if not is_hunter_available():
            logger.warning("Hunter.io not available, skipping verification")
            return candidates
        
        logger.info(f"🔍 Verifying {len(candidates)} email candidates with Hunter.io")
        
        verified_candidates = []
        
        for candidate in candidates:
            logger.info(f"  Verifying: {candidate.email}")
            result, error = await verify_email(candidate.email)
            
            if error:
                logger.warning(f"  ❌ Verification error: {error}")
                verified_candidates.append(candidate)
                continue
            
            # Update candidate with verification info
            if result:
                # Create new candidate with updated confidence
                if result.is_valid:
                    new_confidence = "high"
                    logger.info(f"  ✅ Valid: {candidate.email} (score: {result.score})")
                elif result.status == "accept_all":
                    new_confidence = "med"
                    logger.info(f"  ⚠️ Accept-all: {candidate.email} (score: {result.score})")
                else:
                    new_confidence = "low"
                    logger.info(f"  ❌ Invalid/Unknown: {candidate.email} (status: {result.status})")
                
                # Create updated candidate
                updated_candidate = EmailCandidate(
                    email=candidate.email,
                    confidence=new_confidence,
                    pattern=candidate.pattern + f" [hunter:{result.status}:{result.score}]"
                )
                # Store verification score as custom attribute
                updated_candidate.verification_score = result.score if result.is_deliverable else 0
                verified_candidates.append(updated_candidate)
            else:
                verified_candidates.append(candidate)
        
        # Sort by verification score (highest first)
        verified_candidates.sort(
            key=lambda c: getattr(c, 'verification_score', 0), 
            reverse=True
        )
        
        return verified_candidates


# ===== EXECUTOR REGISTRY =====

STEP_EXECUTORS = [
    LinkedInExecutor(),
    SubstackExecutor(),
    XExecutor(),
    WebsiteExecutor(),
    EmailGuessExecutor(),
]


def get_executor(step_num: int) -> Optional[BaseStepExecutor]:
    """Get executor for a specific step."""
    for executor in STEP_EXECUTORS:
        if executor.step_num == step_num:
            return executor
    return None

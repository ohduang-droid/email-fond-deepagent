"""
Judgment Controller for Contact SOP

Main orchestrator that executes steps in order, handles stopping conditions,
and produces final judgment.
"""

import asyncio
from typing import Optional, Literal

from langgraph.graph import StateGraph, START, END

from deep_research.contact_sop.state import (
    ContactSOPState, ContactSOPInputState, ContactSOPOutputState,
    StepResult, create_initial_state
)
from deep_research.contact_sop.schemas import (
    TargetInput, ContactSOPOutput, JudgmentResult, PersonInfo, ContactInfo,
    EvidenceCollection, ExecutionTrace, EvidenceItem, ProfileLinks,
    DirectReach, EmailInfo
)
from deep_research.contact_sop.step_executor import (
    STEP_EXECUTORS, get_executor,
    StepResult,
    LinkedInExecutor,
    SubstackExecutor,
    XExecutor,
    WebsiteExecutor,
    HunterEmailDiscoveryExecutor,
    EmailGuessExecutor,
    LeadIQExecutor,
    ContextEnrichmentExecutor
)
from deep_research.contact_sop.s5_scorer import (
    calculate_s5, determine_status, create_judgment, is_qualified_evidence_chain
)
from deep_research.contact_sop.email_classifier import generate_email_candidates
from deep_research.contact_sop.logger import get_logger


# ===== STEP NODES =====

async def _run_executor(executor, state: ContactSOPState) -> dict:
    """Helper to run an executor and process its result."""
    result = await executor.execute(state)
    return _process_step_result(state, result, executor.step_num)

async def step_0_domain_discovery(state: ContactSOPState) -> dict:
    """Execute Step 0: Extract domain from URL and try Hunter Domain Search first.
    
    This is the most direct approach for websites with known domains.
    If Hunter finds verified contacts, we can skip LinkedIn entirely.
    """
    from deep_research.contact_sop.hunter_api import (
        domain_search, filter_decision_makers, is_hunter_available
    )
    from urllib.parse import urlparse
    from deep_research.contact_sop.utils import check_domain_has_mx
    
    logger = get_logger()
    logger.step_start(0, "Domain Discovery + Hunter Search")
    
    # Extract domain from target URL
    target = state.get("target")
    target_url = target.newsletter_url if target else ""
    
    if not target_url:
        logger.warning("No target URL provided")
        return {"step_0_success": False}
    
    # Parse domain from URL
    try:
        parsed = urlparse(target_url)
        domain = parsed.netloc
        if domain.startswith("www."):
            domain = domain[4:]
        
        # Check MX records immediately
        mx_valid = check_domain_has_mx(domain)
        if not mx_valid:
            logger.warning(f"⚠️ Domain {domain} has no MX records. Will not use as verified domain.")
            return {"step_0_success": False} # Do not set verified_domain
            
        # Skip substack domains - they need different handling
        if "substack.com" in domain:
            logger.info(f"Substack detected, skipping Hunter Domain Search")
            # Only return domain if MX valid (checked above)
            return {
                "step_0_success": False,
                "verified_domain": domain,
                "domain_confidence": "high"
            }
        
        logger.info(f"📍 Extracted domain from URL: {domain}")
    except Exception as e:
        logger.warning(f"Failed to parse URL: {e}")
        return {"step_0_success": False}
    
    if not domain:
        return {"step_0_success": False}
    
    # Set verified_domain from URL
    update = {
        "verified_domain": domain,
        "domain_confidence": "high",
        "steps_executed": [0]
    }

    
    # Try Hunter Domain Search
    if not is_hunter_available():
        logger.warning("Hunter.io not available")
        return {**update, "step_0_success": False}
    
    logger.info(f"🎯 Hunter Domain Search for {domain}")
    result, error = await domain_search(domain, limit=10)
    
    if not result or not result.contacts:
        logger.warning(f"Hunter Domain Search: {error or 'No contacts found'}")
        return {**update, "step_0_success": False}
    
    # Filter for decision makers
    matching = filter_decision_makers(result.contacts, max_contacts=5)
    
    if not matching:
        logger.info("Hunter found contacts but none match allowed roles")
        return {**update, "step_0_success": False}
    
    logger.info(f"✅ Hunter found {len(matching)} decision makers")
    
    # Find first verified contact
    for contact in matching:
        logger.info(f"  👤 {contact.full_name} - {contact.position}")
        
        if contact.is_verified and contact.email:
            logger.contact_found("Hunter Verified", contact.email)
            # Pass all matching contacts as candidates
            return _create_step0_success_result(contact, contact.email, domain, matching)
    
    # If no verified, use first contact with email
    for contact in matching:
        if contact.email:
            logger.info(f"Using unverified contact: {contact.full_name} - {contact.email}")
            return _create_step0_success_result(contact, contact.email, domain, matching)
    
    logger.step_result(False, "No valid contacts found")
    return {**update, "step_0_success": False}


def _create_step0_success_result(contact, email: str, domain: str, all_contacts: list = None) -> dict:
    """Create success result from Step 0.
    
    Args:
        contact: The primary contact to use
        email: The verified email
        domain: Company domain
        all_contacts: All matching contacts from Hunter (used as email_candidates)
    """
    from deep_research.contact_sop.role_normalizer import normalize_role
    from deep_research.contact_sop.schemas import EmailCandidate
    
    logger = get_logger()
    
    role_normalized, _ = normalize_role(contact.position or contact.position_raw or "")
    
    person = PersonInfo(
        full_name=contact.full_name,
        role_original=contact.position or contact.position_raw or "",
        role_normalized=role_normalized,
        role_allowed=True,
        profile_links=ProfileLinks(linkedin=contact.linkedin_url or "")
    )
    
    # Build email_candidates from Hunter contacts (no guessing needed)
    email_candidates = []
    if all_contacts:
        for c in all_contacts:
            if c.email and c.is_personal:
                email_candidates.append(EmailCandidate(
                    email=c.email,
                    confidence="high" if c.is_verified else "med",
                    pattern="hunter_verified" if c.is_verified else "hunter_found",
                    verification_score=c.confidence
                ))
    
    contact_info = ContactInfo(
        direct_reach=DirectReach(
            has_person_dm_path=bool(contact.linkedin_url),
            dm_platform="linkedin" if contact.linkedin_url else "none",
            dm_url=contact.linkedin_url or ""
        ),
        email=EmailInfo(
            email_found=email,
            email_type="person",
            is_bucket_disallowed=False
        ),
        email_candidates=email_candidates
    )
    
    evidence = EvidenceCollection(
        step_winner=0,
        role=[],
        contact=[EvidenceItem(
            url="https://hunter.io",
            snippet=f"Found via Hunter Domain Search: {contact.full_name} ({contact.position}) - {email}",
            locator="hunter_domain_search"
        )],
        identity=[]
    )
    
    logger.step_result(True, f"Found verified email: {email}")
    
    return {
        "step_0_success": True,
        "person": person,
        "contact": contact_info,
        "evidence": evidence,
        "verified_domain": domain,
        "domain_confidence": "high",
        "steps_executed": [0]
    }


async def step_1_linkedin(state: ContactSOPState) -> dict:
    """Execute Step 1: LinkedIn search."""
    executor = LinkedInExecutor()
    result = await executor.execute(state)
    
    update = _process_step_result(state, result, 1)
    
    # Track company domain from LinkedIn (highest priority source)
    if result["domain_found"]:
        update["verified_domain"] = result["domain_found"]
        update["domain_confidence"] = "high"  # LinkedIn company domain is very reliable
    
    return update


async def step_1b_leadiq(state: ContactSOPState) -> dict:
    """Execute Step 1b: Hunter Domain Search + LeadIQ contact search.
    
    Priority:
    1. Hunter Domain Search - returns verified emails directly
    2. LeadIQ - if Hunter finds nothing, try LeadIQ + email guessing
    """
    from deep_research.contact_sop.hunter_api import (
        domain_search, filter_decision_makers, is_hunter_available
    )
    from deep_research.contact_sop.leadiq_api import (
        find_decision_makers as leadiq_find_decision_makers, is_leadiq_available
    )
    from deep_research.contact_sop.email_classifier import generate_email_candidates
    from deep_research.contact_sop.hunter_api import verify_email
    from deep_research.contact_sop.utils import is_valid_corporate_domain, check_domain_has_mx
    
    logger = get_logger()
    logger.step_start(15, "Hunter Domain Search + LeadIQ")
    
    domain = state.get("verified_domain")
    
    if not domain:
        logger.warning("No domain from LinkedIn, skipping contact search")
        return {"leadiq_success": False}
    
    # 🆕 优化2: 跳过平台域名 (substack.com, beehiiv.com 等)
    if not is_valid_corporate_domain(domain):
        logger.info(f"⏭️ Skipping Hunter/LeadIQ for platform domain: {domain}")
        return {"leadiq_success": False, "steps_executed": [15]}

    # 🆕 优化6: 检查 MX 记录
    if not check_domain_has_mx(domain):
        logger.warning(f"⚠️ Skipping Hunter/LeadIQ: Domain {domain} has no MX records")
        return {"leadiq_success": False, "steps_executed": [15]}

    
    # ===== STEP 1: Try Hunter Domain Search first =====
    if is_hunter_available():
        logger.info(f"🎯 Step 1: Hunter Domain Search for {domain}")
        
        result, error = await domain_search(domain, limit=10)
        
        if result and result.contacts:
            # Filter for decision makers with verified emails
            matching = filter_decision_makers(result.contacts, max_contacts=10)
            
            if matching:
                logger.info(f"✅ Hunter found {len(matching)} decision makers")
                
                # First, try to find the target person (from LinkedIn search)
                target_person = state.get("person")
                target_name = target_person.full_name.lower() if target_person else ""
                
                target_match = None
                other_matches = []
                
                for contact in matching:
                    logger.info(f"  👤 {contact.full_name} - {contact.position}")
                    
                    # Check if this is the target person
                    contact_name = contact.full_name.lower()
                    if target_name and (target_name in contact_name or contact_name in target_name):
                        target_match = contact
                        logger.info(f"     ⭐ Matched target person!")
                    else:
                        other_matches.append(contact)
                
                # Prioritize target person, then other decision makers
                priority_list = ([target_match] if target_match else []) + other_matches
                
                for contact in priority_list:
                    if contact and contact.is_verified and contact.email:
                        logger.info(f"     Email: {contact.email} (verified: True)")
                        logger.contact_found("Hunter Verified", contact.email)
                        return _create_hunter_success_result(
                            contact=contact,
                            email=contact.email,
                            domain=domain,
                            source="hunter_domain_search"
                        )
                
                # If no verified, return first available email
                for contact in priority_list:
                    if contact and contact.email:
                        logger.info(f"Using contact: {contact.full_name} - {contact.email}")
                        return _create_hunter_success_result(
                            contact=contact,
                            email=contact.email,
                            domain=domain,
                            source="hunter_domain_search_unverified"
                        )
            else:
                logger.info("Hunter found contacts but none match allowed roles")
        else:
            logger.warning(f"Hunter Domain Search: {error or 'No contacts found'}")
    else:
        logger.warning("Hunter.io not available")
    
    # ===== STEP 2: Try LeadIQ as fallback =====
    if is_leadiq_available():
        logger.info(f"🎯 Step 2: LeadIQ Contact Search for {domain}")
        
        contacts, error = await leadiq_find_decision_makers(domain, max_contacts=5)
        
        if contacts:
            logger.info(f"📋 LeadIQ found {len(contacts)} matching contacts")
            
            for contact in contacts:
                logger.info(f"  👤 {contact.name} - {contact.title}")
                
                # Check if LeadIQ has verified email (not hidden)
                if contact.has_verified_email:
                    email = contact.best_verified_email
                    logger.contact_found("LeadIQ Verified", email)
                    return _create_leadiq_success_result(
                        contact=contact,
                        email=email,
                        domain=domain,
                        source="leadiq_verified"
                    )
                
                # Generate and verify email candidates with Hunter
                if contact.first_name and contact.last_name and is_hunter_available():
                    candidates = generate_email_candidates(
                        f"{contact.first_name} {contact.last_name}",
                        domain,
                        "high"
                    )
                    
                    for candidate in candidates[:3]:  # Top 3 patterns
                        logger.info(f"  🔍 Verifying: {candidate.email}")
                        verify_result, err = await verify_email(candidate.email)
                        
                        if verify_result and verify_result.is_valid:
                            logger.contact_found("Verified Email", f"{candidate.email}")
                            return _create_leadiq_success_result(
                                contact=contact,
                                email=candidate.email,
                                domain=domain,
                                source="leadiq_hunter_verified"
                            )
        else:
            logger.warning(f"LeadIQ: {error or 'No contacts found'}")
    else:
        logger.info("LeadIQ not available, skipping")
    
    logger.step_result(False, "No verified emails found via Hunter/LeadIQ")
    return {"leadiq_success": False, "steps_executed": [15]}


def _create_hunter_success_result(contact, email: str, domain: str, source: str) -> dict:
    """Create a success result from Hunter Domain Search."""
    from deep_research.contact_sop.schemas import (
        PersonInfo, ProfileLinks, ContactInfo, DirectReach, EmailInfo, 
        EvidenceCollection, EvidenceItem
    )
    from deep_research.contact_sop.role_normalizer import normalize_role
    
    logger = get_logger()
    
    role_normalized, role_allowed = normalize_role(contact.position or contact.position_raw or "")
    
    person = PersonInfo(
        full_name=contact.full_name,
        role_original=contact.position or contact.position_raw or "",
        role_normalized=role_normalized,
        role_allowed=True,
        profile_links=ProfileLinks(
            linkedin=contact.linkedin_url or ""
        )
    )
    
    contact_info = ContactInfo(
        direct_reach=DirectReach(
            has_person_dm_path=bool(contact.linkedin_url),
            dm_platform="linkedin" if contact.linkedin_url else "none",
            dm_url=contact.linkedin_url or ""
        ),
        email=EmailInfo(
            email_found=email,
            email_type="person",
            is_bucket_disallowed=False
        ),
        email_candidates=[]
    )
    
    evidence = EvidenceCollection(
        step_winner=15,
        role=[],
        contact=[EvidenceItem(
            url="https://hunter.io",
            snippet=f"Found via Hunter: {contact.full_name} ({contact.position}) - {email}",
            locator=source
        )],
        identity=[]
    )
    
    logger.step_result(True, f"Found verified email: {email}")
    
    return {
        "leadiq_success": True,
        "person": person,
        "contact": contact_info,
        "evidence": evidence,
        "verified_domain": domain,
        "domain_confidence": "high",
        "steps_executed": [15]
    }


def _create_leadiq_success_result(contact, email: str, domain: str, source: str) -> dict:
    """Create a success result from LeadIQ path."""
    from deep_research.contact_sop.schemas import (
        PersonInfo, ProfileLinks, ContactInfo, DirectReach, EmailInfo, 
        EvidenceCollection, EvidenceItem
    )
    from deep_research.contact_sop.role_normalizer import normalize_role
    
    logger = get_logger()
    
    role_normalized, role_allowed = normalize_role(contact.title)
    
    person = PersonInfo(
        full_name=contact.name,
        role_original=contact.title,
        role_normalized=role_normalized,
        role_allowed=True,  # We pre-filtered in LeadIQ
        profile_links=ProfileLinks(
            linkedin=contact.linkedin_url or ""
        )
    )
    
    contact_info = ContactInfo(
        direct_reach=DirectReach(
            has_person_dm_path=bool(contact.linkedin_url),
            dm_platform="linkedin" if contact.linkedin_url else "none",
            dm_url=contact.linkedin_url or ""
        ),
        email=EmailInfo(
            email_found=email,
            email_type="person",
            is_bucket_disallowed=False
        ),
        email_candidates=[]
    )
    
    evidence = EvidenceCollection(
        step_winner=15,
        role=[],
        contact=[EvidenceItem(
            url="https://leadiq.com",
            snippet=f"Found via LeadIQ: {contact.name} ({contact.title}) - {email}",
            locator=source
        )],
        identity=[]
    )
    
    logger.step_result(True, f"Found verified email: {email}")
    
    return {
        "leadiq_success": True,
        "person": person,
        "contact": contact_info,
        "evidence": evidence,
        "verified_domain": domain,
        "domain_confidence": "high",
        "steps_executed": [15]
    }


async def step_2_substack(state: ContactSOPState) -> dict:
    """Execute Step 2: Substack search."""
    executor = SubstackExecutor()
    result = await executor.execute(state)
    
    update = _process_step_result(state, result, 2)
    
    # Track domain if found
    if result["domain_found"]:
        update["verified_domain"] = result["domain_found"]
        update["domain_confidence"] = "high"
    
    return update


async def step_3_x(state: ContactSOPState) -> dict:
    """Execute Step 3: X/Twitter search."""
    executor = XExecutor()
    result = await executor.execute(state)
    
    update = _process_step_result(state, result, 3)
    
    # Track domain if found and not already set
    if result["domain_found"] and not state.get("verified_domain"):
        update["verified_domain"] = result["domain_found"]
        update["domain_confidence"] = "high"
    
    return update


async def step_4_website(state: ContactSOPState) -> dict:
    """Execute Step 4: Website search."""
    executor = WebsiteExecutor()
    result = await executor.execute(state)
    
    update = _process_step_result(state, result, 4)
    
    # Track domain if found and not already set
    if result["domain_found"] and not state.get("verified_domain"):
        from deep_research.contact_sop.utils import check_domain_has_mx
        
        domain = result["domain_found"]
        # 🆕 优化6: 检查 MX 记录
        if check_domain_has_mx(domain):
            update["verified_domain"] = domain
            update["domain_confidence"] = "high"
            get_logger().info(f"✅ Website search found verified domain (MX valid): {domain}")
        else:
            get_logger().warning(f"⚠️ Website search found {domain} but has no MX records. Ignoring.")
    
    return update


async def step_4b_hunter(state: ContactSOPState) -> dict:
    """Execute Step 4b: Hunter.io email finding."""
    from deep_research.contact_sop.hunter_api import (
        find_and_verify_email, is_hunter_available, split_full_name
    )
    from deep_research.contact_sop.site_crawler import deep_search_for_emails
    from deep_research.contact_sop.utils import check_domain_has_mx
    
    logger = get_logger()
    logger.step_start(45, "Hunter.io + Deep Search")
    
    person = state.get("person")
    domain = state.get("verified_domain")
    contact = state.get("contact", ContactInfo())
    
    # If we already have a person email, skip
    if contact.email.email_type == "person" and contact.email.email_found:
        logger.info("Already have person email, skipping Hunter")
        return {}
    
    # Need person and domain for Hunter
    if not person or not person.full_name:
        logger.warning("No person identified, skipping Hunter")
        return {}
    
    if not domain:
        logger.warning("No domain found, skipping Hunter")
        return {}
    
    update = {"steps_executed": [45]}
    
    # 🆕 优化6: Try Hunter.io first (only if MX valid)
    mx_valid = check_domain_has_mx(domain)
    
    if is_hunter_available() and mx_valid:
        logger.info(f"🎯 Hunter.io: Finding email for {person.full_name} @ {domain}")

        
        first_name, last_name = split_full_name(person.full_name)
        
        email, confidence, error = await find_and_verify_email(
            domain=domain,
            first_name=first_name,
            last_name=last_name,
            full_name=person.full_name
        )
        
        if email and confidence >= 50:
            # 🆕 优化5: 拒绝平台邮箱 (如 @substack.com, @beehiiv.com)
            platform_domains = ["@substack.com", "@beehiiv.com", "@medium.com", "@ghost.io", 
                               "@wordpress.com", "@mailchimp.com"]
            if any(pd in email.lower() for pd in platform_domains):
                logger.warning(f"⚠️ Rejecting platform email: {email}")
            else:
                logger.contact_found("Hunter Email", f"{email} (confidence: {confidence})")
                
                update["contact"] = ContactInfo(
                    direct_reach=contact.direct_reach,
                    email=EmailInfo(
                        email_found=email,
                        email_type="person",
                        is_bucket_disallowed=False
                    ),
                    email_candidates=contact.email_candidates
                )
                
                update["evidence"] = EvidenceCollection(
                    step_winner=45,
                    role=[],
                    contact=[EvidenceItem(
                        url=f"https://hunter.io",
                        snippet=f"Hunter.io found email {email} with {confidence}% confidence",
                        locator="hunter_api"
                    )],
                    identity=[]
                )
                
                logger.step_result(True, f"Found verified email: {email}")
                return update

        else:
            logger.warning(f"Hunter.io: {error or 'Low confidence'}")
    else:
        logger.warning("Hunter.io API key not configured")
    
    # Fall back to deep site crawl
    logger.info(f"🕷️ Deep crawling {domain} for emails...")
    crawl_results = await deep_search_for_emails(domain, person.full_name)
    
    # Find best person-level email
    for result in crawl_results:
        if result.get("email_type") == "person" and not result.get("is_bucket"):
            email = result["email"]
            confidence = result["confidence"]
            source_url = result["source_url"]
            
            logger.contact_found("Crawled Email", f"{email} (confidence: {confidence})")
            
            update["contact"] = ContactInfo(
                direct_reach=contact.direct_reach,
                email=EmailInfo(
                    email_found=email,
                    email_type="person",
                    is_bucket_disallowed=False
                ),
                email_candidates=contact.email_candidates
            )
            
            update["evidence"] = EvidenceCollection(
                step_winner=45,
                role=[],
                contact=[EvidenceItem(
                    url=source_url,
                    snippet=f"Found email {email} on {source_url}",
                    locator="site_crawl"
                )],
                identity=[]
            )
            
            logger.step_result(True, f"Found email from crawl: {email}")
            return update
    
    logger.step_result(False, "No email found via Hunter or crawl")
    return update


async def step_5_email_guess(state: ContactSOPState) -> dict:
    """Execute Step 5: Email guess."""
    executor = EmailGuessExecutor()
    result = await executor.execute(state)
    
    update = _process_step_result(state, result, 5)
    
    # Add email candidates to contact
    if result["contact"] and result["contact"].email_candidates:
        update["email_candidates"] = result["contact"].email_candidates
    
    return update


def _process_step_result(state: ContactSOPState, result: StepResult, step_num: int) -> dict:
    """Process step result and prepare state update."""
    update = {
        "current_step": step_num + 1,
        "steps_executed": [step_num],
    }
    
    if result["error"]:
        update["errors"] = [f"Step {step_num}: {result['error']}"]
    
    if result["person"]:
        # Merge with existing person if any
        existing = state.get("person")
        if existing:
            # Combine profile links
            new_links = result["person"].profile_links
            existing_links = existing.profile_links
            merged_links = ProfileLinks(
                linkedin=new_links.linkedin or existing_links.linkedin,
                x=new_links.x or existing_links.x,
                substack=new_links.substack or existing_links.substack,
                website=new_links.website or existing_links.website,
            )
            update["person"] = PersonInfo(
                full_name=result["person"].full_name or existing.full_name,
                role_original=result["person"].role_original or existing.role_original,
                role_normalized=result["person"].role_normalized or existing.role_normalized,
                role_allowed=result["person"].role_allowed or existing.role_allowed,
                profile_links=merged_links,
            )
        else:
            update["person"] = result["person"]
    
    if result["contact"]:
        # Merge with existing contact
        existing = state.get("contact")
        if existing:
            # Prefer newer direct reach if it has a path
            direct_reach = result["contact"].direct_reach if result["contact"].direct_reach.has_person_dm_path else existing.direct_reach
            # Prefer person email over bucket
            email = result["contact"].email
            if existing.email.email_type == "person" and email.email_type != "person":
                email = existing.email
            
            update["contact"] = ContactInfo(
                direct_reach=direct_reach,
                email=email,
                email_candidates=result["contact"].email_candidates or existing.email_candidates,
            )
        else:
            update["contact"] = result["contact"]
    
    # Add evidence
    if result["evidence"]:
        existing_evidence = state.get("evidence", EvidenceCollection())
        
        # Categorize evidence
        role_evidence = list(existing_evidence.role)
        contact_evidence = list(existing_evidence.contact)
        identity_evidence = list(existing_evidence.identity)
        
        for ev in result["evidence"]:
            if "role" in ev.locator or "linkedin" in ev.locator:
                role_evidence.append(ev)
            elif "email" in ev.locator or "contact" in ev.locator:
                contact_evidence.append(ev)
            else:
                identity_evidence.append(ev)
        
        update["evidence"] = EvidenceCollection(
            step_winner=step_num if result["success"] else existing_evidence.step_winner,
            role=role_evidence,
            contact=contact_evidence,
            identity=identity_evidence,
        )
    
    return update


# ===== ROUTING LOGIC =====

def should_continue_after_step(state: ContactSOPState, step_num: int) -> Literal["continue", "stop"]:
    """Determine if we should continue to next step or stop."""
    person = state.get("person")
    contact = state.get("contact")
    
    if person and contact:
        # Check if we have qualified evidence chain (S5 >= 3)
        if is_qualified_evidence_chain(person, contact):
            return "stop"
    
    return "continue"


def route_after_step_0(state: ContactSOPState) -> str:
    """Route after Step 0: If Hunter found contact, go to judgment, else Context Enrichment."""
    if state.get("step_0_success"):
        return "final_judgment"
    return "step_0.5_context"


def route_after_step_1(state: ContactSOPState) -> str:
    """Route after Step 1: Always go to LeadIQ if we have a domain."""
    domain = state.get("verified_domain")
    if domain:
        return "step_1b_leadiq"
    # No domain found, continue with normal flow
    if should_continue_after_step(state, 1) == "stop":
        return "final_judgment"
    return "step_2_substack"


def route_after_step_1b_leadiq(state: ContactSOPState) -> str:
    """Route after Step 1b (LeadIQ).
    
    If LeadIQ found verified email -> go to final judgment
    Otherwise -> continue to step 2 (normal flow)
    """
    if state.get("leadiq_success"):
        return "final_judgment"
    # LeadIQ failed, continue with normal flow
    if should_continue_after_step(state, 1) == "stop":
        return "final_judgment"
    return "step_2_substack"


def route_after_step_2(state: ContactSOPState) -> str:
    """Route after Step 2."""
    if should_continue_after_step(state, 2) == "stop":
        return "final_judgment"
    return "step_3_x"


def route_after_step_3(state: ContactSOPState) -> str:
    """Route after Step 3."""
    if should_continue_after_step(state, 3) == "stop":
        return "final_judgment"
    return "step_4_website"


def route_after_step_4(state: ContactSOPState) -> str:
    """Route after Step 4."""
    if should_continue_after_step(state, 4) == "stop":
        return "final_judgment"
    return "step_4b_hunter"


def route_after_step_4b(state: ContactSOPState) -> str:
    """Route after Step 4b (Hunter)."""
    if should_continue_after_step(state, 45) == "stop":
        return "final_judgment"
    return "step_5_email_guess"


# ===== FINAL JUDGMENT =====

async def final_judgment(state: ContactSOPState) -> dict:
    """Produce final judgment."""
    logger = get_logger()
    
    person = state.get("person")
    contact = state.get("contact", ContactInfo())
    evidence = state.get("evidence", EvidenceCollection())
    
    # If we have person and domain but no email candidates, generate them
    if person and person.full_name and person.role_allowed:
        domain = state.get("verified_domain")
        domain_confidence = state.get("domain_confidence", "none")
        
        if domain and not contact.email_candidates:
            logger.info(f"Generating email candidates for {person.full_name} @ {domain}")
            candidates = generate_email_candidates(
                person.full_name,
                domain,
                domain_confidence
            )
            contact.email_candidates = candidates
            logger.info(f"Generated {len(candidates)} email candidates")
    
    # Calculate S5 score
    judgment = create_judgment(person, contact)
    
    # Log final judgment
    logger.final_judgment(judgment.s5_score, judgment.status, judgment.decision_reason)
    
    # Determine stop reason
    steps = state.get("steps_executed", [])
    if judgment.s5_score >= 3:
        stop_reason = f"step{max(steps)}_succeeded" if steps else "step1_succeeded"
    elif 5 in steps:
        stop_reason = "exhausted_all_steps"
    else:
        stop_reason = f"step{max(steps)}_succeeded" if steps and judgment.s5_score >= 2 else "exhausted_all_steps"
    
    return {
        "result": judgment,
        "stop_reason": stop_reason,
    }


# ===== GRAPH CONSTRUCTION =====

def build_judgment_graph() -> StateGraph:
    """Build the Contact SOP judgment workflow graph."""
    
    builder = StateGraph(ContactSOPState)
    
    # Add nodes
    builder.add_node("step_0", step_0_domain_discovery)
    
    # Define wrappers for class-based executors
    async def run_step_05(state):
        executor = ContextEnrichmentExecutor()
        result = await executor.execute(state)
        update = _process_step_result(state, result, executor.step_num)
        
        # 🆕 优化1: 如果 Context Enrichment 发现了企业域名，更新 verified_domain
        if result["domain_found"]:
            from deep_research.contact_sop.utils import is_valid_corporate_domain, check_domain_has_mx
            
            domain = result["domain_found"]
            if is_valid_corporate_domain(domain):
                # 🆕 优化6: 检查 MX 记录
                if check_domain_has_mx(domain):
                    update["verified_domain"] = domain
                    update["domain_confidence"] = "high"
                    get_logger().info(f"✅ Using verified corporate domain (MX valid): {domain}")
                else:
                    get_logger().warning(f"⚠️ Domain {domain} found but has no MX records. Ignoring.")
        
        return update

        
    async def run_step_1(state):
        executor = LinkedInExecutor()
        return await _run_executor(executor, state)
    
    builder.add_node("step_0.5_context", run_step_05)
    builder.add_node("step_1_linkedin", run_step_1)
    builder.add_node("step_1b_leadiq", step_1b_leadiq)
    builder.add_node("step_2_substack", step_2_substack)
    builder.add_node("step_3_x", step_3_x)
    builder.add_node("step_4_website", step_4_website)
    builder.add_node("step_4b_hunter", step_4b_hunter)
    builder.add_node("step_5_email_guess", step_5_email_guess)
    builder.add_node("final_judgment", final_judgment)
    
    # Add edges with routing - Start with Step 0 (Domain Discovery)
    builder.add_edge(START, "step_0")
    # Edges
    builder.add_conditional_edges(
        "step_0",
        route_after_step_0,
        {
            "final_judgment": "final_judgment",
            "step_0.5_context": "step_0.5_context"
        }
    )
    
    builder.add_edge("step_0.5_context", "step_1_linkedin")
    
    builder.add_conditional_edges(
        "step_1_linkedin",
        route_after_step_1,
        {
            "final_judgment": "final_judgment",
            "step_1b_leadiq": "step_1b_leadiq",
            "step_2_substack": "step_2_substack"
        }
    )
    builder.add_conditional_edges("step_1b_leadiq", route_after_step_1b_leadiq)
    builder.add_conditional_edges("step_2_substack", route_after_step_2)
    builder.add_conditional_edges("step_3_x", route_after_step_3)
    builder.add_conditional_edges("step_4_website", route_after_step_4)
    builder.add_conditional_edges("step_4b_hunter", route_after_step_4b)
    builder.add_edge("step_5_email_guess", "final_judgment")
    builder.add_edge("final_judgment", END)
    
    return builder


# Compile the graph
judgment_builder = build_judgment_graph()
contact_sop_agent = judgment_builder.compile()


# ===== MAIN ENTRY POINT =====

async def judge_target(target: TargetInput) -> ContactSOPOutput:
    """
    Main entry point for judging a single target.
    
    Args:
        target: Target input with newsletter info
        
    Returns:
        Complete judgment output
    """
    # Create initial state
    initial_state = create_initial_state(target)
    
    # Run the judgment workflow
    final_state = await contact_sop_agent.ainvoke(initial_state)
    
    # Build output
    return ContactSOPOutput(
        target=target.model_dump(),
        result=final_state.get("result", JudgmentResult(status="unknown", s5_score=0, decision_reason="No result")),
        person=final_state.get("person"),
        contact=final_state.get("contact", ContactInfo()),
        evidence=final_state.get("evidence", EvidenceCollection()),
        trace=ExecutionTrace(
            steps_executed=final_state.get("steps_executed", []),
            stop_reason=final_state.get("stop_reason", "error"),
        ),
    )


async def judge_targets_batch(targets: list[TargetInput]) -> list[ContactSOPOutput]:
    """
    Judge multiple targets (runs sequentially to respect rate limits).
    
    Args:
        targets: List of target inputs
        
    Returns:
        List of judgment outputs (one per target)
    """
    results = []
    for target in targets:
        try:
            result = await judge_target(target)
            results.append(result)
        except Exception as e:
            # Create error result
            results.append(ContactSOPOutput(
                target=target.model_dump(),
                result=JudgmentResult(
                    status="unknown",
                    s5_score=0,
                    decision_reason=f"Error: {str(e)}"
                ),
                person=None,
                contact=ContactInfo(),
                evidence=EvidenceCollection(),
                trace=ExecutionTrace(
                    steps_executed=[],
                    stop_reason="error",
                ),
            ))
    
    return results

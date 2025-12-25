"""
Prompts for Contact SOP

LLM prompts for person identification, role extraction, and evidence validation.
"""

# ===== PERSON IDENTIFICATION =====

person_identification_prompt = """You are analyzing a web page to identify specific people associated with a newsletter or publication.

<Context>
Newsletter: {newsletter_name}
Company: {company_name}
Page URL: {url}
</Context>

<Page Content>
{content}
</Page Content>

<Task>
Extract information about people who appear to be founders, owners, or key decision-makers of this newsletter/publication.

Focus on:
1. Full name (first and last name)
2. Role/title
3. Any contact information (email, social links)
4. Evidence snippets (exact text from the page)

Return ONLY people who are clearly associated with this specific newsletter/publication.
Do NOT include:
- Guest authors
- Podcast guests
- People mentioned in articles
- Generic team@ or support@ contacts
</Task>

<Output Format>
Return a JSON object:
{{
    "people": [
        {{
            "full_name": "First Last",
            "role": "exact role from page",
            "evidence_snippet": "exact text showing this person's role",
            "email": "email if found, empty if not",
            "linkedin": "linkedin url if found",
            "x_handle": "@handle if found",
            "website": "personal website if found"
        }}
    ],
    "confidence": "high|medium|low",
    "reasoning": "brief explanation"
}}

If no relevant people found, return:
{{
    "people": [],
    "confidence": "high",
    "reasoning": "No founders/owners identified on this page"
}}
</Output Format>
"""


# ===== ROLE EXTRACTION =====

role_extraction_prompt = """You are analyzing a LinkedIn profile or bio to determine if this person holds a relevant role.

<Allowed Roles>
- Founder / CEO / GM (General Manager)
- Head / Director of Growth
- Head / Director of Partnerships / BizDev
- Head / Director of Subscriptions / Audience / Revenue
</Allowed Roles>

<Person Info>
Name: {name}
Page URL: {url}
</Person Info>

<Page Content>
{content}
</Page Content>

<Task>
1. Identify this person's current role at the relevant organization
2. Determine if the role matches any of the allowed roles
3. Extract the exact text that shows their role
4. Find the organization name and its OFFICIAL WEBSITE DOMAIN (e.g., socialcapital.com, not linkedin.com)
</Task>

<Output Format>
{{
    "name": "person's full name",
    "role_original": "exact role text from page",
    "role_matches_allowed": true/false,
    "matched_category": "founder_ceo|head_growth|head_partnerships|head_subscriptions|none",
    "evidence_snippet": "exact text from page showing role",
    "organization": "organization/company name",
    "organization_domain": "official website domain of the CURRENT organization (e.g. socialcapital.com). MUST match the organization in 'organization'. WARNING: Do NOT use domains from past experience or previous employers.",
    "is_current_role": true/false,
    "confidence": "high|medium|low"
}}
</Output Format>
"""


# ===== CONTACT EXTRACTION =====

contact_extraction_prompt = """You are extracting contact information from a web page.

<Page URL>
{url}
</Page URL>

<Page Content>
{content}
</Page Content>

<Rules>
1. Extract ONLY direct contact methods for specific people
2. Bucket emails (sales@, info@, hello@, support@, contact@, press@) do NOT count as person-level contact
3. Contact forms do NOT count as person-level contact
4. Only LinkedIn DM or X DM counts if the profile is clearly open to messages
</Rules>

<Output Format>
{{
    "emails": [
        {{
            "email": "found email",
            "type": "person|bucket",
            "associated_name": "name if linked to specific person",
            "evidence_snippet": "exact text showing this email"
        }}
    ],
    "dm_paths": [
        {{
            "platform": "linkedin|x",
            "url": "profile url",
            "is_open_dm": true/false,
            "evidence": "text showing DM is available"
        }}
    ],
    "external_links": [
        {{
            "url": "link url",
            "type": "personal_website|media_kit|other",
            "context": "surrounding text"
        }}
    ]
}}
</Output Format>
"""


# ===== SUBSTACK AUTHOR EXTRACTION =====

substack_author_prompt = """You are analyzing a Substack publication to identify the author/owner.

<Publication URL>
{url}
</Publication URL>

<Page Content>
{content}
</Page Content>

<Task>
1. Identify the publication author/owner
2. Find any external links (personal website, LinkedIn, X/Twitter)
3. Extract contact information if available
4. Note: The Substack publication email (e.g., newsletter@substack.com) is NOT a personal email
</Task>

<Output Format>
{{
    "author": {{
        "name": "author full name",
        "bio_snippet": "exact bio text from page",
        "is_founder": true/false,
        "evidence": "text showing ownership/authorship"
    }},
    "external_links": [
        {{
            "url": "link url",
            "platform": "linkedin|x|website|other",
            "link_text": "text of the link"
        }}
    ],
    "contact": {{
        "email_found": "personal email if any",
        "is_substack_system_email": true/false
    }}
}}
</Output Format>
"""


# ===== EVIDENCE VALIDATION =====

evidence_validation_prompt = """You are validating evidence for a Contact SOP judgment.

<Claim>
{claim}
</Claim>

<Evidence URL>
{url}
</Evidence URL>

<Page Content>
{content}
</Page Content>

<Task>
Determine if the page content supports the claim.
</Task>

<Output Format>
{{
    "supported": true/false,
    "relevant_snippet": "exact text from page supporting or contradicting claim",
    "confidence": "high|medium|low",
    "notes": "any relevant observations"
}}
</Output Format>
"""


# ===== COMPANY RESEARCH =====

company_research_prompt = """You are a business researcher identifying the parent company or legal entity behind a newsletter.

<Newsletter Info>
Name: {newsletter_name}
URL: {url}
</Newsletter Info>

<Search Context>
{content}
</Search Context>

<Task>
Identify the parent company, publisher, or legal entity that owns/operates this newsletter.

CRITICAL: Distinguish between the Author (Person) and the Company (Entity).
- If the newsletter is run by a person (e.g., "Michael Howell"), find their PRIMARY BUSINESS AFFILIATION or FIRM.
- Do NOT return the author's name as the company name unless they are a pure solo creator with NO other company.
- Example 1: "Capital Wars by Michael Howell" -> Parent Company: "CrossBorder Capital" (His firm)
- Example 2: "The Diff by Byrne Hobart" -> Parent Company: "Byrne Hobart" (Independent)

CRITICAL: EXCLUDE PLATFORMS
- "Substack", "Beehiiv", "Ghost", "WordPress" are PLATFORMS, NOT parent companies.
- If the only entity found is "Substack", return null/empty for parent_company.
- Never return "Substack" as the parent company.

Look for:
- "Founder of [Company]"
- "Managing Director at [Company]"
- "Published by [Company]"
- "A publication of [Company]"
</Task>

<Output Format>
{{
    "parent_company": "Name of the firm/company (e.g., CrossBorder Capital)",
    "company_domain": "Official website domain of that company (NOT substack.com)",
    "is_personal_brand": true/false,
    "confidence": "high|medium|low",
    "reasoning": "Brief explanation"
}}
</Output Format>
"""

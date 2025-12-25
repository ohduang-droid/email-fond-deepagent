### ThinkDepth.ai Deep Research
Our ThinkDepth.ai deep research 1) addresses the issue of balancing multiple factors for long horizon and complex tasks and 2) addresses the issue of balancing between model capability and structural flexibility. It solves those issues by explicitly reasoning about the self-balancing rules that guide the interaction of different requirements at different stages. For example, those self-balancing rules allow ThinkDepth.ai deep research to explicitly guide the interaction between information gap closing and generation gap closing at different stages.


In the information collection stage, it focuses on closing the information gap by making external web search tool calls while doing a bit of generation gap closing by refining the draft report. Once the information gap is fully closed, it transitions to the final report generation stage. In the final report generation stage, it then fully optimizes for closing the generation gap. This explicit multi-stage self-balancing rules reasoning leads to the development of Self-Balancing Test-Time Diffusion Deep Research algorithm and more effective context engineering. We call this paradigm Self-Balancing Agentic AI. 

Check out our <a href="https://paichunlin.substack.com/p/self-balancing-agentic-ai-test-time">blog post</a> for more technical details.

Primary Contact: <a href="https://www.linkedin.com/in/paichunjimlin">Paichun Lin's LinkedIn</a> | paichul@cs.stanford.edu

### Setup
Please follow the instructions to run the demo:
1. Install uv
```
pip install uv
```
2. in ~/.zshrc or ~/.bashrc, enter your API keys info:
```
export OPENAI_API_KEY='Your OpenAI API Key'

export TAVILY_API_KEY='Your Tavily API Key'
```
3. Install all packages
```
uv sync
```
4. Run the demo in the notebook
```
uv run jupyter notebook thinkdepthai_deepresearch.ipynb
```

### Experiments
<a href="https://thinkdepth.ai">ThinkDepth.ai</a> deep research was ranked #1 and established a new state-of-art result on <a href="https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard/discussions/4/files">DeepResearch  Bench</a> on Nov 17th, 2025.
* It outperformed Google Gemini 2.5 pro deep research by 2.78%.
* It outperformed OpenAI deep research by 6.04%.
* It outperformed Anthropic Claude deep research by  7.45%.

<img width="899" height="463" alt="benchmark" src="https://github.com/user-attachments/assets/1ddd8bd0-1d04-467e-a00d-394e9dc967f8" />

### DeepResearch Bench Leaderboard Screenshot

<img width="1178" height="751" alt="huggingface_leaderboard" src="https://github.com/user-attachments/assets/2d88256a-5e77-46f8-bd51-fe083bfcc780" />

<a href="https://huggingface.co/spaces/muset-ai/DeepResearch-Bench-Leaderboard"> DeepResearch Bench Leaderboard </a> 

### Example Generated Report
For the task "Write a paper to discuss the influence of AI interaction on interpersonal relations, considering AI's potential to fundamentally change how and why individuals relate to each other.", a snapshot of the generated report is shared below:


<img width="1005" height="645" alt="report" src="https://github.com/user-attachments/assets/7fccc245-a83b-4b95-9abe-f1d56fef607d" />

---

# Contact Information Extraction SOP

This module implements a robust Standard Operating Procedure (SOP) for discovering and verifying contact information (emails) for newsletter authors and company founders. It uses a multi-layered approach involving LinkedIn, Hunter.io, LeadIQ, Substack, X (Twitter), and general web scraping, backed by an intelligent Judgment Controller.

## 🚀 Quick Usage

Ensure your `.env` file is configured with `HUNTER_API_KEY`, `LEADIQ_API_KEY`, `TAVILY_API_KEY`, and `OPENAI_API_KEY`.

### Single Target Search
```bash
uv run python -m deep_research.contact_sop.main --url "https://www.lennysnewsletter.com" --name "Lenny Rachitsky"
```

### Batch Processing
Process a list of targets defining in a JSON file:
```bash
uv run python -m deep_research.contact_sop.main --batch targets.json
```

## 📊 System Architecture

The system follows a directed graph of 9 main execution steps, seamlessly handling fallbacks and evidence consolidation.

```mermaid
graph TD
    Start[Input: URL, Name] --> S0[Step 0: Domain Discovery]
    
    subgraph "Domain Identification"
        S0 -->|"Extract Domain"| S0_Check{MX Check?}
        S0_Check --"Valid MX"--> S0_Hunter["Hunter Domain Search"]
        S0_Check --"No MX / Substack"--> S05[Step 0.5: Context Enrichment]
        S0_Hunter --"Verified Contact"--> Success([End: Success])
        S0_Hunter --"No Contact"--> S05
        S05 -->|"Search Parent Company"| S05_Check{MX Check?}
        S05_Check --"Verified Domain"--> S1[Step 1: LinkedIn Search]
        S05_Check --"No Domain"--> S1
    end

    subgraph "Contact Discovery"
        S1 -->|"Profile Found"| S15{Step 1b: LeadIQ}
        S15 --"Has Verified Domain?"--> S15_Run["LeadIQ + Hunter Verify"]
        S15_Run --"Verified Email"--> Success
        S15 --"No Domain / Platform"--> S2[Step 2: Substack Search]
        S15_Run --"No Email"--> S2

        S2 --"Email Found?"--> Success
        S2 --"No"--> S3[Step 3: X/Twitter Search]
        
        S3 --"Email Found?"--> Success
        S3 --"No"--> S4[Step 4: Website Search]
    end

    subgraph "Deep Search & Guessing"
        S4 -->|"Crawl Pages"| S4_Res{Found Email?}
        S4_Res --"Yes"--> Success
        S4_Res --"No / Found Domain"--> S45[Step 4b: Hunter + Deep Search]
        
        S45 --"Found Email?"--> Success
        S45 --"No"--> S5[Step 5: Email Guessing]
        
        S5 -->|"Generate & Verify Patterns"| Final[Final Judgment]
    end
    
    style Start fill:#f9f,stroke:#333
    style Success fill:#9f9,stroke:#333
    style Final fill:#ff9,stroke:#333
```

## 🛠️ Key Logic & Optimizations

This SOP includes several self-correcting mechanisms:

1.  **MX Record Validation** (Step 0, 0.5, 4): Before accepting any domain as "corporate", the system checks for valid MX records. This prevents wasting API calls on platform landing pages (e.g., `lennysnewsletter.com` -> REJECT, `lennyrachitsky.com` -> ACCEPT).
2.  **Platform Domain Filtering** (Step 1b, 4b): Automatically detects and skips generic email providers (`substack.com`, `gmail.com`) to focus on true corporate domains.
3.  **Context-Aware Domain Propagation**: If Step 1 (LinkedIn) or Step 4 (Website) discovers a new valid domain, it updates the global state, allowing subsequent steps (like Hunter) to use the correct domain.
4.  **Smart Substack Handling**: Skips irrelevant Substack pages and focuses only on the target newsletter's author pages.

## 🎯 Steps Breakdown

| Step | Name | Description |
|------|------|-------------|
| **0** | **Domain Discovery** | Extracts domain from URL. Checks MX records. Tries Hunter Domain Search immediately if domain is valid. |
| **0.5** | **Context Enrichment** | If Step 0 fails, searches web for "Parent Company" and correct corporate domain (e.g., finding `lennyrachitsky.com` instead of `lennysnewsletter.com`). |
| **1** | **LinkedIn Search** | Google Search for LinkedIn profile. Extracts Role and Company. |
| **1b** | **LeadIQ** | (Step 15) If a verified domain exists, queries LeadIQ and verifies emails with Hunter. Skips platform domains. |
| **2** | **Substack** | Searches Substack "About" and "Post" pages for hidden emails in text. |
| **3** | **X/Twitter** | Scrapes X profile bio for emails. |
| **4** | **Website Search** | Crawls the person's website/blog. Deep searches `about`, `team`, `contact` pages. Can **discover correct domains** here if previous steps failed. |
| **4b** | **Hunter + Deep** | (Step 45) Final attempt with Hunter using the best verified domain found so far. Also deep-crawls the website again. |
| **5** | **Email Guessing** | Generates probabilistic email candidates (e.g., `first.last@domain.com`) and verifies them. |

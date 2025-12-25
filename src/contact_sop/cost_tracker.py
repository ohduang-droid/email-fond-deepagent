"""
Cost Tracker for Contact SOP

Tracks API usage and costs for:
- LLM (gpt-4o-mini) token consumption
- Tavily search calls
- Hunter.io API calls
- LeadIQ API calls
"""

from dataclasses import dataclass, field
from typing import Optional
import threading


# ===== PRICING CONFIGURATION =====

# GPT-4o-mini pricing (per 1M tokens)
GPT4O_MINI_INPUT_PRICE = 0.15  # $0.15 per 1M input tokens
GPT4O_MINI_CACHED_INPUT_PRICE = 0.075  # $0.075 per 1M cached input tokens
GPT4O_MINI_OUTPUT_PRICE = 0.60  # $0.60 per 1M output tokens

# Tavily pricing
TAVILY_PRICE_PER_CALL = 0.008  # $0.008 per call

# Hunter and LeadIQ - track calls only (pricing unknown)
HUNTER_PRICE_PER_CALL = 0.0  # Unknown, just count
LEADIQ_PRICE_PER_CALL = 0.0  # Unknown, just count


@dataclass
class CostStats:
    """Accumulated cost statistics."""
    # LLM tokens
    llm_input_tokens: int = 0
    llm_cached_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_calls: int = 0
    
    # Tavily
    tavily_calls: int = 0
    
    # Hunter
    hunter_domain_search_calls: int = 0
    hunter_email_finder_calls: int = 0
    hunter_email_verifier_calls: int = 0
    
    # LeadIQ
    leadiq_calls: int = 0
    
    def calculate_llm_cost(self) -> float:
        """Calculate total LLM cost in USD."""
        input_cost = (self.llm_input_tokens / 1_000_000) * GPT4O_MINI_INPUT_PRICE
        cached_cost = (self.llm_cached_input_tokens / 1_000_000) * GPT4O_MINI_CACHED_INPUT_PRICE
        output_cost = (self.llm_output_tokens / 1_000_000) * GPT4O_MINI_OUTPUT_PRICE
        return input_cost + cached_cost + output_cost
    
    def calculate_tavily_cost(self) -> float:
        """Calculate total Tavily cost in USD."""
        return self.tavily_calls * TAVILY_PRICE_PER_CALL
    
    def calculate_total_cost(self) -> float:
        """Calculate total known cost in USD."""
        return self.calculate_llm_cost() + self.calculate_tavily_cost()
    
    @property
    def total_hunter_calls(self) -> int:
        return (self.hunter_domain_search_calls + 
                self.hunter_email_finder_calls + 
                self.hunter_email_verifier_calls)
    
    def reset(self):
        """Reset all counters."""
        self.llm_input_tokens = 0
        self.llm_cached_input_tokens = 0
        self.llm_output_tokens = 0
        self.llm_calls = 0
        self.tavily_calls = 0
        self.hunter_domain_search_calls = 0
        self.hunter_email_finder_calls = 0
        self.hunter_email_verifier_calls = 0
        self.leadiq_calls = 0
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON output."""
        return {
            "llm": {
                "model": "gpt-4o-mini",
                "calls": self.llm_calls,
                "input_tokens": self.llm_input_tokens,
                "cached_input_tokens": self.llm_cached_input_tokens,
                "output_tokens": self.llm_output_tokens,
                "cost_usd": round(self.calculate_llm_cost(), 6)
            },
            "tavily": {
                "calls": self.tavily_calls,
                "cost_usd": round(self.calculate_tavily_cost(), 6)
            },
            "hunter": {
                "domain_search_calls": self.hunter_domain_search_calls,
                "email_finder_calls": self.hunter_email_finder_calls,
                "email_verifier_calls": self.hunter_email_verifier_calls,
                "total_calls": self.total_hunter_calls
            },
            "leadiq": {
                "calls": self.leadiq_calls
            },
            "total_cost_usd": round(self.calculate_total_cost(), 6)
        }
    
    def format_summary(self) -> str:
        """Format a human-readable summary."""
        lines = [
            "",
            "=" * 60,
            "💰 API USAGE & COST SUMMARY",
            "=" * 60,
            "",
            f"📊 LLM (gpt-4o-mini):",
            f"   Calls: {self.llm_calls}",
            f"   Input tokens: {self.llm_input_tokens:,}",
            f"   Cached input tokens: {self.llm_cached_input_tokens:,}",
            f"   Output tokens: {self.llm_output_tokens:,}",
            f"   Cost: ${self.calculate_llm_cost():.6f}",
            "",
            f"🔍 Tavily Search:",
            f"   Calls: {self.tavily_calls}",
            f"   Cost: ${self.calculate_tavily_cost():.6f}",
            "",
            f"🎯 Hunter.io:",
            f"   Domain Search: {self.hunter_domain_search_calls}",
            f"   Email Finder: {self.hunter_email_finder_calls}",
            f"   Email Verifier: {self.hunter_email_verifier_calls}",
            f"   Total: {self.total_hunter_calls}",
            "",
            f"📋 LeadIQ:",
            f"   Calls: {self.leadiq_calls}",
            "",
            "-" * 60,
            f"💵 TOTAL KNOWN COST: ${self.calculate_total_cost():.6f}",
            "=" * 60,
            ""
        ]
        return "\n".join(lines)


# Global singleton instance
_cost_tracker: Optional[CostStats] = None
_lock = threading.Lock()


def get_cost_tracker() -> CostStats:
    """Get the global cost tracker instance."""
    global _cost_tracker
    with _lock:
        if _cost_tracker is None:
            _cost_tracker = CostStats()
        return _cost_tracker


def reset_cost_tracker():
    """Reset the global cost tracker."""
    get_cost_tracker().reset()


# ===== TRACKING FUNCTIONS =====

def track_llm_usage(input_tokens: int, output_tokens: int, cached_input_tokens: int = 0):
    """Track LLM token usage."""
    tracker = get_cost_tracker()
    tracker.llm_calls += 1
    tracker.llm_input_tokens += input_tokens
    tracker.llm_cached_input_tokens += cached_input_tokens
    tracker.llm_output_tokens += output_tokens


def track_tavily_call():
    """Track a Tavily API call."""
    get_cost_tracker().tavily_calls += 1


def track_hunter_domain_search():
    """Track a Hunter domain search call."""
    get_cost_tracker().hunter_domain_search_calls += 1


def track_hunter_email_finder():
    """Track a Hunter email finder call."""
    get_cost_tracker().hunter_email_finder_calls += 1


def track_hunter_email_verifier():
    """Track a Hunter email verifier call."""
    get_cost_tracker().hunter_email_verifier_calls += 1


def track_leadiq_call():
    """Track a LeadIQ API call."""
    get_cost_tracker().leadiq_calls += 1


def print_cost_summary():
    """Print the cost summary to console."""
    print(get_cost_tracker().format_summary())


def get_cost_dict() -> dict:
    """Get cost statistics as dictionary."""
    return get_cost_tracker().to_dict()

"""
Logging utilities for Contact SOP

Provides detailed logging for each step execution.
"""

import sys
from datetime import datetime
from typing import Optional


class ContactSOPLogger:
    """Logger for Contact SOP execution."""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.step_count = 0
    
    def _timestamp(self) -> str:
        """Get current timestamp."""
        return datetime.now().strftime("%H:%M:%S")
    
    def _print(self, message: str, prefix: str = ""):
        """Print message if verbose."""
        if self.verbose:
            timestamp = self._timestamp()
            print(f"[{timestamp}] {prefix}{message}", file=sys.stderr)
    
    def step_start(self, step_num: int, step_name: str):
        """Log step start."""
        self.step_count = step_num
        self._print("", prefix="\n")
        self._print("=" * 80, prefix="")
        self._print(f"Step {step_num}: {step_name.upper()}", prefix="🔍 ")
        self._print("=" * 80, prefix="")
    
    def search(self, query: str, platform: str):
        """Log search query."""
        self._print(f"Searching {platform}: {query}", prefix="🔎 ")
    
    def search_results(self, count: int, platform: str):
        """Log search results count."""
        self._print(f"Found {count} results on {platform}", prefix="📊 ")
    
    def processing(self, url: str):
        """Log URL processing."""
        self._print(f"Processing: {url}", prefix="⚙️  ")
    
    def llm_extraction(self, prompt_type: str):
        """Log LLM extraction."""
        self._print(f"LLM extraction: {prompt_type}", prefix="🤖 ")
    
    def person_found(self, name: str, role: str, role_allowed: bool):
        """Log person found."""
        status = "✅" if role_allowed else "❌"
        self._print(f"Person: {name} | Role: {role} | Allowed: {role_allowed}", prefix=f"{status} ")
    
    def contact_found(self, contact_type: str, value: str):
        """Log contact found."""
        self._print(f"Contact: {contact_type} = {value}", prefix="📧 ")
    
    def domain_found(self, domain: str, confidence: str):
        """Log domain found."""
        self._print(f"Domain: {domain} (confidence: {confidence})", prefix="🌐 ")
    
    def step_result(self, success: bool, reason: str):
        """Log step result."""
        status = "✅ SUCCESS" if success else "❌ FAILED"
        self._print(f"{status}: {reason}", prefix="")
    
    def final_judgment(self, s5_score: int, status: str, reason: str):
        """Log final judgment."""
        self._print("", prefix="\n")
        self._print("=" * 80, prefix="")
        self._print("FINAL JUDGMENT", prefix="⚖️  ")
        self._print("=" * 80, prefix="")
        self._print(f"S5 Score: {s5_score}", prefix="📊 ")
        self._print(f"Status: {status.upper()}", prefix="🎯 ")
        self._print(f"Reason: {reason}", prefix="💡 ")
        self._print("=" * 80, prefix="")
    
    def error(self, message: str):
        """Log error."""
        self._print(f"ERROR: {message}", prefix="❌ ")
    
    def warning(self, message: str):
        """Log warning."""
        self._print(f"WARNING: {message}", prefix="⚠️  ")
    
    def info(self, message: str):
        """Log info."""
        self._print(message, prefix="ℹ️  ")


# Global logger instance
_logger: Optional[ContactSOPLogger] = None


def get_logger() -> ContactSOPLogger:
    """Get or create global logger."""
    global _logger
    if _logger is None:
        _logger = ContactSOPLogger(verbose=True)
    return _logger


def set_verbose(verbose: bool):
    """Set logger verbosity."""
    global _logger
    if _logger is None:
        _logger = ContactSOPLogger(verbose=verbose)
    else:
        _logger.verbose = verbose

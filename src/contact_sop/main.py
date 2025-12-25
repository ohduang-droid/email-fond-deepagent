"""
Contact SOP Main Entry Point

Command-line interface for running Contact SOP judgments.
"""

import asyncio
import json
import sys
from pathlib import Path

from deep_research.contact_sop.schemas import TargetInput, ContactSOPOutput
from deep_research.contact_sop.judgment_controller import judge_target, judge_targets_batch


async def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Contact SOP Judgment System")
    parser.add_argument("--url", type=str, help="Newsletter URL to judge")
    parser.add_argument("--name", type=str, default="", help="Newsletter name")
    parser.add_argument("--company", type=str, default="", help="Company name")
    parser.add_argument("--batch", type=str, help="Path to JSON file with batch targets")
    parser.add_argument("--output", type=str, help="Output file path (default: stdout)")
    
    args = parser.parse_args()
    
    if args.batch:
        # Batch mode
        with open(args.batch, "r") as f:
            batch_data = json.load(f)
        
        targets = []
        for t in batch_data:
            # Support both formats:
            # 1. Original: {"newsletter_url": "...", "newsletter_name": "...", "company_name": "..."}
            # 2. New: {"target_url": "...", ...}
            
            newsletter_url = t.get("newsletter_url") or t.get("target_url") or t.get("candidate_url_main", "")
            newsletter_name = t.get("newsletter_name") or t.get("name") or ""
            company_name = t.get("company_name", "")
            
            # Skip if no URL
            if not newsletter_url:
                continue
            
            targets.append(
                TargetInput(
                    newsletter_url=newsletter_url,
                    newsletter_name=newsletter_name,
                    company_name=company_name
                )
            )
        
        results = await judge_targets_batch(targets)
        output = [r.to_dict() for r in results]
        
    elif args.url:
        # Single target mode
        target = TargetInput(
            newsletter_url=args.url,
            newsletter_name=args.name,
            company_name=args.company
        )
        
        result = await judge_target(target)
        output = result.to_dict()
        
    else:
        parser.print_help()
        sys.exit(1)
    
    # Output result
    output_json = json.dumps(output, indent=2, ensure_ascii=False)
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(output_json)
        print(f"Results written to {args.output}")
    else:
        print(output_json)
    
    # Print cost summary
    from deep_research.contact_sop.cost_tracker import print_cost_summary, get_cost_dict
    print_cost_summary()
    
    # Also append cost summary to output file if specified
    if args.output:
        cost_output_path = args.output.replace('.json', '_cost.json')
        with open(cost_output_path, "w") as f:
            f.write(json.dumps(get_cost_dict(), indent=2))
        print(f"Cost summary written to {cost_output_path}")


if __name__ == "__main__":
    asyncio.run(main())

"""
GDPval Text-Compatible Filter
==============================
Filters the GDPval dataset to keep only tasks where the core test is
"did the model get the logic/content right" — dropping tasks that
fundamentally require visual deliverables (calendars, slides, diagrams).

Usage:
    python filter_gdpval.py                    # Preview what gets kept/dropped
    python filter_gdpval.py --save             # Save filtered dataset
    python filter_gdpval.py --save --strict    # Stricter filtering
"""

import json
import re
import argparse
from pathlib import Path
from collections import Counter

# ──────────────────────────────────────────────────────────────
# VISUAL DELIVERABLE INDICATORS
# These signal tasks where the expected output is fundamentally
# visual and can't be fairly evaluated as text.
# ──────────────────────────────────────────────────────────────

# Strong signals: task explicitly asks for visual output format
VISUAL_FORMAT_KEYWORDS = [
    "color-coded", "color coded", "colour-coded",
    "slide deck", "slides", "presentation deck", "powerpoint", "pptx",
    "diagram", "flowchart", "flow chart", "org chart",
    "infographic", "visual representation",
    "screenshot", "mockup", "mock-up", "wireframe", "prototype",
    "exported as a pdf", "export as pdf", "export to pdf",
    "google calendar", "outlook calendar",
    "gantt chart", "timeline chart", "bar chart", "pie chart",
    "storyboard layout", "layout design",
    "formatted spreadsheet", "excel spreadsheet", "xlsx",
    "design a logo", "create a poster", "create a flyer",
    "video edit", "audio mix", "render",
]

# Medium signals: task involves visual tools/formatting
VISUAL_TOOL_KEYWORDS = [
    "canva", "figma", "photoshop", "illustrator",
    "google sheets formatting", "conditional formatting",
    "pivot table visualization",
]

# Signals that a task IS text-compatible even if it mentions files
TEXT_COMPATIBLE_SIGNALS = [
    "write a", "draft a", "compose", "prepare a report",
    "analyze", "summarize", "review", "evaluate",
    "create a plan", "develop a strategy", "outline",
    "calculate", "determine", "assess", "recommend",
    "respond to", "reply to", "draft an email",
    "write a memo", "create a checklist",
    "explain", "describe", "compare",
    "legal brief", "case analysis", "compliance review",
    "care plan", "treatment plan", "nursing assessment",
    "budget analysis", "financial analysis",
    "risk assessment", "audit report",
    "project plan", "scope document",
    "code review", "debug", "implement",
]


def classify_task(prompt: str) -> dict:
    """
    Classify a GDPval task as text-compatible or visual-dependent.
    
    Returns dict with:
        - compatible: bool (True = keep, False = drop)
        - reason: str explaining the classification
        - confidence: float 0-1
        - visual_signals: list of matched visual keywords
        - text_signals: list of matched text-compatible keywords
    """
    prompt_lower = prompt.lower()
    
    # Find visual signals
    visual_hits = []
    for kw in VISUAL_FORMAT_KEYWORDS:
        if kw in prompt_lower:
            visual_hits.append(kw)
    for kw in VISUAL_TOOL_KEYWORDS:
        if kw in prompt_lower:
            visual_hits.append(kw)
    
    # Find text-compatible signals
    text_hits = []
    for kw in TEXT_COMPATIBLE_SIGNALS:
        if kw in prompt_lower:
            text_hits.append(kw)
    
    # Decision logic
    strong_visual = any(kw in prompt_lower for kw in VISUAL_FORMAT_KEYWORDS[:15])
    has_text_signals = len(text_hits) > 0
    
    if strong_visual and not has_text_signals:
        return {
            "compatible": False,
            "reason": f"Task requires visual deliverable: {visual_hits[:3]}",
            "confidence": 0.9,
            "visual_signals": visual_hits,
            "text_signals": text_hits,
        }
    elif strong_visual and has_text_signals:
        # Has both — the task might have a visual component but the core
        # logic is still testable via text
        return {
            "compatible": True,
            "reason": f"Has visual elements but core task is text-evaluable",
            "confidence": 0.6,
            "visual_signals": visual_hits,
            "text_signals": text_hits,
        }
    elif len(visual_hits) > 0 and not has_text_signals:
        return {
            "compatible": False,
            "reason": f"Visual tool/format dependency: {visual_hits}",
            "confidence": 0.7,
            "visual_signals": visual_hits,
            "text_signals": text_hits,
        }
    else:
        return {
            "compatible": True,
            "reason": "Text-based task" + (f" ({text_hits[:3]})" if text_hits else ""),
            "confidence": 0.8 if text_hits else 0.5,
            "visual_signals": visual_hits,
            "text_signals": text_hits,
        }


def filter_dataset(strict=False):
    """Load GDPval and filter to text-compatible tasks."""
    print("\n  Loading GDPval dataset...")
    
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gdpval", split="train")
    except Exception as e:
        print(f"  ✗ Failed to load: {e}")
        print("  Run: pip install datasets")
        return None, None
    
    kept = []
    dropped = []
    
    for i, row in enumerate(ds):
        task = {
            "index": i,
            "task_id": row.get("task_id", f"gdpval-{i}"),
            "sector": row.get("sector", "Unknown"),
            "occupation": row.get("occupation", "Unknown"),
            "prompt": row.get("prompt", ""),
            "reference_files": row.get("reference_files", []) or [],
        }
        
        classification = classify_task(task["prompt"])
        task["classification"] = classification
        
        # In strict mode, also drop tasks with reference files
        if strict and len(task["reference_files"]) > 0:
            classification["compatible"] = False
            classification["reason"] += " + has reference files (strict mode)"
        
        if classification["compatible"]:
            kept.append(task)
        else:
            dropped.append(task)
    
    return kept, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Save filtered task list")
    parser.add_argument("--strict", action="store_true", help="Also drop tasks with reference files")
    args = parser.parse_args()
    
    kept, dropped = filter_dataset(strict=args.strict)
    if kept is None:
        return
    
    total = len(kept) + len(dropped)
    
    print(f"\n{'='*70}")
    print(f"  GDPval TEXT-COMPATIBLE FILTER RESULTS")
    print(f"{'='*70}")
    print(f"\n  Total tasks: {total}")
    print(f"  Kept (text-compatible): {len(kept)} ({len(kept)/total*100:.0f}%)")
    print(f"  Dropped (visual-dependent): {len(dropped)} ({len(dropped)/total*100:.0f}%)")
    
    # Breakdown by sector
    print(f"\n  Kept tasks by sector:")
    sector_counts = Counter(t["sector"] for t in kept)
    for sector, count in sector_counts.most_common():
        total_in_sector = sum(1 for t in kept + dropped if t["sector"] == sector)
        print(f"    {sector:<45} {count}/{total_in_sector} kept")
    
    # Breakdown by occupation
    print(f"\n  Kept tasks by occupation:")
    occ_counts = Counter(t["occupation"] for t in kept)
    for occ, count in occ_counts.most_common(15):
        print(f"    {occ:<50} {count} tasks")
    if len(occ_counts) > 15:
        print(f"    ... and {len(occ_counts) - 15} more occupations")
    
    # Show some dropped examples
    if dropped:
        print(f"\n  Example dropped tasks:")
        for t in dropped[:5]:
            reason = t["classification"]["reason"]
            print(f"    [{t['task_id']}] {t['occupation']}")
            print(f"      Reason: {reason}")
    
    # Save
    if args.save:
        output = {
            "source": "openai/gdpval",
            "filter_mode": "strict" if args.strict else "standard",
            "total_original": total,
            "total_kept": len(kept),
            "total_dropped": len(dropped),
            "tasks": [
                {
                    "task_id": t["task_id"],
                    "sector": t["sector"],
                    "occupation": t["occupation"],
                    "prompt": t["prompt"],
                    "reference_files": t["reference_files"],
                    "filter_confidence": t["classification"]["confidence"],
                }
                for t in kept
            ],
        }
        
        out_path = Path("./gdpval_filtered.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\n  ✓ Saved {len(kept)} filtered tasks to: {out_path}")
        print(f"    Use with: python run_gdpval.py --from-file gdpval_filtered.json")


if __name__ == "__main__":
    main()

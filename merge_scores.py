"""
Merge Auto-Grade Scores with Taxonomy Tags
============================================
Combines the quality scores from auto_grade.py with the O*NET
domain/skill tags from tag_taxonomy.py to produce accurate
star map data.

Usage:
    python merge_scores.py benchmark_results/results_20260303_194736.json
    
    This expects both files to exist:
      - results_TIMESTAMP.auto_grades.json  (from auto_grade.py)
      - results_TIMESTAMP.tagged.json       (from tag_taxonomy.py)
    
    Outputs:
      - results_TIMESTAMP.star_map.json     (ready for the star map)
"""

import json
import sys
from pathlib import Path
from collections import defaultdict


def merge(results_path: str):
    base = Path(results_path).with_suffix("")
    
    tagged_path = Path(str(base) + ".tagged.json")
    grades_path = Path(str(base) + ".auto_grades.json")
    
    # Check files exist
    if not tagged_path.exists():
        print(f"  ✗ Missing: {tagged_path}")
        print(f"    Run: python tag_taxonomy.py {results_path}")
        return
    if not grades_path.exists():
        print(f"  ✗ Missing: {grades_path}")
        print(f"    Run: python auto_grade.py {results_path}")
        return
    
    with open(tagged_path) as f:
        tagged_data = json.load(f)
    with open(grades_path) as f:
        grades_data = json.load(f)
    
    # Build grade lookup by task_id
    grade_lookup = {}
    for g in grades_data.get("grades", []):
        task_id = g.get("task_id", "")
        grade_lookup[task_id] = g
    
    # Merge scores into tagged results
    tagged_results = tagged_data.get("results", [])
    
    for result in tagged_results:
        task_id = result.get("test_id", result.get("task_id", ""))
        if task_id in grade_lookup:
            result["auto_grade"] = grade_lookup[task_id]
    
    # Compute domain scores using actual quality percentages
    domain_stats = defaultdict(lambda: {"tasks": 0, "passed": 0, "scores": []})
    skill_stats = defaultdict(lambda: {"tasks": 0, "passed": 0, "scores": [], "parent": ""})
    
    for result in tagged_results:
        domain = result.get("taxonomy", {}).get("primary_domain_label", "Unknown")
        skill = result.get("taxonomy", {}).get("primary_skill_label", "Unknown")
        skill_parent = result.get("taxonomy", {}).get("primary_skill_parent", "")
        
        grade = result.get("auto_grade", {})
        pct = grade.get("percentage", 0)
        
        domain_stats[domain]["tasks"] += 1
        domain_stats[domain]["scores"].append(pct)
        if pct >= 60:
            domain_stats[domain]["passed"] += 1
        
        skill_stats[skill]["tasks"] += 1
        skill_stats[skill]["scores"].append(pct)
        skill_stats[skill]["parent"] = skill_parent
        if pct >= 60:
            skill_stats[skill]["passed"] += 1
    
    # Build star map data
    star_map = {
        "domains": {},
        "skills": {},
    }
    
    for domain, stats in sorted(domain_stats.items(), key=lambda x: -sum(x[1]["scores"])/max(len(x[1]["scores"]),1)):
        avg = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0
        star_map["domains"][domain] = {
            "tasks": stats["tasks"],
            "passed": stats["passed"],
            "pct": round(avg, 1),
        }
    
    for skill, stats in sorted(skill_stats.items(), key=lambda x: -sum(x[1]["scores"])/max(len(x[1]["scores"]),1)):
        avg = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0
        star_map["skills"][skill] = {
            "tasks": stats["tasks"],
            "passed": stats["passed"],
            "pct": round(avg, 1),
            "parent": stats["parent"],
        }
    
    # Also include difficulty breakdown
    diff_stats = defaultdict(lambda: {"tasks": 0, "scores": []})
    for result in tagged_results:
        grade = result.get("auto_grade", {})
        difficulty = grade.get("difficulty", "unknown")
        pct = grade.get("percentage", 0)
        diff_stats[difficulty]["tasks"] += 1
        diff_stats[difficulty]["scores"].append(pct)
    
    star_map["difficulty"] = {}
    for diff, stats in diff_stats.items():
        avg = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0
        star_map["difficulty"][diff] = {
            "tasks": stats["tasks"],
            "pct": round(avg, 1),
        }
    
    # Save
    output = {
        "model": tagged_data.get("model", "Unknown"),
        "star_map": star_map,
        "total_tasks": len(tagged_results),
        "overall_avg": round(
            sum(r.get("auto_grade", {}).get("percentage", 0) for r in tagged_results) / max(len(tagged_results), 1),
            1
        ),
        "results": tagged_results,
    }
    
    out_path = Path(str(base) + ".star_map.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  STAR MAP DATA — {output['model']}")
    print(f"  Overall: {output['overall_avg']}%")
    print(f"{'='*60}")
    
    print(f"\n  BY DOMAIN:")
    print(f"  {'Domain':<45} {'Avg%':>6} {'Tasks':>6}")
    print(f"  {'─'*43}  {'─'*5}  {'─'*5}")
    for domain, data in star_map["domains"].items():
        color = "🟢" if data["pct"] >= 70 else "🟡" if data["pct"] >= 50 else "🔴"
        print(f"  {color} {domain:<43} {data['pct']:>5.1f}% {data['tasks']:>5}")
    
    print(f"\n  BY SKILL:")
    print(f"  {'Skill':<45} {'Avg%':>6} {'Tasks':>6}")
    print(f"  {'─'*43}  {'─'*5}  {'─'*5}")
    for skill, data in star_map["skills"].items():
        color = "🟢" if data["pct"] >= 70 else "🟡" if data["pct"] >= 50 else "🔴"
        print(f"  {color} {skill:<43} {data['pct']:>5.1f}% {data['tasks']:>5}")
    
    print(f"\n  BY DIFFICULTY:")
    for diff in ["easy", "medium", "hard"]:
        if diff in star_map["difficulty"]:
            data = star_map["difficulty"][diff]
            color = "🟢" if data["pct"] >= 70 else "🟡" if data["pct"] >= 50 else "🔴"
            print(f"  {color} {diff:<43} {data['pct']:>5.1f}% {data['tasks']:>5}")
    
    print(f"\n  ✓ Star map data saved to: {out_path}")
    print(f"  Upload this file to the star map visualization")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python merge_scores.py benchmark_results/results_TIMESTAMP.json")
        sys.exit(1)
    merge(sys.argv[1])

"""
Manual Grading Script for Benchmark Results
=============================================
Walk through each test result, see the response, and score it
against the evaluation criteria.

Usage:
    python grade_results.py results_file.json
    python grade_results.py results_file.json --category coding
    python grade_results.py results_file.json --resume  # Continue where you left off
"""

import json
import sys
import os
from pathlib import Path
from datetime import datetime


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def print_wrapped(text, width=80, indent=4):
    """Print text with word wrapping."""
    prefix = " " * indent
    words = text.split()
    line = prefix
    for word in words:
        if len(line) + len(word) + 1 > width:
            print(line)
            line = prefix + word
        else:
            line = line + " " + word if line.strip() else prefix + word
    if line.strip():
        print(line)


def grade_results(results_file, category_filter=None, resume=False):
    with open(results_file) as f:
        data = json.load(f)

    results = data["results"]
    model = data["model"]

    # Filter by category if specified
    if category_filter:
        results = [r for r in results if r["category"] == category_filter]

    if not results:
        print("No results to grade.")
        return

    # Load existing grades if resuming
    grades_file = Path(results_file).with_suffix('.grades.json')
    existing_grades = {}
    if resume and grades_file.exists():
        with open(grades_file) as f:
            existing_grades = {g["test_id"]: g for g in json.load(f).get("grades", [])}

    grades = []
    total = len(results)

    print(f"\n{'='*70}")
    print(f"  GRADING: {model}")
    print(f"  {total} responses to grade")
    if category_filter:
        print(f"  Category filter: {category_filter}")
    print(f"{'='*70}")
    input("\n  Press Enter to start grading...\n")

    for i, r in enumerate(results):
        # Skip already graded if resuming
        if resume and r["test_id"] in existing_grades:
            grades.append(existing_grades[r["test_id"]])
            continue

        clear_screen()
        print(f"\n  [{i+1}/{total}] {r['test_id']} — {r['name']}")
        print(f"  Category: {r['category']}/{r['subcategory']} | Difficulty: {r['difficulty']}")
        print(f"  Latency: {r['latency_seconds']}s | Tokens/s: {r['tokens_per_second']}")
        print(f"\n{'─'*70}")
        print("  PROMPT:")
        print(f"{'─'*70}")
        print_wrapped(r["prompt"])

        print(f"\n{'─'*70}")
        print("  MODEL RESPONSE:")
        print(f"{'─'*70}")
        # Show full response
        for line in r["response"].split('\n'):
            print(f"    {line}")

        # Show evaluation criteria
        criteria = json.loads(r.get("notes", "{}")).get("criteria", [])
        print(f"\n{'─'*70}")
        print("  EVALUATION CRITERIA:")
        print(f"{'─'*70}")
        criteria_scores = {}
        for j, criterion in enumerate(criteria, 1):
            print(f"    {j}. {criterion}")

        # Auto-check results
        if r.get("scores"):
            print(f"\n  Auto-checks:")
            for name, check in r["scores"].items():
                icon = "✓" if check["passed"] else "✗"
                print(f"    {icon} {name}: {check['detail']}")

        # Score each criterion
        print(f"\n{'─'*70}")
        print("  SCORING (for each criterion: 0=fail, 1=partial, 2=pass)")
        print(f"{'─'*70}")

        for j, criterion in enumerate(criteria, 1):
            while True:
                score = input(f"    [{j}] {criterion}: ").strip()
                if score in ('0', '1', '2'):
                    criteria_scores[criterion] = int(score)
                    break
                elif score == 'q':
                    print("\n  Saving progress and quitting...")
                    save_grades(grades_file, model, grades)
                    return
                elif score == 's':
                    print("    Skipping this test...")
                    criteria_scores = None
                    break
                else:
                    print("    Enter 0, 1, or 2 (or 'q' to quit, 's' to skip)")

            if criteria_scores is None:
                break

        if criteria_scores is None:
            continue

        # Overall notes
        notes = input("\n    Notes (optional, press Enter to skip): ").strip()

        total_score = sum(criteria_scores.values())
        max_score = len(criteria) * 2
        pct = (total_score / max_score * 100) if max_score > 0 else 0

        grade = {
            "test_id": r["test_id"],
            "category": r["category"],
            "subcategory": r["subcategory"],
            "name": r["name"],
            "difficulty": r["difficulty"],
            "criteria_scores": criteria_scores,
            "total_score": total_score,
            "max_score": max_score,
            "percentage": round(pct, 1),
            "notes": notes,
            "graded_at": datetime.now().isoformat(),
        }
        grades.append(grade)

        print(f"\n    Score: {total_score}/{max_score} ({pct:.0f}%)")

        if i < total - 1:
            input("\n    Press Enter for next test...")

    # Save all grades
    save_grades(grades_file, model, grades)
    print_grade_summary(grades)


def save_grades(grades_file, model, grades):
    output = {
        "model": model,
        "graded_at": datetime.now().isoformat(),
        "grades": grades,
    }
    with open(grades_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Grades saved to: {grades_file}")


def print_grade_summary(grades):
    if not grades:
        return

    print(f"\n{'='*70}")
    print(f"  GRADING SUMMARY")
    print(f"{'='*70}\n")

    categories = {}
    for g in grades:
        cat = g["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "max": 0, "count": 0}
        categories[cat]["total"] += g["total_score"]
        categories[cat]["max"] += g["max_score"]
        categories[cat]["count"] += 1

    overall_total = 0
    overall_max = 0

    print(f"  {'Category':<20} {'Score':>10} {'Pct':>8} {'Tests':>6}")
    print(f"  {'─'*18}  {'─'*10} {'─'*8} {'─'*6}")

    for cat_name, cat in sorted(categories.items()):
        pct = (cat["total"] / cat["max"] * 100) if cat["max"] > 0 else 0
        print(f"  {cat_name:<20} {cat['total']:>4}/{cat['max']:<5} {pct:>6.1f}% {cat['count']:>6}")
        overall_total += cat["total"]
        overall_max += cat["max"]

    overall_pct = (overall_total / overall_max * 100) if overall_max > 0 else 0
    print(f"\n  {'OVERALL':<20} {overall_total:>4}/{overall_max:<5} {overall_pct:>6.1f}%")

    # Difficulty breakdown
    difficulties = {}
    for g in grades:
        d = g["difficulty"]
        if d not in difficulties:
            difficulties[d] = {"total": 0, "max": 0}
        difficulties[d]["total"] += g["total_score"]
        difficulties[d]["max"] += g["max_score"]

    print(f"\n  By Difficulty:")
    for diff in ["easy", "medium", "hard"]:
        if diff in difficulties:
            d = difficulties[diff]
            pct = (d["total"] / d["max"] * 100) if d["max"] > 0 else 0
            print(f"    {diff:<10} {d['total']:>4}/{d['max']:<5} ({pct:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python grade_results.py <results_file.json> [--category X] [--resume]")
        sys.exit(1)

    results_file = sys.argv[1]
    category = None
    resume = False

    for arg in sys.argv[2:]:
        if arg == "--resume":
            resume = True
        elif arg == "--category" or (category is None and not arg.startswith("--")):
            if arg == "--category":
                category = sys.argv[sys.argv.index(arg) + 1]
            else:
                category = arg

    grade_results(results_file, category, resume)

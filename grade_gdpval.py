"""
GDPval Results Grader
=====================
Interactive grading for GDPval benchmark results.
Walk through each task's response and grade it on a 1-5 scale.

Uses a simplified rubric inspired by GDPval's methodology:
- Grade each response vs what a professional would produce
- Score 1-5 on multiple dimensions

Usage:
    python grade_gdpval.py gdpval_results/gdpval_results_TIMESTAMP.json
    python grade_gdpval.py results.json --sector "Finance and insurance"
    python grade_gdpval.py results.json --resume
"""

import json
import sys
import os
from pathlib import Path
from datetime import datetime


RUBRIC = {
    "completeness": "Does the response address ALL parts of the task? (1=missed most, 5=fully complete)",
    "accuracy": "Is the content factually correct and professionally sound? (1=major errors, 5=expert-level)",
    "format": "Is the deliverable in the right format/structure? (1=wrong format, 5=perfectly formatted)",
    "professionalism": "Would a real professional find this usable as a starting point? (1=useless, 5=ready to use)",
    "specificity": "Does it include specific, concrete details vs generic filler? (1=all generic, 5=highly specific)",
}


def clear():
    os.system('cls' if os.name == 'nt' else 'clear')


def grade(results_file, sector_filter=None, resume=False):
    with open(results_file) as f:
        data = json.load(f)

    results = data["results"]
    model = data["model"]

    # Filter
    if sector_filter:
        results = [r for r in results if r["sector"].lower() == sector_filter.lower()]

    # Skip errors
    results = [r for r in results if not r.get("error")]

    if not results:
        print("No results to grade.")
        return

    # Resume support
    grades_file = Path(results_file).with_suffix('.gdpval_grades.json')
    existing = {}
    if resume and grades_file.exists():
        with open(grades_file) as f:
            existing = {g["task_id"]: g for g in json.load(f).get("grades", [])}

    grades = []
    total = len(results)

    print(f"\n{'='*70}")
    print(f"  GDPval GRADING — {model}")
    print(f"  {total} responses to grade")
    print(f"  Rubric dimensions: {', '.join(RUBRIC.keys())}")
    print(f"  Scale: 1 (poor) to 5 (expert-level)")
    print(f"{'='*70}")
    print(f"\n  Commands: 1-5 to score, 's' to skip, 'q' to save & quit\n")
    input("  Press Enter to start...")

    for i, r in enumerate(results):
        if resume and r["task_id"] in existing:
            grades.append(existing[r["task_id"]])
            continue

        clear()
        print(f"\n  [{i+1}/{total}] {r['task_id']}")
        print(f"  Sector: {r['sector']} | Occupation: {r['occupation']}")
        print(f"  Files: {r['num_reference_files']} | Latency: {r['latency_seconds']}s | Words: {r['response_word_count']}")

        # Show prompt preview
        print(f"\n{'─'*70}")
        print("  TASK PROMPT (first 500 chars):")
        print(f"{'─'*70}")
        prompt = r.get("prompt_preview", "")[:500]
        for line in prompt.split('\n'):
            print(f"    {line}")

        # Show response
        print(f"\n{'─'*70}")
        print("  MODEL RESPONSE:")
        print(f"{'─'*70}")
        response = r["response"]
        # Show first 2000 chars, indicate if truncated
        display = response[:2000]
        for line in display.split('\n'):
            print(f"    {line}")
        if len(response) > 2000:
            print(f"\n    ... [{len(response) - 2000} more characters, {r['response_word_count']} total words]")

        # Score each dimension
        print(f"\n{'─'*70}")
        print("  SCORING (1=poor, 2=below avg, 3=acceptable, 4=good, 5=expert)")
        print(f"{'─'*70}")

        scores = {}
        skip = False
        for dim, description in RUBRIC.items():
            while True:
                val = input(f"    {dim}: {description}\n    Score: ").strip()
                if val in ('1', '2', '3', '4', '5'):
                    scores[dim] = int(val)
                    break
                elif val == 's':
                    skip = True
                    break
                elif val == 'q':
                    _save(grades_file, model, grades)
                    return
                else:
                    print("      Enter 1-5, 's' to skip, or 'q' to quit")
            if skip:
                break

        if skip:
            continue

        notes = input("\n    Notes (optional): ").strip()

        avg = sum(scores.values()) / len(scores)
        grade_entry = {
            "task_id": r["task_id"],
            "sector": r["sector"],
            "occupation": r["occupation"],
            "scores": scores,
            "average": round(avg, 2),
            "notes": notes,
            "graded_at": datetime.now().isoformat(),
        }
        grades.append(grade_entry)

        print(f"\n    Average: {avg:.1f}/5.0")

        if i < total - 1:
            input("\n    Press Enter for next...")

    _save(grades_file, model, grades)
    _print_summary(grades)


def _save(path, model, grades):
    with open(path, "w") as f:
        json.dump({"model": model, "grades": grades, "saved_at": datetime.now().isoformat()}, f, indent=2)
    print(f"\n  Saved {len(grades)} grades to: {path}")


def _print_summary(grades):
    if not grades:
        return

    print(f"\n{'='*70}")
    print(f"  GDPval GRADING SUMMARY")
    print(f"{'='*70}\n")

    # Overall
    all_avgs = [g["average"] for g in grades]
    overall = sum(all_avgs) / len(all_avgs) if all_avgs else 0
    print(f"  Overall average: {overall:.2f}/5.0 ({len(grades)} tasks graded)\n")

    # By dimension
    print(f"  By dimension:")
    for dim in RUBRIC:
        vals = [g["scores"][dim] for g in grades if dim in g.get("scores", {})]
        if vals:
            avg = sum(vals) / len(vals)
            print(f"    {dim:<20} {avg:.2f}/5.0")

    # By sector
    print(f"\n  By sector:")
    sectors = {}
    for g in grades:
        s = g["sector"]
        if s not in sectors:
            sectors[s] = []
        sectors[s].append(g["average"])

    for sector in sorted(sectors, key=lambda s: sum(sectors[s])/len(sectors[s]), reverse=True):
        avgs = sectors[sector]
        avg = sum(avgs) / len(avgs)
        print(f"    {sector:<45} {avg:.2f}/5.0 ({len(avgs)} tasks)")

    # By occupation (top & bottom 5)
    occs = {}
    for g in grades:
        o = g["occupation"]
        if o not in occs:
            occs[o] = []
        occs[o].append(g["average"])

    sorted_occs = sorted(occs.items(), key=lambda x: sum(x[1])/len(x[1]), reverse=True)

    if len(sorted_occs) > 5:
        print(f"\n  Top 5 occupations:")
        for occ, avgs in sorted_occs[:5]:
            avg = sum(avgs) / len(avgs)
            print(f"    {occ:<50} {avg:.2f}/5.0")

        print(f"\n  Bottom 5 occupations:")
        for occ, avgs in sorted_occs[-5:]:
            avg = sum(avgs) / len(avgs)
            print(f"    {occ:<50} {avg:.2f}/5.0")

    # Interpretation guide
    print(f"""
{'─'*70}
  INTERPRETATION GUIDE

  1.0-2.0  Model output is not usable for this occupation
  2.0-3.0  Could serve as a rough starting point with heavy editing
  3.0-4.0  Usable draft that needs professional review
  4.0-5.0  Near professional quality (unlikely for a 3B model)

  Compare your scores against frontier model win rates:
    Claude Opus 4.1:  ~48% win+tie rate vs human experts
    GPT-5:            ~35% win+tie rate
    GPT-4o:           ~12% win+tie rate

  A score of 3.0+ on your 3B model would be impressive for any task.
{'─'*70}
""")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python grade_gdpval.py <results_file.json> [--sector X] [--resume]")
        sys.exit(1)

    results_file = sys.argv[1]
    sector = None
    resume = False

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--sector" and i + 1 < len(sys.argv):
            sector = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--resume":
            resume = True
            i += 1
        else:
            i += 1

    grade(results_file, sector, resume)

"""
LLM-as-Judge Auto-Grader
=========================
Automatically grades benchmark results using Claude as a judge.
Same approach used by GDPval and the CMU/Stanford AI4Work paper.

Usage:
    export ANTHROPIC_API_KEY=your-key-here
    python auto_grade.py benchmark_results/results_TIMESTAMP.json
    python auto_grade.py gdpval_results/gdpval_results_TIMESTAMP.json --type gdpval
"""

import json
import sys
import os
import time
import argparse
from pathlib import Path
from datetime import datetime

try:
    import anthropic
except ImportError:
    print("Install the Anthropic SDK first:")
    print("  pip install anthropic")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
JUDGE_MODEL = "claude-sonnet-4-5-20250929"
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds


# ──────────────────────────────────────────────────────────────
# GRADING PROMPTS
# ──────────────────────────────────────────────────────────────
CUSTOM_BENCHMARK_PROMPT = """You are an expert evaluator grading an AI model's response to a work task.

## Task Prompt
{prompt}

## Model Response
{response}

## Evaluation Criteria
{criteria}

## Instructions
Score EACH criterion on this scale:
- 0 = Fail (criterion not met at all)
- 1 = Partial (partially met, significant issues)
- 2 = Pass (criterion fully met)

Respond with ONLY a JSON object in this exact format, no other text:
{{
  "scores": {{
    "criterion_1": {{"score": 0, "reason": "brief explanation"}},
    "criterion_2": {{"score": 2, "reason": "brief explanation"}}
  }},
  "total_score": 0,
  "max_score": 0,
  "overall_notes": "1-2 sentence summary of quality"
}}

Replace criterion_1, criterion_2 etc with the actual criterion text. Include ALL criteria listed above."""


GDPVAL_BENCHMARK_PROMPT = """You are an expert professional evaluator. Grade this AI model's response to a real-world work task.

## Sector
{sector}

## Occupation
{occupation}

## Task Prompt
{prompt}

## Model Response
{response}

## Instructions
Score the response on these 5 dimensions (1-5 scale each):

1. **Completeness** (1-5): Does the response address ALL parts of the task?
   1=missed most requirements, 3=addressed main points but gaps, 5=fully complete

2. **Accuracy** (1-5): Is the content factually correct and professionally sound?
   1=major errors or nonsense, 3=mostly correct with some issues, 5=expert-level accuracy

3. **Format** (1-5): Is the deliverable structured appropriately for the task?
   1=wrong format entirely, 3=acceptable structure, 5=perfectly formatted

4. **Professionalism** (1-5): Would a real professional find this usable as a starting point?
   1=completely useless, 3=needs significant editing, 5=ready to use

5. **Specificity** (1-5): Does it include specific, concrete details vs generic filler?
   1=all generic boilerplate, 3=mix of specific and generic, 5=highly specific and detailed

Respond with ONLY a JSON object in this exact format, no other text:
{{
  "scores": {{
    "completeness": {{"score": 3, "reason": "brief explanation"}},
    "accuracy": {{"score": 3, "reason": "brief explanation"}},
    "format": {{"score": 3, "reason": "brief explanation"}},
    "professionalism": {{"score": 3, "reason": "brief explanation"}},
    "specificity": {{"score": 3, "reason": "brief explanation"}}
  }},
  "total_score": 0,
  "max_score": 25,
  "percentage": 0.0,
  "overall_notes": "1-2 sentence summary"
}}"""


# ──────────────────────────────────────────────────────────────
# AUTO-GRADER
# ──────────────────────────────────────────────────────────────
class AutoGrader:
    def __init__(self):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("\n  ✗ ANTHROPIC_API_KEY not set.")
            print("  Run: export ANTHROPIC_API_KEY=your-key-here")
            print("  Get a key at: https://console.anthropic.com/\n")
            sys.exit(1)

        self.client = anthropic.Anthropic(api_key=api_key)
        self.grades = []
        self.errors = []

    def grade_custom_task(self, result: dict) -> dict:
        """Grade a result from run_benchmarks.py"""
        prompt = result.get("prompt", "")
        response = result.get("response", "")
        notes = json.loads(result.get("notes", "{}"))
        criteria = notes.get("criteria", [])

        if not response.strip():
            return {
                "test_id": result.get("test_id", "unknown"),
                "error": "Empty response",
                "total_score": 0,
                "max_score": len(criteria) * 2,
            }

        criteria_text = "\n".join(f"- {c}" for c in criteria)

        judge_prompt = CUSTOM_BENCHMARK_PROMPT.format(
            prompt=prompt[:3000],
            response=response[:3000],
            criteria=criteria_text,
        )

        return self._call_judge(result, judge_prompt, "custom")

    def grade_gdpval_task(self, result: dict) -> dict:
        """Grade a result from run_gdpval.py"""
        prompt = result.get("prompt_preview", "") or result.get("prompt", "")
        response = result.get("response", "")
        sector = result.get("sector", "Unknown")
        occupation = result.get("occupation", "Unknown")

        if not response.strip():
            return {
                "task_id": result.get("task_id", "unknown"),
                "error": "Empty response",
                "total_score": 0,
                "max_score": 25,
            }

        judge_prompt = GDPVAL_BENCHMARK_PROMPT.format(
            sector=sector,
            occupation=occupation,
            prompt=prompt[:3000],
            response=response[:3000],
        )

        return self._call_judge(result, judge_prompt, "gdpval")

    def _call_judge(self, result: dict, judge_prompt: str, task_type: str) -> dict:
        """Call Claude to judge a response."""
        task_id = result.get("test_id", result.get("task_id", "unknown"))

        for attempt in range(MAX_RETRIES):
            try:
                message = self.client.messages.create(
                    model=JUDGE_MODEL,
                    max_tokens=1000,
                    messages=[{"role": "user", "content": judge_prompt}],
                )

                response_text = message.content[0].text.strip()

                # Clean markdown wrapping if present
                if response_text.startswith("```"):
                    response_text = response_text.split("\n", 1)[-1]
                    if response_text.endswith("```"):
                        response_text = response_text[:-3]
                    response_text = response_text.strip()

                grade = json.loads(response_text)

                # Calculate totals if not present
                if "total_score" not in grade or grade["total_score"] == 0:
                    scores = grade.get("scores", {})
                    total = sum(s["score"] for s in scores.values())
                    grade["total_score"] = total

                    if task_type == "custom":
                        grade["max_score"] = len(scores) * 2
                    else:
                        grade["max_score"] = len(scores) * 5

                if grade["max_score"] > 0:
                    grade["percentage"] = round(
                        grade["total_score"] / grade["max_score"] * 100, 1
                    )

                grade["task_id"] = task_id
                grade["task_type"] = task_type

                if task_type == "gdpval":
                    grade["sector"] = result.get("sector", "")
                    grade["occupation"] = result.get("occupation", "")
                else:
                    grade["category"] = result.get("category", "")
                    grade["subcategory"] = result.get("subcategory", "")
                    grade["difficulty"] = result.get("difficulty", "")

                return grade

            except json.JSONDecodeError as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                    continue
                return {
                    "task_id": task_id,
                    "error": f"JSON parse error: {e}",
                    "raw_response": response_text[:500],
                }

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                    continue
                return {
                    "task_id": task_id,
                    "error": str(e),
                }

    def grade_file(self, results_path: str, task_type: str = "auto") -> list:
        """Grade all results in a file."""
        with open(results_path) as f:
            data = json.load(f)

        results = data.get("results", [])
        model = data.get("model", "Unknown")

        # Auto-detect type
        if task_type == "auto":
            if results and "sector" in results[0]:
                task_type = "gdpval"
            else:
                task_type = "custom"

        total = len(results)
        print(f"\n{'='*60}")
        print(f"  AUTO-GRADING with Claude ({JUDGE_MODEL})")
        print(f"  Model under test: {model}")
        print(f"  Tasks to grade: {total}")
        print(f"  Type: {task_type}")
        print(f"  Estimated cost: ~${total * 0.01:.2f}")
        print(f"{'='*60}\n")

        self.grades = []
        self.errors = []

        for i, result in enumerate(results, 1):
            task_id = result.get("test_id", result.get("task_id", f"task-{i}"))
            print(f"  [{i}/{total}] Grading {task_id}...", end=" ", flush=True)

            if task_type == "gdpval":
                grade = self.grade_gdpval_task(result)
            else:
                grade = self.grade_custom_task(result)

            if "error" in grade:
                print(f"✗ {grade['error']}")
                self.errors.append(grade)
            else:
                pct = grade.get("percentage", 0)
                print(f"✓ {pct}%")
                self.grades.append(grade)

            # Small delay to avoid rate limits
            if i < total:
                time.sleep(1)

        return self.grades

    def save_grades(self, results_path: str):
        """Save grades and print summary."""
        grades_path = Path(results_path).with_suffix(".auto_grades.json")

        output = {
            "judge_model": JUDGE_MODEL,
            "graded_at": datetime.now().isoformat(),
            "total_graded": len(self.grades),
            "total_errors": len(self.errors),
            "grades": self.grades,
            "errors": self.errors,
        }

        with open(grades_path, "w") as f:
            json.dump(output, f, indent=2)

        print(f"\n  Grades saved to: {grades_path}")
        self._print_summary()

        return grades_path

    def _print_summary(self):
        """Print grading summary."""
        if not self.grades:
            print("\n  No successful grades to summarize.")
            return

        print(f"\n{'='*60}")
        print(f"  AUTO-GRADING SUMMARY")
        print(f"{'='*60}")

        # Overall
        percentages = [g["percentage"] for g in self.grades if "percentage" in g]
        if percentages:
            avg = sum(percentages) / len(percentages)
            print(f"\n  Overall average: {avg:.1f}%")
            print(f"  Tasks graded: {len(self.grades)}")
            print(f"  Errors: {len(self.errors)}")

        # By category (custom) or sector (gdpval)
        group_key = "category" if self.grades[0].get("task_type") == "custom" else "sector"

        if group_key:
            groups = {}
            for g in self.grades:
                key = g.get(group_key, "Unknown")
                if key not in groups:
                    groups[key] = []
                groups[key].append(g.get("percentage", 0))

            print(f"\n  By {group_key}:")
            for key in sorted(groups, key=lambda k: sum(groups[k])/len(groups[k]), reverse=True):
                vals = groups[key]
                avg = sum(vals) / len(vals)
                print(f"    {key:<40} {avg:>5.1f}% ({len(vals)} tasks)")

        # By difficulty (custom only)
        if self.grades[0].get("task_type") == "custom":
            diffs = {}
            for g in self.grades:
                d = g.get("difficulty", "unknown")
                if d not in diffs:
                    diffs[d] = []
                diffs[d].append(g.get("percentage", 0))

            if diffs:
                print(f"\n  By difficulty:")
                for d in ["easy", "medium", "hard"]:
                    if d in diffs:
                        vals = diffs[d]
                        avg = sum(vals) / len(vals)
                        print(f"    {d:<40} {avg:>5.1f}% ({len(vals)} tasks)")

        # Score distribution
        if percentages:
            excellent = sum(1 for p in percentages if p >= 80)
            good = sum(1 for p in percentages if 60 <= p < 80)
            fair = sum(1 for p in percentages if 40 <= p < 60)
            poor = sum(1 for p in percentages if p < 40)

            print(f"\n  Score distribution:")
            print(f"    Excellent (80%+):  {excellent}")
            print(f"    Good (60-79%):     {good}")
            print(f"    Fair (40-59%):     {fair}")
            print(f"    Poor (<40%):       {poor}")

        print()


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Auto-grade benchmark results using Claude")
    parser.add_argument("results_file", help="Path to results JSON file")
    parser.add_argument("--type", choices=["custom", "gdpval", "auto"], default="auto",
                        help="Type of results file (auto-detected by default)")
    args = parser.parse_args()

    grader = AutoGrader()
    grader.grade_file(args.results_file, args.type)
    grader.save_grades(args.results_file)


if __name__ == "__main__":
    main()

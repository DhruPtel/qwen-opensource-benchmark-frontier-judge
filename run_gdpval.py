"""
GDPval Benchmark Runner for Local Models
==========================================
Downloads OpenAI's GDPval gold set (220 real-world professional tasks)
from HuggingFace and runs them against your local Qwen2.5-3B model.

Dataset: https://huggingface.co/datasets/openai/gdpval
Paper:   https://arxiv.org/abs/2510.04374

The GDPval gold set contains 220 tasks across 44 occupations and 9 sectors,
each designed by professionals with 14+ years of experience. Tasks include
things like drafting legal briefs, creating engineering blueprints, writing
customer support responses, and building production schedules.

Usage:
    pip install datasets transformers torch accelerate

    python run_gdpval.py                              # Run all 220 tasks
    python run_gdpval.py --sector "Finance and insurance"  # One sector
    python run_gdpval.py --occupation "Software developers" # One occupation
    python run_gdpval.py --max-tasks 10                    # Quick test
    python run_gdpval.py --list                            # List all tasks
    python run_gdpval.py --text-only                       # Skip tasks needing files
"""

import json
import time
import argparse
import os
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEVICE = "auto"
DTYPE = "auto"
MAX_NEW_TOKENS = 2048       # GDPval tasks need longer outputs
TEMPERATURE = 0.7
RESULTS_DIR = Path("./gdpval_results")


@dataclass
class GDPvalResult:
    task_id: str
    sector: str
    occupation: str
    prompt_preview: str       # First 200 chars of prompt
    has_reference_files: bool
    num_reference_files: int
    response: str
    latency_seconds: float
    tokens_generated: int
    tokens_per_second: float
    response_word_count: int
    error: Optional[str] = None


# ──────────────────────────────────────────────────────────────
# DATASET LOADER
# ──────────────────────────────────────────────────────────────
class GDPvalDataset:
    """Loads and manages the GDPval gold set from HuggingFace."""

    def __init__(self):
        self.dataset = None
        self.tasks = []

    def load(self):
        """Download and load the GDPval dataset."""
        print("\n  Loading GDPval dataset from HuggingFace...")
        print("  Repository: openai/gdpval")
        print("  (First run will download ~1.6GB including reference files)\n")

        try:
            from datasets import load_dataset
            self.dataset = load_dataset("openai/gdpval", split="train")
            print(f"  ✓ Loaded {len(self.dataset)} tasks\n")
            self._parse_tasks()
            return True
        except Exception as e:
            print(f"  ✗ Failed to load dataset: {e}")
            print(f"\n  Make sure you have the datasets library installed:")
            print(f"    pip install datasets")
            print(f"\n  If you get auth errors, you may need to:")
            print(f"    pip install huggingface_hub")
            print(f"    huggingface-cli login")
            return False

    def _parse_tasks(self):
        """Parse dataset into structured task list."""
        self.tasks = []
        for i, row in enumerate(self.dataset):
            task = {
                "index": i,
                "task_id": row.get("task_id", f"gdpval-{i}"),
                "sector": row.get("sector", "Unknown"),
                "occupation": row.get("occupation", "Unknown"),
                "prompt": row.get("prompt", ""),
                "reference_files": row.get("reference_files", []) or [],
                "reference_file_urls": row.get("reference_file_urls", []) or [],
                "reference_file_hf_uris": row.get("reference_file_hf_uris", []) or [],
            }
            self.tasks.append(task)

    def get_sectors(self) -> list[str]:
        return sorted(set(t["sector"] for t in self.tasks))

    def get_occupations(self) -> list[str]:
        return sorted(set(t["occupation"] for t in self.tasks))

    def get_tasks(self, sector=None, occupation=None, text_only=False, max_tasks=None):
        """Filter tasks by sector, occupation, or text-only mode."""
        filtered = self.tasks

        if sector:
            filtered = [t for t in filtered if t["sector"].lower() == sector.lower()]
        if occupation:
            filtered = [t for t in filtered if t["occupation"].lower() == occupation.lower()]
        if text_only:
            # Only include tasks with no reference files (pure text prompts)
            filtered = [t for t in filtered if len(t["reference_files"]) == 0]
        if max_tasks:
            filtered = filtered[:max_tasks]

        return filtered

    def print_overview(self):
        """Print dataset overview."""
        sectors = {}
        for t in self.tasks:
            sector = t["sector"]
            occ = t["occupation"]
            if sector not in sectors:
                sectors[sector] = {}
            if occ not in sectors[sector]:
                sectors[sector][occ] = 0
            sectors[sector][occ] += 1

        print(f"\n{'='*70}")
        print(f"  GDPval Gold Set Overview — {len(self.tasks)} tasks")
        print(f"{'='*70}\n")

        for sector in sorted(sectors.keys()):
            occs = sectors[sector]
            total = sum(occs.values())
            print(f"  {sector} ({total} tasks)")
            for occ in sorted(occs.keys()):
                count = occs[occ]
                print(f"    └─ {occ}: {count} tasks")
            print()

        # Stats on reference files
        with_files = sum(1 for t in self.tasks if len(t["reference_files"]) > 0)
        text_only = len(self.tasks) - with_files
        print(f"  Tasks with reference files: {with_files}")
        print(f"  Text-only tasks: {text_only}")
        print(f"\n  Tip: Use --text-only to skip tasks requiring file analysis")
        print(f"       (A 3B model can't process images/PDFs anyway)\n")


# ──────────────────────────────────────────────────────────────
# MODEL RUNNER
# ──────────────────────────────────────────────────────────────
class GDPvalRunner:
    """Runs GDPval tasks against a local model."""

    def __init__(self, model_id=MODEL_ID, device=DEVICE, dtype=DTYPE):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None
        self.results: list[GDPvalResult] = []

    def load_model(self):
        """Load model and tokenizer."""
        print(f"\n{'='*70}")
        print(f"  Loading model: {self.model_id}")
        print(f"  Device: {self.device} | Dtype: {self.dtype}")
        print(f"{'='*70}\n")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )

            dtype_map = {
                "auto": "auto",
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype_map.get(self.dtype, "auto"),
                device_map=self.device,
                trust_remote_code=True,
            )
            params = sum(p.numel() for p in self.model.parameters())
            print(f"  ✓ Model loaded ({params:,} parameters)")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load model: {e}")
            return False

    def build_prompt(self, task: dict) -> str:
        """Build the prompt for a GDPval task.
        
        For tasks with reference files, we note that the files exist
        but can't be processed by a text-only model. The model should
        still attempt the task with the text prompt alone.
        """
        prompt = task["prompt"]

        # If there are reference files, add a note
        ref_files = task["reference_files"]
        if ref_files:
            file_note = (
                f"\n\n[Note: This task originally includes {len(ref_files)} reference file(s): "
                f"{', '.join(ref_files)}. "
                f"These files are not available in this text-only evaluation. "
                f"Please complete the task as best you can based on the text prompt alone.]"
            )
            prompt += file_note

        return prompt

    def generate(self, prompt: str) -> tuple[str, float, int]:
        """Generate response. Returns (text, latency_secs, token_count)."""
        import torch

        messages = [
            {"role": "system", "content": (
                "You are an experienced professional completing a real work task. "
                "Provide a thorough, high-quality deliverable as requested. "
                "Be specific, professional, and complete."
            )},
            {"role": "user", "content": prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        start = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency = time.time() - start

        new_tokens = outputs[0][input_len:]
        token_count = len(new_tokens)
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return response, latency, token_count

    def run_task(self, task: dict, task_num: int, total: int) -> GDPvalResult:
        """Run a single GDPval task."""
        prompt = self.build_prompt(task)
        has_files = len(task["reference_files"]) > 0

        print(f"\n  [{task_num}/{total}] {task['task_id']}")
        print(f"  Sector: {task['sector']}")
        print(f"  Occupation: {task['occupation']}")
        print(f"  Reference files: {len(task['reference_files'])}")
        print(f"  Prompt preview: {task['prompt'][:100]}...")

        try:
            response, latency, token_count = self.generate(prompt)
            tps = token_count / latency if latency > 0 else 0
            word_count = len(response.split())

            print(f"  ✓ Done in {latency:.1f}s ({tps:.1f} tok/s, {word_count} words)")

            result = GDPvalResult(
                task_id=task["task_id"],
                sector=task["sector"],
                occupation=task["occupation"],
                prompt_preview=task["prompt"][:200],
                has_reference_files=has_files,
                num_reference_files=len(task["reference_files"]),
                response=response,
                latency_seconds=round(latency, 2),
                tokens_generated=token_count,
                tokens_per_second=round(tps, 1),
                response_word_count=word_count,
            )
        except Exception as e:
            print(f"  ✗ Error: {e}")
            result = GDPvalResult(
                task_id=task["task_id"],
                sector=task["sector"],
                occupation=task["occupation"],
                prompt_preview=task["prompt"][:200],
                has_reference_files=has_files,
                num_reference_files=len(task["reference_files"]),
                response="",
                latency_seconds=0,
                tokens_generated=0,
                tokens_per_second=0,
                response_word_count=0,
                error=str(e),
            )

        self.results.append(result)
        return result

    def run_tasks(self, tasks: list[dict]):
        """Run a list of tasks."""
        total = len(tasks)
        print(f"\n{'━'*70}")
        print(f"  RUNNING GDPval: {total} tasks")
        print(f"  Model: {self.model_id}")
        print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'━'*70}")

        for i, task in enumerate(tasks, 1):
            self.run_task(task, i, total)

    def save_results(self):
        """Save results to JSON."""
        RESULTS_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Full results
        full_path = RESULTS_DIR / f"gdpval_results_{timestamp}.json"
        with open(full_path, "w") as f:
            json.dump({
                "model": self.model_id,
                "benchmark": "GDPval Gold Set (OpenAI)",
                "dataset": "openai/gdpval",
                "timestamp": timestamp,
                "total_tasks": len(self.results),
                "config": {
                    "device": self.device,
                    "dtype": self.dtype,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "temperature": TEMPERATURE,
                },
                "results": [asdict(r) for r in self.results],
            }, f, indent=2, default=str)

        print(f"\n  Results saved to: {full_path}")

        # Summary CSV for easy comparison
        csv_path = RESULTS_DIR / f"gdpval_summary_{timestamp}.csv"
        with open(csv_path, "w") as f:
            f.write("task_id,sector,occupation,latency_s,tokens,tok_per_s,words,has_files,error\n")
            for r in self.results:
                error = r.error or ""
                f.write(
                    f'"{r.task_id}","{r.sector}","{r.occupation}",'
                    f"{r.latency_seconds},{r.tokens_generated},{r.tokens_per_second},"
                    f"{r.response_word_count},{r.has_reference_files},{error}\n"
                )
        print(f"  Summary CSV: {csv_path}")

        self.print_summary()
        return full_path

    def print_summary(self):
        """Print results summary."""
        print(f"\n{'='*70}")
        print(f"  GDPval RESULTS SUMMARY — {self.model_id}")
        print(f"{'='*70}\n")

        # By sector
        sectors = {}
        for r in self.results:
            if r.sector not in sectors:
                sectors[r.sector] = {
                    "count": 0, "errors": 0, "total_latency": 0,
                    "total_tps": 0, "total_words": 0
                }
            s = sectors[r.sector]
            s["count"] += 1
            if r.error:
                s["errors"] += 1
            s["total_latency"] += r.latency_seconds
            s["total_tps"] += r.tokens_per_second
            s["total_words"] += r.response_word_count

        print(f"  {'Sector':<45} {'Tasks':>5} {'Avg s':>7} {'Avg tok/s':>10} {'Avg words':>10}")
        print(f"  {'─'*43}  {'─'*5} {'─'*7} {'─'*10} {'─'*10}")

        total_tasks = 0
        total_latency = 0
        total_errors = 0

        for sector, s in sorted(sectors.items()):
            n = s["count"]
            avg_lat = s["total_latency"] / n if n else 0
            avg_tps = s["total_tps"] / n if n else 0
            avg_words = s["total_words"] / n if n else 0
            err_str = f" ({s['errors']} err)" if s["errors"] else ""
            print(f"  {sector:<45} {n:>5} {avg_lat:>6.1f}s {avg_tps:>10.1f} {avg_words:>10.0f}{err_str}")
            total_tasks += n
            total_latency += s["total_latency"]
            total_errors += s["errors"]

        print(f"\n  Total: {total_tasks} tasks | {total_latency:.0f}s total | {total_errors} errors")

        # By occupation
        print(f"\n  Top 10 occupations by average response length:")
        occ_words = {}
        for r in self.results:
            if r.occupation not in occ_words:
                occ_words[r.occupation] = {"total": 0, "count": 0}
            occ_words[r.occupation]["total"] += r.response_word_count
            occ_words[r.occupation]["count"] += 1

        sorted_occs = sorted(
            occ_words.items(),
            key=lambda x: x[1]["total"] / x[1]["count"],
            reverse=True
        )[:10]

        for occ, data in sorted_occs:
            avg = data["total"] / data["count"]
            print(f"    {occ:<50} {avg:.0f} words avg")

        # Context for interpretation
        print(f"\n{'─'*70}")
        print(f"  HOW TO INTERPRET THESE RESULTS")
        print(f"{'─'*70}")
        print(f"""
  GDPval measures whether AI can produce professional-quality deliverables.
  Frontier models (GPT-5, Claude Opus 4.1) win or tie with human experts
  on ~35-48% of tasks. Your Qwen2.5-3B will score much lower, but that's
  expected — the goal is to find:

  1. Which SECTORS your model handles best
  2. Which OCCUPATIONS produce usable output
  3. Where the model completely fails (error or nonsense)

  To properly grade quality, you need either:
  a) Manual expert review (use grade_gdpval.py)
  b) OpenAI's automated grader at evals.openai.com
  c) LLM-as-judge using a frontier model to evaluate outputs

  The metrics above (latency, word count) are just operational stats.
  They don't tell you about QUALITY — only the grading step does that.
""")


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Run GDPval benchmark on local model")
    parser.add_argument("--model", type=str, default=MODEL_ID, help="Model ID or path")
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--dtype", type=str, default=DTYPE)
    parser.add_argument("--sector", type=str, help="Filter by sector")
    parser.add_argument("--occupation", type=str, help="Filter by occupation")
    parser.add_argument("--max-tasks", type=int, help="Limit number of tasks")
    parser.add_argument("--text-only", action="store_true",
                        help="Only run tasks that don't require reference files")
    parser.add_argument("--list", action="store_true", help="List all tasks and exit")
    args = parser.parse_args()

    # Load dataset
    ds = GDPvalDataset()
    if not ds.load():
        return

    if args.list:
        ds.print_overview()
        return

    # Get filtered tasks
    tasks = ds.get_tasks(
        sector=args.sector,
        occupation=args.occupation,
        text_only=args.text_only,
        max_tasks=args.max_tasks,
    )

    if not tasks:
        print("  No tasks match your filters.")
        print(f"\n  Available sectors: {ds.get_sectors()}")
        print(f"  Available occupations: {ds.get_occupations()}")
        return

    print(f"\n  Selected {len(tasks)} tasks to run")
    if args.sector:
        print(f"  Sector filter: {args.sector}")
    if args.occupation:
        print(f"  Occupation filter: {args.occupation}")
    if args.text_only:
        print(f"  Text-only mode: skipping tasks with reference files")

    # Load model and run
    runner = GDPvalRunner(
        model_id=args.model or MODEL_ID,
        device=args.device,
        dtype=args.dtype,
    )

    if not runner.load_model():
        return

    runner.run_tasks(tasks)
    runner.save_results()


if __name__ == "__main__":
    main()

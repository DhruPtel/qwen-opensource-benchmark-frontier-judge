# Qwen Open-Source Model Benchmark with Frontier Judge

How good are small local LLMs on real-world tasks? We benchmarked three Qwen models using Claude Sonnet 4.5 as an LLM-as-judge, testing across 126 tasks per model.

## The Headline

| Model | Practical Tasks | GDPval Professional |
|-------|:-:|:-:|
| **Qwen2.5-3B** (old gen) | 67.4% | 52.1% |
| **Qwen3.5-2B** (new gen) | 75.0% | 51.6% |
| **Qwen3.5-0.8B** (new gen) | 48.4% | 44.6% |

The newer, smaller Qwen3.5-2B beat the larger Qwen2.5-3B by 8 points on practical tasks. On professional GDPval tasks, all models converge around 50% — suggesting a capability floor for small models on expert work.

## How It Works

1. **126 real-world tasks** — 31 hand-crafted practical tasks (emails, scheduling, coding, JSON extraction) + 95 GDPval professional tasks across 9 economic sectors
2. **Run locally** — All models run in 4-bit quantization on an RTX 3060 Ti (8GB VRAM)
3. **Judged by Claude Sonnet 4.5** — Each response is scored on completeness, accuracy, format, professionalism, and specificity
4. **Scores = performance relative to frontier** — A score of 75% means "Sonnet 4.5 judged this output as 75% sufficient"

## What's In This Repo

### Scripts
| Script | Purpose |
|--------|---------|
| `run_benchmarks.py` | Runs 31 practical tasks against a local model |
| `run_gdpval.py` | Runs GDPval professional tasks from HuggingFace |
| `filter_gdpval.py` | Filters GDPval to text-compatible tasks (drops visual deliverables) |
| `auto_grade.py` | LLM-as-judge grader using Claude API |
| `grade_results.py` | Manual interactive grading tool (alternative to auto-grade) |
| `grade_gdpval.py` | Manual grading tool for GDPval results |
| `tag_taxonomy.py` | Maps results to O*NET work domains and skills |
| `merge_scores.py` | Combines auto-grade scores with taxonomy tags |
| `run_academic_benchmarks.sh` | Standard academic benchmarks via lm-evaluation-harness |
| `star_map.jsx` | Interactive radar chart visualization (React) |

### Results
Pre-computed results for all three models:
- `results/qwen25_3b_practical.json` — Qwen2.5-3B on practical tasks
- `results/qwen25_3b_gdpval.json` — Qwen2.5-3B on GDPval
- `results/qwen35_2b_practical.json` — Qwen3.5-2B on practical tasks
- `results/qwen35_2b_gdpval.json` — Qwen3.5-2B on GDPval
- `results/qwen35_08b_practical.json` — Qwen3.5-0.8B on practical tasks
- `results/qwen35_08b_gdpval.json` — Qwen3.5-0.8B on GDPval

## Quick Start

### Clone the repo
```bash
git clone https://github.com/DhruPtel/qwen-opensource-benchmark-frontier-judge.git
cd qwen-opensource-benchmark-frontier-judge
```

### Install dependencies
```bash
pip install transformers torch accelerate bitsandbytes datasets anthropic
```

### Run benchmarks
```bash
# Edit MODEL_ID in run_benchmarks.py to your model
python run_benchmarks.py

# Auto-grade with Claude
export ANTHROPIC_API_KEY=your-key-here
python auto_grade.py benchmark_results/results_TIMESTAMP.json
```

### Run GDPval
```bash
python filter_gdpval.py --save
python run_gdpval.py --text-only --max-tasks 204
python auto_grade.py gdpval_results/gdpval_results_TIMESTAMP.json --type gdpval
```

### Change models
```bash
# Just swap the MODEL_ID in the scripts
sed -i 's|Qwen/Qwen2.5-3B-Instruct|YOUR/MODEL-ID|g' run_benchmarks.py run_gdpval.py
```

## Key Findings

- **Architecture > parameter count** — Qwen3.5-2B outperformed Qwen2.5-3B despite being smaller
- **Safety improved dramatically** — 54% → 87% between old and new gen
- **Professional work hits a wall** — All models plateau around 50% on GDPval regardless of size
- **0.8B is the breaking point** — Below 1B parameters, quality drops below usable for most tasks
- **Difficulty curve matters** — The 2B barely drops on hard tasks (87% → 72%) while the 3B falls sharply (92% → 56%)

## References

- [GDPval: Evaluating AI on Real-World Tasks](https://cdn.openai.com/pdf/d5eb7428-c4e9-4a33-bd86-86dd4bcf12ce/GDPval.pdf) — OpenAI
- [How Well Does Agent Development Reflect Real-World Work?](https://arxiv.org/abs/2603.01203) — Wang et al., CMU/Stanford
- [O*NET Work Taxonomy](https://www.onetonline.org/) — U.S. Department of Labor

## Hardware

All tests ran on:
- **GPU:** NVIDIA RTX 3060 Ti (8GB VRAM)
- **Quantization:** 4-bit (BitsAndBytes NF4)
- **Judge model:** Claude Sonnet 4.5 via Anthropic API

## License

MIT

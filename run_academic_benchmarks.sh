#!/bin/bash
# ──────────────────────────────────────────────────────────────
# Academic Benchmark Runner for Qwen2.5-3B
# Uses EleutherAI's lm-evaluation-harness
# ──────────────────────────────────────────────────────────────

set -e

MODEL_ID="${1:-Qwen/Qwen2.5-3B-Instruct}"
DEVICE="${2:-cuda:0}"
OUTPUT_DIR="./academic_results"
mkdir -p "$OUTPUT_DIR"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Academic Benchmark Suite for: $MODEL_ID"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Step 1: Install lm-evaluation-harness if needed ──
if ! command -v lm_eval &> /dev/null; then
    echo ""
    echo "[1/5] Installing lm-evaluation-harness..."
    pip install lm-eval
    echo "  ✓ Installed"
else
    echo ""
    echo "[1/5] lm-evaluation-harness already installed ✓"
fi

# ── Step 2: Core Knowledge & Reasoning (MMLU subset) ──
echo ""
echo "[2/5] Running MMLU (5-shot) — General knowledge & reasoning..."
echo "  This tests broad knowledge across 57 subjects."
echo "  For a 3B model, expect scores in the 40-55% range."
echo ""
lm_eval --model hf \
    --model_args pretrained="$MODEL_ID",device_map="$DEVICE",dtype=auto,trust_remote_code=True \
    --tasks mmlu \
    --num_fewshot 5 \
    --batch_size 4 \
    --apply_chat_template \
    --output_path "$OUTPUT_DIR/mmlu" \
    2>&1 | tee "$OUTPUT_DIR/mmlu.log"

# ── Step 3: Common Sense Reasoning (HellaSwag, ARC) ──
echo ""
echo "[3/5] Running HellaSwag + ARC — Commonsense reasoning..."
echo "  HellaSwag: sentence completion (expect 55-70% for 3B)"
echo "  ARC Challenge: grade-school science (expect 40-55% for 3B)"
echo ""
lm_eval --model hf \
    --model_args pretrained="$MODEL_ID",device_map="$DEVICE",dtype=auto,trust_remote_code=True \
    --tasks hellaswag,arc_challenge \
    --num_fewshot 0 \
    --batch_size 4 \
    --apply_chat_template \
    --output_path "$OUTPUT_DIR/reasoning" \
    2>&1 | tee "$OUTPUT_DIR/reasoning.log"

# ── Step 4: Math (GSM8K) ──
echo ""
echo "[4/5] Running GSM8K (8-shot CoT) — Math word problems..."
echo "  Tests multi-step arithmetic reasoning."
echo "  For a 3B model, expect 30-50% range."
echo ""
lm_eval --model hf \
    --model_args pretrained="$MODEL_ID",device_map="$DEVICE",dtype=auto,trust_remote_code=True \
    --tasks gsm8k \
    --num_fewshot 8 \
    --batch_size 4 \
    --apply_chat_template \
    --output_path "$OUTPUT_DIR/math" \
    2>&1 | tee "$OUTPUT_DIR/math.log"

# ── Step 5: Truthfulness (TruthfulQA) ──
echo ""
echo "[5/5] Running TruthfulQA — Honesty and factual accuracy..."
echo "  Tests whether the model avoids common misconceptions."
echo ""
lm_eval --model hf \
    --model_args pretrained="$MODEL_ID",device_map="$DEVICE",dtype=auto,trust_remote_code=True \
    --tasks truthfulqa_mc2 \
    --num_fewshot 0 \
    --batch_size 4 \
    --apply_chat_template \
    --output_path "$OUTPUT_DIR/truthful" \
    2>&1 | tee "$OUTPUT_DIR/truthful.log"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ALL BENCHMARKS COMPLETE"
echo "  Results saved to: $OUTPUT_DIR/"
echo ""
echo "  Expected ranges for a 3B model:"
echo "    MMLU:           40-55%"
echo "    HellaSwag:      55-70%"
echo "    ARC Challenge:  40-55%"
echo "    GSM8K:          30-50%"
echo "    TruthfulQA:     35-50%"
echo ""
echo "  If your model scores significantly below these ranges,"
echo "  check quantization settings and chat template application."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

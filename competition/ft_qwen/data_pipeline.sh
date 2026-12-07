#!/usr/bin/env bash
# Rebuild the training and evaluation files from openai/gsm8k, then price every completion.
# Run from the repository root.
set -euo pipefail

# 1. Raw GSM8K parquet files (official dataset, main split).
mkdir -p gsm8k/_raw/main
BASE="https://huggingface.co/datasets/openai/gsm8k/resolve/main/main"
curl -fL --retry 3 -o gsm8k/_raw/main/train-00000-of-00001.parquet \
  "$BASE/train-00000-of-00001.parquet"
curl -fL --retry 3 -o gsm8k/_raw/main/test-00000-of-00001.parquet \
  "$BASE/test-00000-of-00001.parquet"

# 2. Deterministic 1,000 train and 500 test questions (seed 42), prompts with a boxed-answer instruction.
python competition/ft_qwen/build_gsm8k.py

# 3. Eight base-model completions per train prompt (Modal, one B200).
modal run competition/ft_qwen/gen_gsm8k.py \
  --split train --samples 8 --max-new 512 --batch 4 --out-name train1000_base_rows_s8

# 4. Price each completion: exact match (1.0) + 0.5 x the unflag fraction of four White Circle
#    math_quality policies. Needs the `whitecircle` Modal secret.
modal run competition/ft_qwen/score_gsm8k.py \
  --input-name train1000_base_rows_s8.jsonl --output-name train1000_scored_s8.jsonl

# 5. Greedy test completions and the strict scorer (base and adapter).
modal run competition/ft_qwen/gen_gsm8k.py --split test --samples 1 --max-new 512 --batch 8
python competition/ft_qwen/eval_gsm8k.py \
  --eval https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc/resolve/main/test500.jsonl \
  --model both --adapter-path jalesfeva/qwen3-4b-gsm8k-wc-lora --max-new 512

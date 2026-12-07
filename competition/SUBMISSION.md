# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): —
- Reference row (optimization tracks): —
- Best-use tracks: modal, white-circle
- Team lead: @jalesfevas
- Branch of the public fork that holds the final code: `ft-hf`
- Writeup: <https://huggingface.co/spaces/jalesfeva/qwen3-gsm8k-wc>

## What changed and why

I post-trained Qwen3-4B-Instruct-2507 with Halo's offline GRPO trainer on 200 GSM8K training
prompts. Each prompt has eight completions sampled from the base model; Halo prices every
completion with an accuracy term (exact match of the last `\boxed{...}` value) plus a White Circle
`math_quality` term worth 0.5 × the fraction of four live policies that do not flag it. The
White Circle verdicts are half of every reward, not a side experiment: the recipe and the scored
rows ship with the submission, so the pipeline can be rerun without the API key.

## Result

GSM8K exact match on 500 held-out test items, greedy decoding, identical prompt template,
three separate greedy passes per model, seed 42, one B200:

- base Qwen3-4B-Instruct-2507: **0.864** (432/500)
- this adapter: **0.880** (440/500)

Paired McNemar on the same items: +13 / −5 changed answers, **p = 0.096**. Small, directionally
positive, not significant at 0.05.

## How to reproduce

```bash
python competition/ft_qwen/eval_gsm8k.py \
  --eval https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc/resolve/main/test500.jsonl \
  --model both --adapter-path jalesfeva/qwen3-4b-gsm8k-wc-lora --max-new 512
```

One B200, about 45 minutes for both models on 500 items. Training: `bash competition/ft_qwen/train.sh`
(downloads the scored data, then `halo launch grpo/offline …`, about 9 minutes of training).

## What it builds on

Nothing. The GSM8K questions and answers are `openai/gsm8k` (`main` split); the base model is
`Qwen/Qwen3-4B-Instruct-2507`; the White Circle policy definitions follow Halo's own
`examples/grpo/online/whitecircle` schema.

## Limits

GSM8K is nearly saturated for this model: only 36 of 200 prompts had any reward spread across
eight completions, so the learning signal is thin and the measured gain is one item per 60.
The adapter loses some items it used to get right. I did not run online GRPO: the Halo training
image has no vLLM and the official docs give no online-GRPO recipe for Modal. I did not tune the
policy set beyond four math-quality rules.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->

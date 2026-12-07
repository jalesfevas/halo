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
- X post: <https://x.com/jalesfevaz/status/2129813792846647797>

## What changed and why

I trained a LoRA on Qwen3-4B-Instruct-2507 with Halo's offline GRPO recipe. The training file is
200 GSM8K questions. For each question I sampled eight answers from the base model and priced every
answer with two terms: exact match of the boxed value, and 0.5 × the share of four White Circle
`math_quality` policies that did not flag it. The four policies ask for a boxed final answer,
finished reasoning, no refusal of an ordinary arithmetic question, and no repetition loop. That is
1,600 scored completions and 396 optimizer steps on one B200.

## Result

500 held-out GSM8K questions, greedy decoding, exact string match after removing `,` and `$` — the
same rule Halo's accuracy reward uses:

- base Qwen3-4B-Instruct-2507: **422/500 = 0.844**
- this adapter: **432/500 = 0.864**

On the same 500 questions, 17 went from wrong to right and 7 from right to wrong; McNemar
**p = 0.064**. A ten-item difference is small, and I report it as small.

## How to reproduce

```bash
python competition/ft_qwen/eval_gsm8k.py \
  --eval https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc/resolve/main/test500.jsonl \
  --model both --adapter-path jalesfeva/qwen3-4b-gsm8k-wc-lora --max-new 512
```

One B200, about 45 minutes for both models on 500 questions. Training:
`bash competition/ft_qwen/train.sh` (downloads the scored data, then
`halo launch grpo/offline competition/ft_qwen/grpo_qwen3_4b_gsm8k_offline.yaml -n 1`; 396 steps).

## What it builds on

- `openai/gsm8k`, `main` split, for questions and gold answers.
- `Qwen/Qwen3-4B-Instruct-2507`, the base model.
- The White Circle policy schema from Halo's own `examples/grpo/online/whitecircle` directory.
- Nothing else; `builds_on: []`.

## Limits

GSM8K is close to ceiling for this model. Only 36 of the 200 training questions had any reward
spread across eight samples, so most groups gave GRPO nothing to separate. The adapter loses seven
questions the base answered correctly. I did not run online GRPO: the training image has no vLLM and
the official docs give no online-GRPO recipe for Modal. No trajectory archive is attached; the
session that produced this work also holds private judging material.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @jalesfevas, 2026-12-07

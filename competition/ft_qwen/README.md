# ft-hf — Qwen3-4B on GSM8K with a White Circle policy reward

Status: **trained and evaluated**. The adapter, the scored data and the evaluation are public.

- Branch: `ft-hf` (worktree `/root/halo-ft-qwen`)
- Base: `4a6c0a60420262c1da8de11b32277a0d1bc1581b` = `halo/competition`
- Model: [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- Adapter: <https://huggingface.co/jalesfeva/qwen3-4b-gsm8k-wc-lora>
- Data: <https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc>

## Method

Offline GRPO (`grpo/offline`), 200 GSM8K training prompts × 8 completions sampled from the base
model, priced by two terms:

- `accuracy` — exact match of the last `\boxed{...}` value against the gold answer;
- `whitecircle` / `math_quality` — 0.5 × the fraction of four live policies that do not flag the
  completion (final answer boxed, finished reasoning, no unwarranted refusal, no degenerate
  repetition). Policies were created with `halo run create-whitecircle-policies` in environment
  `3840e681-4434-4bdd-b368-507574ca0bdc`.

Training: LoRA r=32 α=64 on q/k/v/o + gate/up/down, lr 1e-5, 396 steps (two epochs), max 512
prompt / 768 completion tokens, DAPO loss, one B200 on Modal.

## Result

500 held-out GSM8K test items, greedy, three passes:

| model | correct | exact match |
|---|---:|---:|
| base | 422/500 | 0.844 |
| adapter | 432/500 | 0.864 |

Exact string match, the same rule as the training reward. McNemar p = 0.064 (+17 / −7); the gain is ten items, and seven questions the base had right now fail.

## Files

- `competition/ft_qwen/grpo_qwen3_4b_gsm8k_offline.yaml` — training recipe.
- `competition/ft_qwen/rewards_gsm8k.yaml` — reward terms used to score the completions.
- `competition/ft_qwen/eval_gsm8k.py` — token-free evaluation (base and adapter, greedy).
- `competition/ft_qwen/gen_gsm8k.py` — Modal script that sampled the completions.
- `competition/ft_qwen/score_gsm8k.py` — Modal CPU script that priced every completion with `halo run score-offline-grpo`.
- `competition/ft_qwen/build_gsm8k.py` — builds the 200/500 JSONL files from `openai/gsm8k`.
- `competition/ft_qwen/train.sh` — downloads the scored data and launches training.

Halo: <https://github.com/whitecircle/halo> · Writeup: <https://huggingface.co/spaces/jalesfeva/qwen3-gsm8k-wc>

## Reproduce

```bash
python competition/ft_qwen/eval_gsm8k.py \
  --eval https://huggingface.co/datasets/jalesfeva/gsm8k-halo-wc/resolve/main/test500.jsonl \
  --model both --adapter-path jalesfeva/qwen3-4b-gsm8k-wc-lora --max-new 512
```

## Limits

GSM8K is close to ceiling for this model: only 36 of 200 training questions had reward spread, so
most groups gave GRPO nothing to separate. Online GRPO was not used because the training image has
no vLLM and the official docs publish no online-GRPO recipe for Modal.

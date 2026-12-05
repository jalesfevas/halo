# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b, revision `6cee5e81`
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a canonical JSON answer.
- Best-use track: Modal
- Team lead: @jalesfevas (solo)
- Branch of the public fork that holds the final code: `ft-gpt-oss`
- Code: https://github.com/jalesfevas/halo/tree/ft-gpt-oss
- Post: https://x.com/jalesfevaz/status/2129036202439582040

## What changed and why

The base model wraps answers in Markdown fences, and when a payment might belong to the target invoice but its reference cannot prove it, it counts what it can attribute instead of abstaining. I wrote a 37-row synthetic SFT set with the same answer contract as the evaluation prompts — 12 rows on the abstention rule, 5 on the look-alike-ID trap. The adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained with Halo's `scripts/training/sft.py` on one B200; no Halo source, benchmark kit or base weight is modified.

## Result

Exact match, all four fields, no repair:

- **held-out, 160 unseen invoices — headline:** base **108/160 = 0.675**, adapter **138/160 = 0.8625**. Both sides score identically under seeds 42, 43 and 44. Generated at seed 20261205 after training; `test_eval_large.py` proves disjointness.
- first held-out set, 40 unseen invoices: base 27/40 = 0.675, adapter 35/40 = 0.875.
- development set, 8 items (tuned against, not evidence of generalisation): base 6/8, adapter 8/8.

Conditions: `openai/gpt-oss-20b` at revision `6cee5e81`, MXFP4 dequantized to bfloat16, greedy decoding, reasoning effort low, at most 1,024 new tokens, Harmony template fetched at that revision with the system date frozen to 2026-12-02. One B200, 48 optimizer steps, final training loss 0.674.

**Fresh-items check.** 160 items generated after training at seed 777 (sha256 da5e9cc5…), never used: base **80/160 = 0.500**, adapter **128/160 = 0.800**. Two reruns of the 160-item evaluation gave byte-identical predictions on both sides.

**Few-shot probe.** A separate 40-item probe drawn from the same generator (not the 40-item held-out set) with three worked examples from the training rows in the prompt: base **34/40 = 0.85**, adapter **28/40 = 0.70**. Examples help the base model and hurt the adapter; the protocol is zero-shot.

## Stress test on hard abstain cases

A 25-item set where every gold answer is `tidak_cukup_bukti`: base **6/25 = 0.240**, adapter **19/25 = 0.760**. Five answerable controls run in the same batch: adapter **5/5**, base 4/5. Every adapter failure is an abstention miss — no format, nominal or `invoice_id` error.

## How to reproduce

```bash
bash competition/ft_invoice_id/train_lora.sh
python competition/ft_invoice_id/eval_submission.py --model both
```

One B200: ~4 minutes training (13 GB download dominates), ~11 for both sides. The adapter lands in `/tmp/halo-ft-invoice-lora`; the eval scores the base, applies the public adapter, scores again, and calls `evaluate.py`, so the numbers cannot drift. `build_eval_large.py --seed N` regenerates the headline set or a fresh one; `test_eval_large.py` proves disjointness; `build_eval_fewshot.py` builds the probe.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer are original; no third-party dataset, code or model output is reused.

## Platforms used

**Modal**: every GPU job — the SFT run (1× B200, 5 minutes), every evaluation pass (1× B200, 11 minutes for both sides on 160 items; 5.7 minutes on the 40-item set), and the optimization track's benchmarks (2× B200). No local GPU was used at any point.

## Limits

All sets are synthetic, so 0.8625 measures generalisation across this generator's distribution, not real-world invoice understanding. The held-out abstention cases are the weak spot; the adapter is also prompt-sensitive, dropping to 28/40 with examples in the prompt. Training is not bit-reproducible: a rerun of the reproduce command trained a different adapter that scores 34/40 = 0.850 on the first 40-item set, and a retrain on the label-corrected 37-row set scored **127/160 = 0.79375** against the submitted **138/160** — 13 of the 14 lost items are abstention cases. The submitted adapter was trained before that one-label correction; both training files are published (`train_v1_trained_on.jsonl` and `train.jsonl`) with per-item predictions for the retrain under `predictions/retrain_v2/`. The task is narrow: rupiah only, one invoice per prompt, no multi-currency, no PDF parsing; refunds and reversals appear only as ambiguity cases. Expert weights are frozen; only attention adapts. Adapter: https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora — writeup: https://huggingface.co/spaces/jalesfeva/invoice-reconciliation.

## Acknowledgment

- Rules read and accepted by: @jalesfevas, 2026-12-02

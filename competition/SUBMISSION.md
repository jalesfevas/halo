# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Task: reconcile one Indonesian invoice against one bank-mutation list; exact match on a canonical JSON answer.
- Best-use tracks: none
- Team lead: @jalesfevas (solo)
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

The base model gets two things wrong on this task. It sometimes wraps the answer in a Markdown code fence, and when a successful payment might belong to the target invoice but its reference cannot prove it, it counts what it can attribute and answers a balance instead of abstaining. I built a 37-row synthetic SFT set whose prompts carry the same answer contract as the evaluation prompts, with 12 rows on the abstention rule and 5 on the look-alike-ID trap that made it emit two candidate IDs. The adapter is attention-only LoRA (`q/k/v/o`, r=32, alpha=64) trained with Halo's own `scripts/training/sft.py` on one B200; no Halo source, benchmark kit or base weight is modified.

## Result

Exact match, all four JSON fields required, no repair of the model's text:

- **held-out set, 40 unseen invoices** — the number that measures generalisation:
  - base model, no adapter: **27/40 = 0.675**
  - base model + adapter: **35/40 = 0.875**
- development set, 8 items — the set I tuned against, reported for completeness and **not** as evidence of generalisation:
  - base model, no adapter: 6/8 = 0.750
  - base model + adapter: 8/8 = 1.000

The 8-item score is a tuning score: those eight prompts were in front of me while I chose the data and the step count, so 8/8 says the adapter fits what it was shown. The 40-item set was written after training finished, uses invoice numbers in a separate `INV-EV-*` range, and shares no prompt text or invoice id with the training rows. On it the adapter gains **+0.200** exact match.

Conditions: `openai/gpt-oss-20b` at revision `6cee5e81`, MXFP4 dequantized to bfloat16, greedy decoding, reasoning effort low, at most 1,024 new tokens, Harmony template fetched at that revision with the system date frozen to 2026-12-02. One B200, 48 optimizer steps, final training loss 0.674.

Per item on the tuning set, base → adapter: `dev-05` was an `invalid` fenced answer and is now bare JSON; `dev-06` named two candidate invoices and now names only the target; `dev-07` computed a balance where the evidence is ambiguous and now abstains. The other five were already correct and stayed correct. On the held-out set the pattern inverts: the base model's 13 failures were 12 fenced answers and 1 wrong number, while the adapter's 5 are 4 abstention misses (`eval-05/19/23/40`, counting the payment it can attribute and returning a balance) and 1 formatting regression (`eval-09`).

## Stress test on hard abstain cases

Because abstention is the weak behaviour, I wrote a separate 25-item set where every gold answer is `tidak_cukup_bukti` and each item is harder than the held-out set: a transfer citing a look-alike invoice, an attributable partial payment sitting next to an unreferenced remainder, two identical amounts split across open invoices, a refund of the full amount, duplicate transaction ids, a same-amount transfer from an unknown sender. Adapter **19/25 = 0.760**, base model **6/25 = 0.240**. Five answerable controls with near-identical wording (`competition/ft_invoice_id/eval_abstain_controls.jsonl`) run in the same batch so that abstaining on everything cannot score well: the adapter answers **5/5**, the base model 4/5. Every one of the adapter's six failures is an abstention miss — no format, nominal or `invoice_id` error — grouped around references that look resolvable and around an extra transfer that cannot be accounted for (refund, duplicate, reversal). This is supplementary: the headline result stays the 40-item held-out score of 0.875.

## How to reproduce

```bash
bash competition/ft_invoice_id/train_lora.sh
```

One B200, about four minutes (the 13 GB checkpoint download dominates; the 48 steps take ~30 s). The adapter lands in `checkpoints/ft-invoice-lora`. Generation and scoring are separate so the scorer never sees repaired output: `baseline_modal.py --submit` generates on Modal, `evaluate.py --gold dev.gold.jsonl --pred predictions.jsonl` scores on CPU. The 40-item set is scored the same way after splitting `eval_new.jsonl` into its `id, prompt` and `id, answer` fields; `build_eval_new.py` regenerates the file and `test_eval_new.py` proves it shares no prompt or invoice id with the training rows.

## What it builds on

Nothing. The ledger, prompts, training rows and scorer were written for this submission; no third-party dataset, code or model output is reused.

## Limits

Both the 37 training rows and the 40 held-out rows are synthetic and authored by me, so 0.875 measures generalisation across this generator's distribution, not real-world invoice understanding. The held-out abstention cases are the weak spot: 7 of 11 are right. Each side was run three times in one job and the three prediction files are identical byte for byte (27/40 and 35/40 every time). Training is not bit-reproducible: two runs of the same config produced different adapter bytes and the same 8/8 score, so a judge's rerun could in principle land on a different single-item outcome. The task is narrow: rupiah only, one invoice per prompt, no refunds, no multi-currency, no PDF parsing. Expert weights are frozen; only attention projections adapt. The adapter is published at https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora and this writeup at https://huggingface.co/spaces/jalesfeva/invoice-reconciliation.

## Acknowledgment

- Rules read and accepted by: @jalesfevas, 2026-12-02

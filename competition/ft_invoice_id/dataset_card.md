---
license: apache-2.0
language:
- id
task_categories:
- text-generation
tags:
- invoice-reconciliation
- structured-output
- exact-match
- synthetic
- gpt-oss
size_categories:
- n<1K
---

# Indonesian invoice reconciliation — data for the gpt-oss-20b LoRA

Every file here backs a number in the White Circle Halo Competition submission for the `ft-gpt-oss` track: the LoRA
adapter [`jalesfeva/gpt-oss-20b-invoice-id-lora`](https://huggingface.co/jalesfeva/gpt-oss-20b-invoice-id-lora), the
writeup [invoice-reconciliation](https://huggingface.co/spaces/jalesfeva/invoice-reconciliation), and the code in the
`ft-gpt-oss` branch of [`jalesfevas/halo`](https://github.com/jalesfevas/halo).

All of it is **synthetic**, written for this submission by the submitter. No third-party dataset, model output or
scraped invoice is reused.

## Task

One invoice and one bank-mutation list go in; exactly four keys come out as bare JSON, no code fence:
`invoice_id`, `terbayar_rp`, `sisa_rp`, `status`. When a successful payment might belong to the target invoice but its
reference cannot prove it, the only correct answer is
`{"invoice_id": <target>, "terbayar_rp": null, "sisa_rp": null, "status": "tidak_cukup_bukti"}`.

## Files

| file | rows | what it is |
|---|---:|---|
| `train.jsonl` | 37 | the SFT set, Halo conversation format (`prompt` = system+user turns) |
| `eval_large.jsonl` | 160 | headline held-out set, generated after training by `build_eval_large.py` at seed 20261205; 0.675 → 0.8625 |
| `eval_new.jsonl` | 40 | first held-out set, written after training; 0.675 → 0.875 |
| `eval_fewshot.jsonl` | 40 | probe: the same 40 questions with three worked examples in the prompt; base 0.85, adapter 0.70 |
| `eval_abstain_hard.jsonl` | 25 | stress test, every gold is `tidak_cukup_bukti`; 0.240 → 0.760 |
| `eval_abstain_controls.jsonl` | 5 | answerable controls from the same batch, so abstaining on everything cannot score well; 5/5 |
| `dev.inputs.jsonl` | 8 | the tuning set's prompts (the set the step count was chosen against) |
| `dev.gold.jsonl` | 8 | the tuning set's gold answers |

Every evaluation file carries `id`, `prompt`, `answer`; `eval_large.jsonl` and `eval_new.jsonl` share no prompt, invoice id or transaction id with `train.jsonl` (guards: `test_eval_large.py`, `test_eval_new.py`); the
scorer takes `{id, answer}` for gold and `{id, output}` for predictions, so split the file before scoring. Each eval set
shares no prompt text and no invoice id with `train.jsonl`; the guards in the fork enforce that.

## Provenance

A hand-written Python ledger generates both the prompt and its gold answer, so the story and the numbers cannot drift
apart. The generators are in the fork, `competition/ft_invoice_id/`: `build_train.py`, `build_eval_new.py`,
`build_eval_abstain_hard.py`, `build_eval_large.py`, `build_eval_fewshot.py`, plus `build_dev.py` for the tuning set. Running them reproduces these files byte for
byte.

## Agent trajectories

`trajectories/hermes-ft-gpt-oss.jsonl.gz` (1.6 MB gzipped, 3,150 messages) is the transcript of the two Hermes
sessions that built this submission. Credential values are replaced with `[REDACTED:*]` before export; the commands,
the numbers and the mistakes stay as they happened.

## Limits

Synthetic and narrow: rupiah only, one invoice per prompt, no multi-currency, no PDF parsing. Scores measured on these
files say how well the adapter generalises across this generator's distribution, not across real bookkeeping.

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
`ft-gpt-oss` branch of [`jalesfevas/halo`](https://github.com/jalesfevas/halo); the
[X post](https://x.com/jalesfevaz/status/2129999939497500854) links the writeup.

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

`trajectories/hermes-ft-gpt-oss.jsonl.gz` (1.96 MB gzipped, 4,162 messages, up to the freeze on 2026-12-05) is the transcript of the two Hermes
sessions that built this submission. Credential values are replaced with `[REDACTED:*]` before export; the commands,
the numbers and the mistakes stay as they happened.

## Predictions

`predictions/pred160/` holds the per-item predictions behind the headline numbers: `base.predictions.jsonl` (sha256 d299e2322b11…) and `adapter.predictions.jsonl` (sha256 e9f0840e024b…), 160 rows each with `{id, output}`, plus `run.json`. A fresh run of `eval_command` on the same adapter reproduced both files byte for byte and the same 108/160 and 138/160, so exact match can be recomputed item by item.


## Training-data provenance and the retrain

`train.jsonl` is the 37-row file the submitted adapter was trained on (sha256 `3295c7e2…`); it counts one failed transfer as paid on `INV-TR-17`, and `build_train.py` reproduces it by default. `train_corrected.jsonl` fixes that label (sha256 `9c541f1d…`). Retraining on the corrected file with the same command scored 127/160 = 0.79375 against the submitted adapter's 138/160; 13 of the 14 lost items are abstention cases. Per-item predictions for that retrain are in `predictions/retrain_v2/`. Both files and both prediction sets are published so the difference can be checked instead of trusted.

## Seed sweep

Four adapters were trained with the same recipe on the corrected 37-row set, seeds 42-45, and scored on the 160 fresh items (seed 777) as validation, under a rule fixed before any score was seen: pick the best validation score, swap only if it reaches 138/160 on the headline set.

| Candidate | Validation fresh-777 | Headline 160 |
|---|---|---|
| published adapter (pre-fix data) | 128/160 = 0.800 | 138/160 = 0.8625 |
| v2, seed 42 | 108/160 = 0.675 | 127/160 | 
| s43 | 118/160 = 0.7375 | not run |
| s44 | 50/160 = 0.3125 (100 of 160 answers fenced) | not run |
| s45 | 128/160 = 0.800 | 134/160 = 0.8375 |

The base model stayed at 80/160 on every run. The published adapter was kept because no candidate reached the swap threshold; per-item predictions for every candidate are in `predictions/sweep/`. The point of publishing this is that a 37-row SFT at 48 steps is one draw from a wide distribution, not a reproducible recipe.

## Where the gain comes from

Stripping only the Markdown fences from the base model's output, with no other repair, raises it from 108/160 to **141/160**, above the adapter's 138/160; on the 120 items where the base already emits parseable JSON it is correct 108 times against the adapter's 104. The adapter's contribution is therefore format compliance (40 fenced answers down to 1) and, once that is controlled, a marginal abstention difference: base with fences stripped answers 30 of the 48 abstention items correctly against the adapter's 31, so the net +1 is noise. On content it is behind.

Prompting baselines on the same 160 items, no training: the base model with three worked examples scores **151/160 = 0.94375**, the base model with a strict "JSON only, no code fences" instruction scores **143/160 = 0.89375**, and the base model with fences stripped scores 141/160 = 0.88125 — all above the adapter's 138/160. The task is dominated by output-format compliance and one abstention rule, both reachable by prompting; the adapter is a working fix, not the best one.

## A second writer, and what it costs the claim

`gen2/eval_gen2.jsonl` is 80 items from a generator written independently of the first one: ids `FKT/2026/NNNN`, mutation wording `MASUK`/`KELUAR`, dotted amounts, `dd/mm/yyyy`, numbered lines. Base scores **47/80 = 0.5875**, the adapter **54/80 = 0.675**. The adapter answers 52 of the 60 answerable rows correctly (all 40 lunas/kurang/lebih rows, 9 of 10 duplicate-id rows, 3 of 10 closed look-alike rows) and emits no fenced answer, but abstention falls to **2/20** for both sides. The 31/48 abstention on the headline set therefore depends on the first writer's phrasing; it did not transfer. Adding 20 harder abstain rows (57 rows) scored 120/160 on validation, below the published 128, so it was not adopted.

A 12-row subset (4 abstain, 8 answerable) reaches **134/160** against 138/160 for all 37 rows, so size is nearly flat between 12 and 37. An ablation retrained the same recipe on the 37-row set minus its 12 abstention rows: **98/160 = 0.6125**, with abstention 13/48 instead of 31/48 and 47 fenced answers instead of 1. Twelve rows carry forty of the 138 correct items, so the result is data composition, not just LoRA capacity (`results/ablation_no_abstain.json` in the repository).

| gold status | items | base correct | adapter correct |
|---|---|---|---|
| `tidak_cukup_bukti` | 48 | 14 | 31 |
| `lunas` | 63 | 54 | 63 |
| `kurang` | 42 | 33 | 37 |
| `lebih` | 7 | 7 | 7 |

`eval_fresh.jsonl` (160 items, seed 777, never used for training) is published beside the predictions so the 0.500 / 0.800 figure can be recomputed. `general/` holds the 40-item internal smoke test (items and gold, not scored by `evaluate.py`).

## Per-item predictions for the reported figures

`predictions/` holds the files behind each headline figure: `pred160/` (108/160 and 138/160), `fresh777/` (80/160 and
128/160), `prompt_fewshot160/` (151/160), `prompt_strict160/` (143/160), `ablation_no_abstain160/` (98/160),
`fewshot_probe40/` (34/40 and 28/40), `stress25/` (6/25 and 19/25), `controls5/` (4/5 and 5/5), `curve12/` (134/160
for the 12-row subset), `val57/` (120/160 validation for the 57-row set), `retrain_v2/` (127/160), `sweep/` (four
candidates) and `gen2/` (47/80 and 54/80). Most folders carry a `run.json` with wall-clock time and a sha256 per file;
`retrain_v2/` and `gen2/` carry predictions only. The 40-item internal smoke test (34/40 and 33/40) and the rerun
adapter's 34/40 are summary figures: their per-item files were not retained, and they are not result points.

## Limits

Synthetic and narrow: rupiah only, one invoice per prompt, no multi-currency, no PDF parsing. Scores measured on these
files say how well the adapter generalises across this generator's distribution, not across real bookkeeping.

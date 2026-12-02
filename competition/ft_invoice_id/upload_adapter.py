"""Pull the trained adapter off the Modal Volume and publish it as a public Hugging Face model repo.

Usage (from the repo root, after `pip install -U huggingface_hub` and `hf auth login`):

    python competition/ft_invoice_id/upload_adapter.py --repo-id <user>/gpt-oss-20b-invoice-id-lora --dry-run
    python competition/ft_invoice_id/upload_adapter.py --repo-id <user>/gpt-oss-20b-invoice-id-lora

`--dry-run` still downloads the adapter (32 MB) and validates every file, but makes no network call
to Hugging Face. Nothing here trains anything or touches a GPU.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOLUME = 'halo-invoice-sft'
REMOTE = 'adapter/checkpoint-48'
KEEP = ('adapter_config.json', 'adapter_model.safetensors', 'tokenizer_config.json', 'tokenizer.json',
        'chat_template.jinja', 'training_provenance.json')
CARD = """---
base_model: openai/gpt-oss-20b
library_name: peft
license: apache-2.0
language:
- id
tags:
- lora
- sft
- gpt-oss
- structured-output
- exact-match
datasets:
- jalesfevas/halo-invoice-sft
metrics:
- exact_match
---

# gpt-oss-20b LoRA — Indonesian invoice reconciliation

Attention-only LoRA (r=32, alpha=64 on `q_proj`, `k_proj`, `v_proj`, `o_proj`) for
`openai/gpt-oss-20b`, trained with Halo's SFT script on one B200 for 48 steps.

**Task.** Given one invoice and one bank-mutation list, emit exactly four keys —
`invoice_id`, `terbayar_rp`, `sisa_rp`, `status` — as bare JSON, no code fence. When a successful
payment might belong to the target invoice but its reference cannot prove it, the only correct answer is
`{"invoice_id": <target>, "terbayar_rp": null, "sisa_rp": null, "status": "tidak_cukup_bukti"}`.

**Results** on the frozen 8-item development set (strict exact match, no repair of model text):

| | exact match |
|---|---|
| base model | 6/8 = 0.750 |
| + this adapter | 8/8 = 1.000 |

Greedy decoding, reasoning effort `low`, max 1024 new tokens, Harmony template with the system date
frozen to 2026-12-02.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

base = AutoModelForCausalLM.from_pretrained(
    "openai/gpt-oss-20b", revision="6cee5e81ee83917806bbde320786a8fb61efebee",
    dtype="bfloat16", device_map={"": 0}, quantization_config=Mxfp4Config(dequantize=True))
model = PeftModel.from_pretrained(base, "REPO_ID").eval()
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", revision="6cee5e81ee83917806bbde320786a8fb61efebee")
```

Decode greedily and read only the `final` channel of the Harmony output; the adapter was trained to
answer without `analysis` and without Markdown fences.

## Limits

The training set is 37 synthetic rows and the dev set 8, both authored by the submitter; 8/8 measures a
narrow, hand-built distribution, not general invoice understanding. Rupiah only, one invoice per prompt,
no refunds, no multi-currency, no PDF parsing. Only attention projections are adapted.
"""

def fetch(dest: Path) -> Path:
    src = dest / 'checkpoint-48'
    if (src / 'adapter_model.safetensors').is_file():
        print(f'adapter already local: {src}')
        return src
    dest.mkdir(parents=True, exist_ok=True)
    print(f'downloading {VOLUME}:{REMOTE} -> {dest}')
    subprocess.run(['modal', 'volume', 'get', VOLUME, REMOTE, str(dest), '--force'], check=True)
    if not (src / 'adapter_model.safetensors').is_file():
        raise SystemExit(f'no adapter_model.safetensors under {src}')
    return src

def validate(src: Path) -> None:
    missing = [n for n in KEEP if not (src / n).is_file()]
    if missing:
        raise SystemExit(f'missing files: {missing}')
    cfg = json.loads((src / 'adapter_config.json').read_text())
    if cfg.get('r') != 32 or not cfg.get('peft_type'):
        raise SystemExit(f'unexpected adapter config: {sorted(cfg)[:8]} r={cfg.get("r")}')
    size = (src / 'adapter_model.safetensors').stat().st_size
    print(f'adapter ok: r={cfg["r"]} alpha={cfg.get("lora_alpha")} targets={cfg.get("target_modules")} '
          f'weights={size/2**20:.1f} MiB base={cfg.get("base_model_name_or_path")}')

def upload(src: Path, repo_id: str) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit('pip install -U huggingface_hub, then `hf auth login` with a WRITE token')
    api = HfApi()
    who = api.whoami()
    print(f'authenticated as {who.get("name")}')
    if not repo_id.startswith(f'{who.get("name")}/'):
        print(f'warning: repo {repo_id} is not under {who.get("name")}/')
    api.create_repo(repo_id=repo_id, repo_type='model', private=False, exist_ok=True)
    for name in KEEP:
        api.upload_file(path_or_fileobj=str(src / name), path_in_repo=name, repo_id=repo_id)
    card = src / 'README.card.md'
    card.write_text(CARD.replace('REPO_ID', repo_id), encoding='utf-8')
    api.upload_file(path_or_fileobj=str(card), path_in_repo='README.md', repo_id=repo_id)
    info = api.repo_info(repo_id=repo_id, repo_type='model')
    print(json.dumps({'repo': info.id, 'private': info.private, 'url': f'https://huggingface.co/{info.id}'}))
    if info.private:
        raise SystemExit('repo is still private: make it public before the cutoff')

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-id', help='target HF model repo, e.g. yourname/gpt-oss-20b-invoice-id-lora')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--keep-local', action='store_true', help='leave the downloaded adapter in place')
    args = ap.parse_args()
    staging = HERE / '.adapter-upload'
    src = fetch(staging)
    validate(src)
    if args.dry_run:
        print(f'dry run: would create public repo {args.repo_id} and upload {list(KEEP)} + README.md')
        print('no network call was made')
        return
    if not args.repo_id:
        raise SystemExit('--repo-id is required unless --dry-run')
    upload(src, args.repo_id)
    if not args.keep_local:
        shutil.rmtree(staging, ignore_errors=True)

if __name__ == '__main__':
    sys.exit(main())

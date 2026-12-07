"""Score the base model and the trained adapter on the held-out set (160 items), in one command.

Runs on the evaluation node: one GPU, the public Halo image, no Modal SDK, no installs, no token. The base model is
`openai/gpt-oss-20b` at the pinned revision; the adapter is the public `jalesfeva/gpt-oss-20b-invoice-id-lora`
pinned to the revision recorded in ADAPTER_REV, unless `--adapter-path` points at a local adapter directory
(used to score sweep candidates without touching the pinned artefact). Generation is greedy with the same template, date and parse path
that produced 0.675 / 0.8625 on 160 items, and the scorer is `evaluate.py` itself, so the numbers cannot drift
from the reported ones.

    python competition/ft_invoice_id/eval_submission.py --model both
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config, set_seed

from baseline_core import DATE, MAX_NEW, MODEL, REV, SEED, TEMPLATE_SHA, freeze_date, parse_final, sha

HERE = Path(__file__).resolve().parent
EVAL = HERE / 'eval_large.jsonl'
ADAPTER_REPO = 'jalesfeva/gpt-oss-20b-invoice-id-lora'
ADAPTER_REV = 'c04f8668399f7fb03f0f360e1555b52f5534ac37'
EVAL_SHAS = {
    'eval_large.jsonl': '7e6d16f9d63a6f2c2635e093871fd6e10f930b1fe93b2f0f13bc10f5c893218b',
    'eval_new.jsonl': 'b684fa429f9540de4cd0a66623d662b7615bdedeb892252f4e0a32b08c64d785',
    'eval_fewshot.jsonl': 'c48e307791b62e00dd69b79f670fa54ffe326858256a6de62b192bd14444fd66',
    'eval_fresh.jsonl': 'da5e9cc52dd16bb9c7b49c59e0fe63853efb81bbc6d2465346942e2bd054e885',
}


def rows_of(path: Path) -> list[dict]:
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if any(set(r) != {'id', 'prompt', 'answer'} for r in rows):
        raise SystemExit(f'{path}: expected id, prompt, answer on every row')
    return rows


def adapter_dir_or_die(path: Path) -> Path:
    """Fail with a clear message instead of letting peft fall through to the Hub."""
    if not path.is_dir():
        raise SystemExit(f'--adapter-path {path}: no such directory. Point it at the folder that holds '
                         f'adapter_config.json and adapter_model.safetensors, or omit the flag to score the pinned '
                         f'public adapter ({ADAPTER_REPO}@{ADAPTER_REV[:8]}).')
    if not (path / 'adapter_config.json').is_file():
        raise SystemExit(f'--adapter-path {path}: adapter_config.json is missing, so this is not a local adapter '
                         f'directory. Point it at the checkpoint folder produced by train_lora.sh (for example '
                         f'/tmp/halo-ft-invoice-lora/checkpoint-48), or omit the flag to score the pinned public '
                         f'adapter ({ADAPTER_REPO}@{ADAPTER_REV[:8]}).')
    if not any(path.glob('adapter_model.*')):
        raise SystemExit(f'--adapter-path {path}: adapter_model.safetensors is missing next to adapter_config.json.')
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description='Score the base model and the adapter on the held-out set.')
    ap.add_argument('--model', choices=('base', 'adapter', 'both'), default='both')
    ap.add_argument('--seed', type=int, default=SEED, help='sampling seed; greedy decoding ignores it, kept for parity')
    ap.add_argument('--eval', type=Path, default=EVAL)
    ap.add_argument('--adapter-path', type=Path, default=None,
                    help='score this adapter directory instead of the pinned public adapter')
    ap.add_argument('--reasoning-effort', choices=('low', 'medium', 'high'), default='low',
                    help='Harmony reasoning effort; the reported numbers use low')
    ap.add_argument('--max-new', type=int, default=MAX_NEW,
                    help='new-token cap; the reported numbers use the default')
    args = ap.parse_args()
    if args.adapter_path is not None:
        args.adapter_path = adapter_dir_or_die(args.adapter_path)

    actual = sha(args.eval.read_bytes())
    expected = EVAL_SHAS.get(args.eval.name)
    if expected is None or actual != expected:
        raise SystemExit(f'{args.eval}: unexpected held-out file (sha {actual}); refusing to score a changed set')
    rows = rows_of(args.eval)
    tmp = Path(tempfile.mkdtemp(prefix='halo-eval-'))
    gold = tmp / 'gold.jsonl'
    gold.write_text(''.join(json.dumps({'id': r['id'], 'answer': r['answer']}, ensure_ascii=False) + '\n' for r in rows))
    prompts = tmp / 'inputs.jsonl'
    prompts.write_text(''.join(json.dumps({'id': r['id'], 'prompt': r['prompt']}, ensure_ascii=False) + '\n' for r in rows))

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=False)
    template = freeze_date(Path(hf_hub_download(MODEL, 'chat_template.jinja', revision=REV)).read_bytes().decode('utf-8'))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, trust_remote_code=False, dtype=torch.bfloat16, device_map={'': 0},
        quantization_config=Mxfp4Config(dequantize=True), attn_implementation='eager')
    model.eval()
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise SystemExit('CPU/offload fallback forbidden: one GPU must hold the whole model')

    def score(tag: str) -> dict:
        pred = tmp / f'{tag}.predictions.jsonl'
        with torch.inference_mode(), pred.open('w', encoding='utf-8') as fh:
            for r in rows:
                text = tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}], chat_template=template,
                                               reasoning_effort=args.reasoning_effort, tokenize=False, add_generation_prompt=True)
                if not text.endswith('<|start|>assistant'):
                    raise SystemExit('unexpected generation prefix')
                enc = tok(text, add_special_tokens=False, return_tensors='pt').to('cuda:0')
                out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=args.max_new, use_cache=True)
                answer, _ = parse_final(out[0, enc['input_ids'].shape[1]:].tolist(), tok)
                fh.write(json.dumps({'id': r['id'], 'output': answer}, ensure_ascii=False) + '\n')
                fh.flush()
        result = json.loads(subprocess.check_output(
            [sys.executable, str(HERE / 'evaluate.py'), '--gold', str(gold), '--pred', str(pred)], text=True))
        return {'model': tag, 'correct': result['correct'], 'total': result['total'],
                'exact_match': result['exact_match'], 'predictions': str(pred)}

    out = {}
    if args.model in ('base', 'both'):
        out['base'] = score('base')
    if args.model in ('adapter', 'both'):
        from peft import PeftModel
        path = str(args.adapter_path) if args.adapter_path else snapshot_download(ADAPTER_REPO, revision=ADAPTER_REV)
        model = PeftModel.from_pretrained(model, path)
        model.eval()
        out['adapter'] = score('adapter')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

"""Score the base model and a trained adapter on a GSM8K-style JSONL set, in one command.

Runs on the evaluation node: one GPU, the public Halo image, no installs, no token. The base model is
`Qwen/Qwen3-4B-Instruct-2507` in bf16; the adapter is a local PEFT directory given with
`--adapter-path` (the checkpoint folder that holds `adapter_config.json`). Generation is greedy with the
model's own chat template, and the scorer is `extract_answer` / `answers_match` in this file, the same
strict rule as the trainer's `accuracy` term: the last balanced `\\boxed{...}`, `$`, `,` and spaces
dropped, numbers compared as decimals and everything else as text.

Each input row is `{"prompt": <text or [{"role", "content"}, ...]>, "answer": <text>}`, with an
optional `id`; a GSM8K answer keeps only its text after `####`.

    python competition/ft_qwen/eval_gsm8k.py --model both --eval gsm8k_test.jsonl \
        --adapter-path checkpoints/gsm8k-lora/checkpoint-200

Imports torch, transformers and peft only after the arguments and the input file have been validated, so
`test_extract.py` runs the scorer on a CPU with none of them installed.
"""
import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
MAX_NEW = 512
_BOXED_TOKEN = '\\boxed{'
_PLAIN_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?')
_STRIP = str.maketrans({'$': None, ',': None, ' ': None, '\t': None, '\n': None, '\r': None})


def extract_answer(text: str) -> str | None:
    """Content of the last balanced ``\\boxed{...}`` with ``$``, ``,`` and spaces removed, or ``None``.

    Braces match by depth so nested groups such as ``\\boxed{\\frac{1}{2}}`` survive; a backslash escapes the
    next character, and the rightmost opening wins.
    """
    open_braces: list[int | None] = []
    best_start = -1
    best: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == '\\':
            if text.startswith(_BOXED_TOKEN, index):
                index += len(_BOXED_TOKEN)
                open_braces.append(index)
            elif text.startswith(_BOXED_TOKEN, index + 1):
                # A doubled backslash still opens a box (models emit escaped LaTeX).
                index += 1
            else:
                index += 2
            continue
        if char == '{':
            open_braces.append(None)
        elif char == '}' and open_braces:
            start = open_braces.pop()
            if start is not None and start > best_start and text[start:index].strip():
                best_start, best = start, text[start:index]
        index += 1
    return None if best is None else best.translate(_STRIP)


def _gold(answer: object) -> str:
    text = str(answer)
    if '####' in text:
        text = text.rsplit('####', 1)[-1]
    return text.translate(_STRIP)


def _number(text: str) -> Decimal | None:
    if not _PLAIN_NUMBER.fullmatch(text):
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return None if not value.is_finite() else value


def answers_match(predicted: str | None, gold: object) -> bool:
    """Strict: a missing box is never right, even against a blank answer."""
    if not predicted:
        return False
    predicted = predicted.translate(_STRIP)
    expected = _gold(gold)
    if not expected:
        return False
    left, right = _number(predicted), _number(expected)
    if left is not None and right is not None:
        return left == right
    return predicted == expected


def rows_of(path) -> list[dict]:
    if isinstance(path, str) and path.startswith(('http://', 'https://')):
        import tempfile
        import urllib.request
        dest = Path(tempfile.mkdtemp(prefix='gsm8k-eval-')) / 'eval.jsonl'
        urllib.request.urlretrieve(path, dest)
        path = dest
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'--eval {path}: no such file. Point it at the JSONL with prompt and answer per row.')
    rows = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise SystemExit(f'{path}:{number}: not JSON ({e}).') from e
        if not isinstance(row, dict) or 'prompt' not in row or 'answer' not in row:
            raise SystemExit(f'{path}:{number}: expected prompt and answer on every row.')
        prompt = row['prompt']
        if isinstance(prompt, str):
            if not prompt.strip():
                raise SystemExit(f'{path}:{number}: empty prompt.')
            prompt = [{'role': 'user', 'content': prompt}]
        elif (not isinstance(prompt, list) or not prompt
              or any(not isinstance(m, dict) or not isinstance(m.get('role'), str)
                     or not isinstance(m.get('content'), str) or not m['content'].strip() for m in prompt)):
            raise SystemExit(f'{path}:{number}: prompt must be text or a list of {{"role", "content"}} messages.')
        identifier = row.get('id', number)
        if not isinstance(identifier, (str, int)) or isinstance(identifier, bool) or identifier in seen:
            raise SystemExit(f'{path}:{number}: duplicate or invalid id {identifier!r}.')
        seen.add(identifier)
        rows.append({'id': identifier, 'prompt': prompt, 'answer': row['answer']})
    if not rows:
        raise SystemExit(f'{path}: no rows to score.')
    return rows


def adapter_dir_or_die(path):
    """Fail with a clear message instead of letting peft fall through to the Hub."""
    path = Path(path)
    if not path.is_dir():
        text = str(path)
        if '/' in text and not text.startswith(('/', '.')):
            return text  # public Hub repo id; peft resolves it without a token
        raise SystemExit(f'--adapter-path {path}: no such directory. Point it at the checkpoint folder that '
                         'holds adapter_config.json and adapter_model.safetensors.')
    if not (path / 'adapter_config.json').is_file():
        raise SystemExit(f'--adapter-path {path}: adapter_config.json is missing, so this is not a local '
                         'adapter directory. Point it at the PEFT checkpoint folder produced by training.')
    if not any(path.glob('adapter_model.*')):
        raise SystemExit(f'--adapter-path {path}: adapter_model.safetensors is missing next to adapter_config.json.')
    return path


def score(rows: list[dict], generate) -> dict:
    """``correct``, ``total`` and ``exact_match`` over the rows; ``generate`` maps a row to its text."""
    correct = sum(answers_match(extract_answer(generate(row)), row['answer']) for row in rows)
    return {'correct': correct, 'total': len(rows), 'exact_match': correct / len(rows) if rows else 0.0}


def load():
    """The tokenizer and the bf16 model on GPU 0; no token is read from the environment."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit('no CUDA device: this evaluation needs one GPU that holds the whole model.')
    tok = AutoTokenizer.from_pretrained(MODEL, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, token=False, dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=False)
    model.eval()
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise SystemExit('CPU/offload fallback forbidden: one GPU must hold the whole model.')
    return tok, model


def attach_adapter(model, path: Path):
    """Wrap the loaded model with a local PEFT adapter, kept in the model's dtype."""
    try:
        from peft import PeftModel
    except ImportError:
        raise SystemExit('--adapter-path needs the peft package; it is not installed in this image.')
    model = PeftModel.from_pretrained(model, str(path))
    model.eval()
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise SystemExit('adapter left weights off the GPU: one GPU must hold the whole model.')
    return model


def run(rows: list[dict], tok, model, max_new: int) -> dict:
    import torch

    def generate(row: dict) -> str:
        text = tok.apply_chat_template(row['prompt'], tokenize=False, add_generation_prompt=True)
        enc = tok(text, add_special_tokens=False, return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=max_new, use_cache=True,
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        return tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)

    return score(rows, generate)


def main() -> None:
    ap = argparse.ArgumentParser(description='Score the base model and an adapter on a GSM8K-style JSONL set.')
    ap.add_argument('--model', choices=('base', 'adapter', 'both'), default='both')
    ap.add_argument('--eval', type=str, required=True, help='JSONL rows of {prompt, answer}, local path or https URL')
    ap.add_argument('--adapter-path', type=str, default=None, help='local PEFT adapter directory or public Hub repo id')
    ap.add_argument('--max-new', type=int, default=MAX_NEW, help='new-token cap; greedy decoding ignores any seed')
    args = ap.parse_args()
    if args.max_new < 1:
        raise SystemExit(f'--max-new {args.max_new}: must be at least 1.')
    if args.model != 'base':
        if args.adapter_path is None:
            raise SystemExit('--model adapter or both needs --adapter-path pointing at the adapter checkpoint folder.')
        args.adapter_path = adapter_dir_or_die(args.adapter_path)
    rows = rows_of(args.eval)

    tok, model = load()
    out = {}
    if args.model in ('base', 'both'):
        out['base'] = run(rows, tok, model, args.max_new)
    if args.model in ('adapter', 'both'):
        model = attach_adapter(model, args.adapter_path)
        out['adapter'] = run(rows, tok, model, args.max_new)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
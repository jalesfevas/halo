"""Few-shot variant of the 40-item set: the same questions with three worked examples in the prompt.

The examples come from the training rows (which the model already saw during SFT), never from an evaluation set. The
answers and ids are the eval set's own; only the prompt grows, so a base model that needs examples and an adapter that
does not can be compared on the same questions.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
from build_dev import RULES

SHOT_IDS = ('tr-01', 'tr-07', 'tr-06')   # exact payment, instalments, abstention


def note_of(prompt: str) -> str:
    return prompt.split('\n\n', 1)[1] if '\n\n' in prompt else prompt


def main() -> None:
    train = [json.loads(line) for line in (ROOT / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    by_id = {}
    for row in train:
        user = next(m['content'] for m in row['prompt'] if m['role'] == 'user')
        answer = next(m['content'] for m in row['prompt'] if m['role'] == 'assistant')
        inv = json.loads(answer)['invoice_id']
        by_id[inv] = (note_of(user), answer)

    shots = []
    for inv in ('INV-TR-01', 'INV-TR-07', 'INV-TR-06'):
        note, answer = by_id[inv]
        shots.append(f'Contoh:\n{note}\nJawaban: {answer}')
    block = '\n\n'.join(shots)

    rows = [json.loads(line) for line in (ROOT / 'eval_new.jsonl').read_text(encoding='utf-8').splitlines()]
    out = []
    for i, row in enumerate(rows, 1):
        prompt = RULES + '\n\n' + block + '\n\nSekarang untuk kasus berikut:\n' + note_of(row['prompt'])
        out.append({'id': f'fs-{i:02d}', 'prompt': prompt, 'answer': row['answer']})
    (ROOT / 'eval_fewshot.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')
    print(json.dumps({'rows': len(out), 'shots': len(shots), 'bytes': (ROOT / 'eval_fewshot.jsonl').stat().st_size}))


if __name__ == '__main__':
    main()

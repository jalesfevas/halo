"""Guards for the 160-item held-out set: deterministic, distinct, balanced, and answer-consistent."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_eval_large import COUNT, SEED, build  # noqa: E402

SETS = ['train.jsonl', 'eval_new.jsonl', 'eval_abstain_hard.jsonl', 'eval_abstain_controls.jsonl',
        'dev.inputs.jsonl', 'eval_large.jsonl']


def load(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding='utf-8').splitlines()]


def prompt_text(row):
    p = row['prompt']
    return p if isinstance(p, str) else json.dumps(p, ensure_ascii=False, sort_keys=True)


class LargeSet(unittest.TestCase):
    def test_deterministic(self):
        a = json.dumps(build(), ensure_ascii=False, sort_keys=True)
        b = json.dumps(build(seed=SEED, count=COUNT), ensure_ascii=False, sort_keys=True)
        self.assertEqual(hashlib.sha256(a.encode()).hexdigest(), hashlib.sha256(b.encode()).hexdigest())
        on_disk = [json.loads(x) for x in (HERE / 'eval_large.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(on_disk), COUNT)
        stripped = [{k: r[k] for k in ('id', 'prompt', 'answer')} for r in build()]
        self.assertEqual(hashlib.sha256(json.dumps(on_disk, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                         hashlib.sha256(json.dumps(stripped, ensure_ascii=False, sort_keys=True).encode()).hexdigest())

    def test_no_overlap(self):
        large = load('eval_large.jsonl')
        ids = {r['id'] for r in large}
        prompts = {r['prompt'] for r in large}
        invoices = {r['answer']['invoice_id'] for r in large}
        self.assertEqual(len(ids), COUNT)
        self.assertEqual(len(prompts), COUNT)
        for name in SETS:
            if name == 'eval_large.jsonl':
                continue
            other = load(name)
            self.assertFalse(prompts & {prompt_text(r) for r in other}, f'prompt overlap with {name}')
            if other and 'id' in other[0]:
                self.assertFalse(ids & {r['id'] for r in other}, f'id overlap with {name}')
            if other and 'answer' in other[0]:
                self.assertFalse(invoices & {r['answer']['invoice_id'] for r in other}, f'invoice overlap with {name}')
            self.assertFalse(any('INV-LG-' in r['prompt'] for r in other), f'INV-LG-* text in {name}')

    def test_shapes_and_balance(self):
        rows = load('eval_large.jsonl')
        status = {}
        for r in rows:
            self.assertEqual(set(r), {'id', 'prompt', 'answer'})
            self.assertEqual(set(r['answer']), {'invoice_id', 'terbayar_rp', 'sisa_rp', 'status'})
            self.assertIn(r['answer']['status'], {'lunas', 'kurang', 'lebih', 'tidak_cukup_bukti'})
            self.assertIn(r['answer']['invoice_id'], r['prompt'])
            if r['answer']['status'] == 'tidak_cukup_bukti':
                self.assertIsNone(r['answer']['terbayar_rp'])
                self.assertIsNone(r['answer']['sisa_rp'])
            else:
                self.assertIsInstance(r['answer']['terbayar_rp'], int)
                expected = r['answer']['terbayar_rp'] + r['answer']['sisa_rp']
                self.assertEqual(r['answer']['status'],
                                 'lunas' if r['answer']['sisa_rp'] == 0 else
                                 'lebih' if r['answer']['sisa_rp'] < 0 else 'kurang')
                self.assertEqual(r['answer']['terbayar_rp'], expected - r['answer']['sisa_rp'])
            status[r['answer']['status']] = status.get(r['answer']['status'], 0) + 1
        self.assertEqual(sum(status.values()), COUNT)
        self.assertTrue(all(k in status for k in ('lunas', 'kurang', 'lebih', 'tidak_cukup_bukti')), status)
        self.assertGreaterEqual(status['tidak_cukup_bukti'], COUNT // 4, status)


if __name__ == '__main__':
    unittest.main(verbosity=2)

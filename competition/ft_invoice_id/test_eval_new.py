"""Held-out guards: 40 items, coverage of the required case types, zero overlap with train and dev."""
import json
from pathlib import Path
import unittest

import build_eval_new
import build_train
from evaluate import load, score, valid

HERE = Path(__file__).parent

class EvalNew(unittest.TestCase):
    def setUp(self):
        self.rows = build_eval_new.build()
        self.train = [json.loads(l) for l in (HERE/'train.jsonl').read_text().splitlines()]
        self.dev_prompts = set(load(HERE/'dev.inputs.jsonl', 'prompt').values())

    def test_count_and_unique_ids(self):
        self.assertEqual(len(self.rows), 40)
        self.assertEqual(len({r['id'] for r in self.rows}), 40)

    def test_coverage(self):
        status = [r['answer']['status'] for r in self.rows]
        self.assertGreaterEqual(status.count('tidak_cukup_bukti'), 8, 'abstention cases')
        self.assertGreaterEqual(status.count('lebih'), 2, 'overpayment cases')
        multi = sum(1 for r in self.rows if r['answer']['terbayar_rp'] and sum(1 for w in r['prompt'].split() if w.startswith('Rp')) > 1)
        self.assertGreaterEqual(multi, 10, 'instalment cases')
        lookalike = sum(1 for r in self.rows if '-0' in ''.join(c for c in r['answer']['invoice_id'] if c.isdigit())[-1:] or r['prompt'].count('INV-EV-') >= 3)
        self.assertGreaterEqual(lookalike, 5, 'look-alike invoice numbers')

    def test_no_overlap_with_train_or_dev(self):
        train_prompts = {r['prompt'][0]['content'] for r in self.train}
        train_ids = {json.loads(r['prompt'][1]['content'])['invoice_id'] for r in self.train}
        dev_ids = {v['invoice_id'] for v in load(HERE/'dev.gold.jsonl', 'answer').values()}
        for r in self.rows:
            self.assertNotIn(r['prompt'], train_prompts)
            self.assertNotIn(r['prompt'], self.dev_prompts)
            self.assertNotIn(r['answer']['invoice_id'], train_ids)
            self.assertNotIn(r['answer']['invoice_id'], dev_ids)

    def test_answers_valid_and_consistent(self):
        gold = {r['id']: r['answer'] for r in self.rows}
        for r in self.rows:
            self.assertTrue(valid(r['answer']), r['id'])
            text = json.dumps(r['answer'], separators=(',', ':'))
            self.assertEqual(json.loads(text), r['answer'])
        self.assertEqual(score(gold, {k: json.dumps(v) for k, v in gold.items()})['correct'], 40)

if __name__ == '__main__':
    unittest.main()

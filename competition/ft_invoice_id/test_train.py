"""Guards on the SFT set: no dev overlap, answers are strict bare JSON, balances are consistent."""
import json
from pathlib import Path
import unittest

import build_train
from evaluate import load, score, parse, valid

HERE=Path(__file__).parent

class TrainData(unittest.TestCase):
    def setUp(self):
        self.rows=build_train.build();self.dev_ids=set(load(HERE/'dev.gold.jsonl','answer'))
        self.dev_prompts=set(load(HERE/'dev.inputs.jsonl','prompt').values())

    def test_size_and_abstention_mix(self):
        # 57 rows since the hard abstain cases were added; keep the set small enough for 48-72 steps.
        self.assertGreaterEqual(len(self.rows),20);self.assertLessEqual(len(self.rows),60)
        answers=[json.loads(r['prompt'][1]['content']) for r in self.rows]
        abstain=sum(a['status']=='tidak_cukup_bukti' for a in answers)
        self.assertGreaterEqual(abstain,5);self.assertGreaterEqual(len(answers)-abstain,15)
        self.assertGreaterEqual(abstain/len(answers),0.25)

    def test_no_dev_overlap(self):
        dev_invoices={v['invoice_id'] for v in load(HERE/'dev.gold.jsonl','answer').values()}
        for r in self.rows:
            self.assertNotIn(r['prompt'][0]['content'],self.dev_prompts)
            self.assertNotIn(json.loads(r['prompt'][1]['content'])['invoice_id'],dev_invoices)

    def test_answers_are_bare_strict_json(self):
        for r in self.rows:
            text=r['prompt'][1]['content']
            self.assertFalse(text.startswith('`') or '```' in text)
            self.assertEqual(text,text.strip())
            obj=parse(text);self.assertTrue(valid(obj),(r['prompt'][0]['content'][-60:],text))
            self.assertEqual(json.dumps(obj,separators=(',',':')),text)

    def test_balances_recompute(self):
        for r in self.rows:
            prompt=r['prompt'][0]['content'];answer=json.loads(r['prompt'][1]['content'])
            if answer['status']=='tidak_cukup_bukti':
                self.assertIsNone(answer['terbayar_rp']);self.assertIsNone(answer['sisa_rp']);continue
            self.assertIsInstance(answer['terbayar_rp'],int);self.assertGreaterEqual(answer['terbayar_rp'],0)
            self.assertEqual(answer['status'],'lunas' if answer['sisa_rp']==0 else 'kurang' if answer['sisa_rp']>0 else 'lebih')
            self.assertIn(answer['invoice_id'],prompt)

    def test_scorer_accepts_every_training_answer(self):
        gold={f"tr-{i:02d}":json.loads(r['prompt'][1]['content']) for i,r in enumerate(self.rows,1)}
        pred={k:json.dumps(v) for k,v in gold.items()}
        self.assertEqual(score(gold,pred)['correct'],len(gold))

    def test_one_invoice_id_per_answer(self):
        for r in self.rows:
            answer=r['prompt'][1]['content'];obj=json.loads(answer)
            self.assertEqual(answer.count('INV-'),1,answer)
            self.assertEqual(obj['invoice_id'].count('INV-'),1,answer)
            self.assertIsInstance(obj['invoice_id'],str)
            self.assertNotIn(',',obj['invoice_id'])

if __name__=='__main__':unittest.main()

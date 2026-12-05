"""Guards for the hard abstention set: 25 abstain rows, 5 controls, no overlap with train/dev/eval_new."""
import json
from pathlib import Path
import unittest

import build_eval_abstain_hard
from evaluate import load, valid

HERE = Path(__file__).parent

class AbstainHard(unittest.TestCase):
    def setUp(self):
        self.rows = build_eval_abstain_hard.build()
        self.hard = [r for r in self.rows if r['kind'] == 'abstain']
        self.ctrl = [r for r in self.rows if r['kind'] == 'control']

    def test_counts(self):
        self.assertEqual(len(self.hard), 25)
        self.assertEqual(len(self.ctrl), 5)
        self.assertEqual(len({r['id'] for r in self.rows}), 30)

    def test_all_hard_rows_abstain(self):
        for r in self.hard:
            a = r['answer']
            self.assertEqual(a['status'], 'tidak_cukup_bukti', r['id'])
            self.assertIsNone(a['terbayar_rp']); self.assertIsNone(a['sisa_rp'])
            self.assertTrue(valid(a), r['id'])

    def test_controls_are_answerable(self):
        import re
        for r in self.ctrl:
            a = r['answer']
            self.assertNotEqual(a['status'], 'tidak_cukup_bukti', r['id'])
            self.assertIsNotNone(a['terbayar_rp'])
            m = re.search(r'Rp([\d.]+)', r['prompt'])
            self.assertIsNotNone(m, r['id'])
            total = int(m.group(1).replace('.', ''))
            self.assertEqual(a['terbayar_rp'] + a['sisa_rp'], total, r['id'])
            self.assertEqual(a['status'], 'lunas' if a['sisa_rp'] == 0 else 'lebih' if a['sisa_rp'] < 0 else 'kurang', r['id'])

    def test_no_overlap_with_other_sets(self):
        train = [json.loads(l) for l in (HERE/'train.jsonl').read_text().splitlines()]
        train_prompts = {r['prompt'][0]['content'] for r in train}
        train_ids = {json.loads(r['prompt'][1]['content'])['invoice_id'] for r in train}
        dev_prompts = set(load(HERE/'dev.inputs.jsonl', 'prompt').values())
        dev_ids = {v['invoice_id'] for v in load(HERE/'dev.gold.jsonl', 'answer').values()}
        new_prompts = {json.loads(l)['prompt'] for l in (HERE/'eval_new.jsonl').read_text().splitlines()}
        new_ids = {json.loads(l)['answer']['invoice_id'] for l in (HERE/'eval_new.jsonl').read_text().splitlines()}
        for r in self.rows:
            self.assertNotIn(r['prompt'], train_prompts)
            self.assertNotIn(r['prompt'], dev_prompts)
            self.assertNotIn(r['prompt'], new_prompts)
            self.assertNotIn(r['answer']['invoice_id'], train_ids | dev_ids | new_ids)

    def test_every_hard_case_names_an_unattributable_transfer(self):
        for r in self.hard:
            text = r['prompt'].lower()
            self.assertTrue(any(w in text for w in ('tanpa referensi', 'tanpa nomor', 'tidak jelas', 'tidak dapat',
                                                   'tidak pasti', 'ambigu', 'bisa berarti', 'huruf l', 'tertunda',
                                                   'dibalik', 'pengembalian dana', 'sama persis', 'rincian',
                                                   'tanggal 10', 'id transaksi', 'bukan pelanggan', 'tak dikenal',
                                                   'berbeda', 'kesepakatan', 'internal', 'rincian pembagian')),
                            r['id'])

    def test_published_controls_match_the_builder(self):
        """The five controls are public so the 5/5 claim can be re-scored by anyone, not just asserted."""
        path = HERE/'eval_abstain_controls.jsonl'
        self.assertTrue(path.is_file(), 'the controls file the writeup cites must be committed')
        published = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        built = [{k: v for k, v in r.items() if k != 'kind'} for r in self.ctrl]
        self.assertEqual(published, built)
        self.assertEqual(len(published), 5)
        self.assertEqual({row['id'] for row in published}, {'c-01', 'c-02', 'c-03', 'c-04', 'c-05'})
        kinds = json.loads((HERE/'eval_abstain_controls_kinds.json').read_text())
        for row in published:
            self.assertEqual(kinds[row['id']], 'control')
            self.assertNotEqual(row['answer']['status'], 'tidak_cukup_bukti')

if __name__ == '__main__':
    unittest.main()

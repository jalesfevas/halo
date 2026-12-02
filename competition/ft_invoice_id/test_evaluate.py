import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from build_dev import build
from evaluate import load, score

HERE=Path(__file__).parent
class TestDevScorer(unittest.TestCase):
    def setUp(self):
        self.gold=load(HERE/'dev.gold.jsonl','answer')
        self.correct={k:json.dumps(dict(reversed(list(v.items()))),indent=2) for k,v in self.gold.items()}
    def test_golden_ledger_and_split(self):
        # Independent hand-checked amounts; no recomputation using the generator.
        expected=[(250000,0,'lunas'),(775000,425000,'kurang'),(500000,-20000,'lebih'),(0,95000,'kurang'),(315000,315000,'kurang'),(None,None,'tidak_cukup_bukti'),(None,None,'tidak_cukup_bukti'),(1000000,1,'kurang')]
        self.assertEqual([(v['terbayar_rp'],v['sisa_rp'],v['status']) for v in self.gold.values()],expected)
        inputs=load(HERE/'dev.inputs.jsonl','prompt');self.assertEqual(inputs.keys(),self.gold.keys());self.assertEqual(len(set(inputs.values())),len(expected));self.assertEqual(build()[1],[{'id':k,'answer':v} for k,v in self.gold.items()])
    def test_exact_and_reordered(self):self.assertEqual(score(self.gold,self.correct)['exact_match'],1.0)
    def test_one_rupiah(self):
        self.correct['dev-02']=json.dumps({**self.gold['dev-02'],'sisa_rp':424999});self.assertEqual(score(self.gold,self.correct)['correct'],7)
    def test_missing_invalid_and_extra_fields(self):
        for bad in ['```json\n{}\n```',json.dumps({**self.gold['dev-01'],'extra':0}),'{"status":"lunas","status":"kurang"}', 'null', '{}', 'NaN']:
            self.assertEqual(score(self.gold,{'dev-01':bad})['by_id']['dev-01'],'invalid')
        self.assertEqual(score(self.gold,{})['correct'],0)
        self.assertEqual(score(self.gold,{})['total'],8)
    def test_number_types_and_abstention(self):
        for x in (True,250000.0,'250000',None):
            bad=json.dumps({**self.gold['dev-01'],'terbayar_rp':x}); self.assertEqual(score(self.gold,{'dev-01':bad})['by_id']['dev-01'],'invalid')
        wrong=json.dumps({**self.gold['dev-06'],'terbayar_rp':0});self.assertEqual(score(self.gold,{'dev-06':wrong})['by_id']['dev-06'],'invalid')
    def test_unknown_and_duplicate_id(self):
        with self.assertRaises(ValueError): score(self.gold,{'unknown':'{}'})
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'pred';f.write_text('{"id":"x","output":"{}"}\n'*2)
            with self.assertRaises(ValueError):load(f,'output')
    def test_real_cli_gold_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'control.jsonl'
            for corrupted in (False, True):
                pred=dict(self.correct)
                if corrupted: pred['dev-08']='not JSON'
                path.write_text(''.join(json.dumps({'id':k,'output':v})+'\n' for k,v in pred.items()))
                r=json.loads(subprocess.check_output([sys.executable,str(HERE/'evaluate.py'),'--gold',str(HERE/'dev.gold.jsonl'),'--pred',str(path)],text=True));self.assertEqual((r['correct'],r['total']),(7 if corrupted else 8,8))
if __name__=='__main__':unittest.main()

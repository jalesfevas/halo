"""CPU-only protocol/guard tests. No model, provider account or GPU is required."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import baseline_core as core
import baseline_modal as launch

class TinyTokenizer:
    lut={'<|channel|>':1,'<|message|>':2,'<|return|>':3,'<|end|>':4,'<|start|>':5,'<|call|>':6,'<|constrain|>':7,'assistant':8,'analysis':9,'final':10}
    all_special_ids=[1,2,3,4,5,6,7]
    def encode(self,s,**kwargs):return [self.lut[s]]
    def convert_tokens_to_ids(self,s):return self.lut[s]
    def decode(self,ids,**kwargs):return ''.join(chr(n) for n in ids)

class BaselineTest(unittest.TestCase):
    def test_no_network_plan(self):
        with patch('subprocess.check_output',side_effect=AssertionError('network call')):
            p=launch.offline_plan();self.assertEqual((p['items'],p['gpu_submissions'],p['gold_sent_to_worker']),(8,0,False));self.assertNotIn('torch',sys.modules)
        here=Path(__file__).parent
        self.assertEqual(json.loads(subprocess.check_output([sys.executable,'-S',str(here/'baseline_modal.py'),'--plan']))['revision'],core.REV)
        with self.assertRaises(ValueError):core.read_inputs(here/'dev.gold.jsonl')
    def test_raw_final_preserved(self):
        t=TinyTokenizer(); text='  { "x": 7 }\n'; ans=([1,10,2]+list(map(ord,text))+[3]); self.assertEqual(core.parse_final(ans,t),(text,'final'))
        self.assertEqual(core.parse_final([1,9,2,111,4,5,8]+ans,t),(text,'final'))
    def test_no_repairs_and_no_reasoning_as_output(self):
        t=TinyTokenizer();text='```json\nbroken\n```';self.assertEqual(core.parse_final([1,10,2]+list(map(ord,text))+[3],t)[0],text)
        for bad in ([1,9,2,111,3], [1,10,2,111], [1,10,2,111,4,3], [6,3], [], [1,9,2,1,10,2,111,3]):
            self.assertEqual(core.parse_final(bad,t)[0],'')
    def test_gate(self):
        a={'app_id':'ap-test','description':launch.OPT_APP,'functions':{'bench':{'id':'fu-test'}}}
        def check(status, rows=None, result=None):
            def fetch(*argv):
                if argv[:2]==('app','info'): return a
                if argv[:2]==('function','calls'):return rows if rows is not None else [{'function_call_id':'fc-test','status':status}]
                return result
            return launch.require_terminal(fetch,lambda: result)
        for status in ['pending','running','unknown','']:
            with self.assertRaises(ValueError):check(status)
        with self.assertRaises(ValueError):check('failure',[])
        with self.assertRaises(ValueError):check('failure',[{'function_call_id':'fc-a','status':'failure'},{'function_call_id':'fc-b','status':'failure'}])
        self.assertEqual(check('failure',result={'row':'x'}),'failure'); self.assertEqual(check('terminated',result={'row':'x'}),'terminated')
        with self.assertRaises(ValueError):check('success',result={'row':'other'})
        self.assertEqual(check('success',result={'row':launch.OPT_ROW,'points':[{'key':'4096x1','base_fits':True,'head_fits':True}],'verdict':{'pass':True}}),'success')

if __name__=='__main__': unittest.main()

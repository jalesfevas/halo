"""Stdlib-only exact match for JSONL {id, output: <model's raw final text>}."""
import argparse
import json
from pathlib import Path

KEYS={'invoice_id','terbayar_rp','sisa_rp','status'}
STATES={'lunas','kurang','lebih','tidak_cukup_bukti'}

def unique(items):
    obj={}
    for k,v in items:
        if k in obj: raise ValueError('duplicate_key')
        obj[k]=v
    return obj

def reject_constant(_): raise ValueError('nonfinite_number')

def parse(s):
    return json.loads(s,object_pairs_hook=unique,parse_constant=reject_constant)

def valid(x):
    if not isinstance(x,dict) or set(x)!=KEYS or type(x['invoice_id']) is not str or not x['invoice_id']:
        return False
    if type(x['status']) is not str or x['status'] not in STATES: return False
    p,s=x['terbayar_rp'],x['sisa_rp']
    if x['status']=='tidak_cukup_bukti': return p is None and s is None
    if type(p) is not int or type(s) is not int or p<0: return False
    return x['status']==('lunas' if s==0 else 'kurang' if s>0 else 'lebih')

def load(path,field):
    result={}
    for i,line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(),1):
        r=parse(line)
        if not isinstance(r,dict) or set(r)!={'id',field} or type(r['id']) is not str or not r['id']:
            raise ValueError(f'{path}:{i}: invalid envelope (expected id and {field})')
        if r['id'] in result: raise ValueError(f'{path}:{i}: duplicate id {r["id"]}')
        result[r['id']]=r[field]
    return result

def score(gold,pred):
    if not gold or any(not valid(g) for g in gold.values()): raise ValueError('empty or invalid gold')
    if unknown:=set(pred)-set(gold): raise ValueError(f'unknown prediction IDs: {sorted(unknown)}')
    by_id={}
    for k,g in gold.items():
        if k not in pred: by_id[k]='missing'; continue
        try:
            if type(pred[k]) is not str: raise ValueError('not raw text')
            obj=parse(pred[k]); ok=valid(obj)
        except (ValueError,RecursionError): ok=False
        by_id[k]='invalid' if not ok else 'correct' if obj==g else 'mismatch'
    hits=sum(x=='correct' for x in by_id.values())
    return {'correct':hits,'total':len(gold),'exact_match':hits/len(gold),'by_id':by_id}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gold',type=Path,required=True);ap.add_argument('--pred',type=Path,required=True);args=ap.parse_args()
    try: print(json.dumps(score(load(args.gold,'answer'),load(args.pred,'output')),ensure_ascii=False,indent=2))
    except (ValueError,OSError) as e: ap.exit(2,f'{e}\n')

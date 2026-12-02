"""Pinned baseline protocol: CPU-only helpers at import; model loading is restricted to Modal."""
import hashlib
import json
from pathlib import Path

MODEL='openai/gpt-oss-20b'
REV='6cee5e81ee83917806bbde320786a8fb61efebee'
IMAGE='public.ecr.aws/whitecircle/halo:blackwell-1.3.0'
INPUT_SHA='e979bef7cc1508e055345ab8f663887a315fb909042cfcc6c04fdb6dd3a1a3fa'
TEMPLATE_SHA='a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146'
DATE='2026-12-02'
SEED=42
MAX_NEW=1024

def sha(b):return hashlib.sha256(b).hexdigest()

def read_inputs(path, expected=INPUT_SHA):
    data=Path(path).read_bytes()
    if expected is not None and sha(data)!=expected: raise ValueError('Unexpected input hash; refuse changed prompts or gold file')
    rows=[json.loads(line) for line in data.splitlines()]
    if any(set(r)!={'id','prompt'} or not isinstance(r['prompt'],str) or not r['prompt'].strip() for r in rows) or len({r['id'] for r in rows})!=len(rows) or not rows: raise ValueError('Invalid input rows')
    return rows

def freeze_date(template):
    expr='strftime_now("%Y-%m-%d")'
    if sha(template.encode())!=TEMPLATE_SHA or template.count(expr)!=1: raise ValueError('Unexpected Harmony template')
    return template.replace(expr, json.dumps(DATE))

def parse_final(ids,tokenizer):
    """Generation starts immediately after <|start|>assistant. Drop framing, never fix JSON."""
    enc=lambda x:tokenizer.encode(x,add_special_tokens=False)
    chan=enc('<|channel|>'); msg=enc('<|message|>'); end=enc('<|end|>'); ret=enc('<|return|>')
    reserved=set(tokenizer.all_special_ids)|{tokenizer.convert_tokens_to_ids(s) for s in ('<|start|>','<|end|>','<|return|>','<|call|>','<|channel|>','<|message|>','<|constrain|>')}
    final=chan+enc('final')+msg; analysis=chan+enc('analysis')+msg
    restart=enc('<|start|>')+enc('assistant'); ids=list(ids)
    if any(len(x)!=1 for x in (chan,msg,end,ret)): raise ValueError('Unexpected Harmony special-token encoding')
    if ids[:len(analysis)]==analysis:
        body=ids[len(analysis):]; j=next((i for i,t in enumerate(body) if t in reserved),len(body))
        if body[j:j+len(end+restart)]!=end+restart:return '', 'invalid_or_unfinished_analysis'
        ids=body[j+len(end+restart):]
    if ids[:len(final)]!=final:return '', 'no_final_channel'
    if ids[-1:]!=ret:return '', 'unterminated_final'
    body=ids[len(final):-1]
    if any(t in reserved for t in body):return '', 'unexpected_control_token'
    return tokenizer.decode(body,skip_special_tokens=False,clean_up_tokenization_spaces=False), 'final'

def generate_remote(inputs, dest, commit, adapter=None, expected_sha=INPUT_SHA):
    import modal
    if modal.is_local():raise RuntimeError('Remote Modal worker required: no local inference path')
    from datetime import datetime,timezone
    import torch, transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer,Mxfp4Config,set_seed
    dest=Path(dest); rows=read_inputs(inputs,expected_sha);dest.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one Modal GPU required')
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False)
    from huggingface_hub import hf_hub_download
    template=freeze_date(Path(hf_hub_download(MODEL,'chat_template.jinja',revision=REV)).read_bytes().decode('utf-8')); set_seed(SEED)
    meta: dict = dict(model=MODEL,revision=REV,image=IMAGE,input_sha256=expected_sha,template_sha256=TEMPLATE_SHA,effective_template_sha256=sha(template.encode()),fixed_prompt_date=DATE,decoding='greedy',reasoning_effort='low',seed=SEED,max_new_tokens=MAX_NEW,attention='eager',weights='MXFP4 dequantized to bfloat16',torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),items=len(rows),state='loading',started_at=datetime.now(timezone.utc).isoformat())
    def status():
        p=dest/'run.json'; t=p.with_suffix('.tmp');t.write_text(json.dumps(meta,indent=2));t.replace(p);commit()
    status()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,trust_remote_code=False,dtype=torch.bfloat16,device_map={'':0},quantization_config=Mxfp4Config(dequantize=True),attn_implementation='eager')
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,adapter)
        meta['adapter']=str(adapter);meta['adapter_files']=sorted(p.name for p in Path(adapter).glob('*.json'))
    model=model.eval()
    if any(p.device.type!='cuda' for p in model.parameters()):raise RuntimeError('CPU/offload fallback forbidden')
    meta.update(state='generating');status();partial=dest/'predictions.partial.jsonl'; audit=[]
    with torch.inference_mode(),partial.open('x',encoding='utf-8') as f:
        for r in rows:
            text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],chat_template=template,reasoning_effort='low',tokenize=False,add_generation_prompt=True)
            if not text.endswith('<|start|>assistant'):raise ValueError('Unexpected generation prefix')
            enc=tok(text,add_special_tokens=False,return_tensors='pt').to('cuda:0'); n=enc['input_ids'].shape[1]
            out=model.generate(**enc,do_sample=False,num_beams=1,max_new_tokens=MAX_NEW,use_cache=True,return_dict_in_generate=False)
            ids=out[0,n:].tolist();answer,finish=parse_final(ids,tok)
            f.write(json.dumps({'id':r['id'],'output':answer},ensure_ascii=False)+'\n');f.flush()
            audit.append({'id':r['id'],'input_tokens':n,'generated_tokens':len(ids),'final_channel':finish,'rendered_prompt_sha256':sha(text.encode())});meta.update(completed_items=len(audit),rows=audit);status()
    target=dest/'predictions.jsonl';partial.replace(target);meta.update(state='complete',predictions_sha256=sha(target.read_bytes()),finished_at=datetime.now(timezone.utc).isoformat());status()
    return {'items':len(rows),'predictions_sha256':meta['predictions_sha256'],'path':str(target)}

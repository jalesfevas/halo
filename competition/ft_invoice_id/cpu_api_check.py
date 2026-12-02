"""CPU-only API check inside the same image; downloads the tokenizer, never the weights."""
from pathlib import Path
import modal
app=modal.App('halo-invoice-baseline-cpucheck')
image=modal.Image.from_registry('public.ecr.aws/whitecircle/halo:blackwell-1.3.0').entrypoint([]).env({'HF_HUB_DISABLE_TELEMETRY':'1'})
@app.function(image=image,cpu=2,memory=8192,timeout=600,retries=0,min_containers=0,serialized=True,include_source=False)
def check():
    import inspect,json,sys,torch,transformers
    out={'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda}
    out['has_Mxfp4Config']=hasattr(transformers,'Mxfp4Config')
    for mod in ('kernels','triton','huggingface_hub','jinja2'):
        try:__import__(mod);out[mod]=True
        except Exception as e:out[mod]=type(e).__name__
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('openai/gpt-oss-20b',revision='6cee5e81ee83917806bbde320786a8fb61efebee')
    tmpl=tok.get_chat_template();out['template_sha_check']='strftime_now("%Y-%m-%d")' in tmpl and tmpl.count('strftime_now')>=1
    text=tok.apply_chat_template([{'role':'user','content':'halo'}],chat_template=tmpl,reasoning_effort='low',tokenize=False,add_generation_prompt=True)
    out['ends_with_generation_prompt']=text.endswith('<|start|>assistant');out['rendered_tail']=text[-160:]
    out['special_ids']={t:tok.convert_tokens_to_ids(t) for t in ('<|start|>','<|end|>','<|return|>','<|channel|>','<|message|>','<|call|>')}
    out['all_special_ok']=all(isinstance(v,int) and v>=0 for v in out['special_ids'].values())
    if out['has_Mxfp4Config']:
        sig=inspect.signature(transformers.Mxfp4Config);out['Mxfp4Config_params']=list(sig.parameters)
    return json.dumps(out,indent=2)
@app.local_entrypoint()
def main():
    print(check.remote())

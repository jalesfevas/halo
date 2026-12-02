"""Default = offline plan. Explicit future submission checks the original benchmark input first."""
import argparse
import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from baseline_core import IMAGE, MODEL, REV, SEED, MAX_NEW, INPUT_SHA, read_inputs

HERE=Path(__file__).resolve().parent
APP='halo-invoice-dev-baseline'
VOLUME='halo-invoice-dev-predictions'
OPT_APP='halo-gptoss-ep2-batch-v2'
OPT_VOLUME='halo-ep2-pilot-evidence'
OPT_RESULT='ep2-bd811233-4096x1-v2/result/result.json'
OPT_ROW='gpt-oss-20b-sft-ep2'
FAILURES={'failure','failed','terminated','timeout','idle timeout','init failure','internal failure','memory manager eviction','cancelled','canceled'}

def cli_json(*argv):
    return json.loads(subprocess.check_output(['modal',*argv],text=True,timeout=45))

def require_terminal(receipt,read=cli_json):
    for key,prefix in [('app','ap'),('function','fu'),('call','fc')]:
        if not re.fullmatch(prefix+r'-[a-zA-Z0-9]+',str(receipt.get(key,''))):raise ValueError('Invalid benchmark receipt')
    info=read('app','info',receipt['app'],'--json')
    if info.get('app_id')!=receipt['app'] or info.get('description')!=OPT_APP or info.get('functions',{}).get('bench',{}).get('id')!=receipt['function']:raise ValueError('Receipt does not identify the benchmark')
    calls=read('function','calls',receipt['function'],'--tail','1000','--json'); matched=[c for c in calls if c.get('function_call_id')==receipt['call']]
    if len(matched)!=1:raise ValueError('Original input not uniquely verified; no GPU submission')
    state=matched[0]['status']
    if state in FAILURES:return state
    if state in {'success','succeeded','completed'}:
        result=read('volume','get',OPT_VOLUME,OPT_RESULT,'-')
        if result.get('row')!=OPT_ROW or not any(x.get('key')=='4096x1' for x in result.get('row_points',[])) or not isinstance(result.get('verdict',{}).get('pass'),bool):raise ValueError('No verified 4096x1 benchmark result')
        return state
    raise ValueError(f'Benchmark state {state!r} is not terminal; no GPU submission')

def offline_plan():
    return dict(action='plan_only',gpu_submissions=0,model=MODEL,revision=REV,image=IMAGE,requested_gpu='B200:1',items=len(read_inputs(HERE/'dev.inputs.jsonl')),input_sha256=INPUT_SHA,seed=SEED,max_new_tokens=MAX_NEW,gold_sent_to_worker=False)

def remote_entry(run_id):
    import re,sys
    from pathlib import Path
    import modal
    if modal.is_local() or not re.fullmatch('[a-f0-9]{32}',run_id):raise RuntimeError('Remote-only invocation with a valid run ID required')
    sys.path.insert(0,'/opt/invoice');from baseline_core import generate_remote
    return generate_remote('/opt/invoice/dev.inputs.jsonl',Path('/invoice-evidence')/run_id,modal.Volume.from_name('halo-invoice-dev-predictions').commit)

def submit(receipt_file,output):
    state=require_terminal(json.loads(Path(receipt_file).read_text()));plan=offline_plan()
    import modal  # No SDK dependency or network call on the default path.
    vol=modal.Volume.from_name(VOLUME,create_if_missing=True); app=modal.App(APP)
    img=modal.Image.from_registry(IMAGE).entrypoint([]).env({'HF_HUB_DISABLE_TELEMETRY':'1'}).add_local_file(HERE/'baseline_core.py','/opt/invoice/baseline_core.py').add_local_file(HERE/'dev.inputs.jsonl','/opt/invoice/dev.inputs.jsonl')
    app.function(name='infer',image=img,gpu='B200',cpu=4,memory=65536,timeout=1800,retries=0,min_containers=0,max_containers=1,scaledown_window=2,include_source=False,serialized=True,volumes={'/invoice-evidence':vol})(remote_entry)
    # Reserve a client receipt before the state change; a partial receipt is not permission to retry.
    run_id=uuid4().hex; out=Path(output)
    with out.open('x') as f:
        f.write(json.dumps({'run_id':run_id,'state':'reserved','opt_state':state})+'\n');f.flush()
        app.deploy(environment_name='main'); fn=modal.Function.from_name(APP,'infer',environment_name='main'); call=fn.spawn(run_id)
        receipt=dict(run_id=run_id,app=app.app_id,function=fn.object_id,call=call.object_id,volume=VOLUME,path=run_id+'/predictions.jsonl',items=plan['items'])
        f.seek(0);f.truncate();f.write(json.dumps(receipt)+'\n');print(json.dumps(receipt))

def main():
    parser=argparse.ArgumentParser(description=__doc__);m=parser.add_mutually_exclusive_group();m.add_argument('--plan',action='store_true');m.add_argument('--submit',action='store_true');parser.add_argument('--opt-receipt');parser.add_argument('--save-receipt');args=parser.parse_args()
    if not args.submit:print(json.dumps(offline_plan(),indent=2));return
    if not args.opt_receipt or not args.save_receipt:parser.error('--submit requires --opt-receipt and a new --save-receipt path')
    try:submit(args.opt_receipt,args.save_receipt)
    except (ValueError,OSError) as e:parser.exit(2,str(e)+'\n')
if __name__=='__main__':main()

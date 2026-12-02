"""Default = offline plan. Explicit future submission checks the original benchmark input first."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from baseline_core import IMAGE, MODEL, REV, SEED, MAX_NEW, INPUT_SHA, read_inputs

HERE=Path(__file__).resolve().parent
APP='halo-invoice-dev-baseline'
VOLUME='halo-invoice-dev-predictions'
OPT_APP='halo-gptoss-ep2-batch-v2'
OPT_VOLUME='halo-ep2-pilot-evidence'
OPT_RESULT='ep2-98049ea1-4096x1-v4/result/result.json'
OPT_ROW='gpt-oss-20b-sft-ep2'
FAILURES={'failure','failed','terminated','timeout','idle timeout','init failure','internal failure','memory manager eviction','cancelled','canceled'}

def cli_json(*argv):
    return json.loads(subprocess.check_output(['modal',*argv],text=True,timeout=45))

def require_terminal(read=cli_json,fetch_result=None):
    """The optimization prerequisite is the persisted reference result plus a successful input, not a client handle."""
    info=read('app','info',OPT_APP,'--json')
    if info.get('description')!=OPT_APP or not info.get('app_id','').startswith('ap-'):raise ValueError('Benchmark app not identified')
    calls=read('function','calls',info['functions']['bench']['id'],'--since','7d','--json')
    if len(calls)!=1:raise ValueError(f'Expected one benchmark input, found {len(calls)}')
    state=calls[0]['status']
    if state in FAILURES:return state
    if state not in {'success','succeeded','completed'}:raise ValueError(f'Benchmark state {state!r} is not terminal; no GPU submission')
    if fetch_result is None:
        def _download():
            with tempfile.NamedTemporaryFile(suffix='.json',delete=False) as fh:path=fh.name
            subprocess.run(['modal','volume','get',OPT_VOLUME,OPT_RESULT,path,'--force'],check=True,text=True,timeout=120)
            return json.loads(Path(path).read_text())
        result=_download()
    else:
        result=fetch_result()
    point=[p for p in result.get('points',[]) if p.get('key')=='4096x1']
    if result.get('row')!=OPT_ROW or len(point)!=1 or not (point[0].get('base_fits') and point[0].get('head_fits')) or not result.get('verdict',{}).get('pass'):
        raise ValueError('No verified passing 4096x1 benchmark result on the Volume')
    return state

def offline_plan():
    return dict(action='plan_only',gpu_submissions=0,model=MODEL,revision=REV,image=IMAGE,requested_gpu='B200:1',items=len(read_inputs(HERE/'dev.inputs.jsonl')),input_sha256=INPUT_SHA,seed=SEED,max_new_tokens=MAX_NEW,gold_sent_to_worker=False)

def remote_entry(run_id):
    import re,sys
    from pathlib import Path
    import modal
    if modal.is_local() or not re.fullmatch('[a-f0-9]{32}',run_id):raise RuntimeError('Remote-only invocation with a valid run ID required')
    sys.path.insert(0,'/opt/invoice');from baseline_core import generate_remote
    return generate_remote('/opt/invoice/dev.inputs.jsonl',Path('/invoice-evidence')/run_id,modal.Volume.from_name('halo-invoice-dev-predictions').commit)

def submit(output,skip_prereq=False):
    state=None if skip_prereq else require_terminal();plan=offline_plan()
    import modal  # No SDK dependency or network call on the default path.
    vol=modal.Volume.from_name(VOLUME,create_if_missing=True); app=modal.App(APP)
    # The image ships transformers 5.24.1 with Mxfp4Config but not the `kernels` runtime the MXFP4 checkpoint needs.
    img=(modal.Image.from_registry(IMAGE).entrypoint([])
         .run_commands("pip install --no-cache-dir 'kernels>=0.6'")
         .env({'HF_HUB_DISABLE_TELEMETRY':'1'})
         .add_local_file(HERE/'baseline_core.py','/opt/invoice/baseline_core.py')
         .add_local_file(HERE/'dev.inputs.jsonl','/opt/invoice/dev.inputs.jsonl'))
    app.function(name='infer',image=img,gpu='B200',cpu=4,memory=65536,timeout=1800,retries=0,min_containers=0,max_containers=1,scaledown_window=2,include_source=False,serialized=True,volumes={'/invoice-evidence':vol})(remote_entry)
    # Reserve a client receipt before the state change; a partial receipt is not permission to retry.
    run_id=uuid4().hex; out=Path(output)
    with out.open('x') as f:
        f.write(json.dumps({'run_id':run_id,'state':'reserved','opt_state':state})+'\n');f.flush()
        app.deploy(environment_name='main'); fn=modal.Function.from_name(APP,'infer',environment_name='main'); call=fn.spawn(run_id)
        receipt=dict(run_id=run_id,app=app.app_id,function=fn.object_id,call=call.object_id,volume=VOLUME,path=run_id+'/predictions.jsonl',items=plan['items'])
        f.seek(0);f.truncate();f.write(json.dumps(receipt)+'\n');print(json.dumps(receipt))

def main():
    parser=argparse.ArgumentParser(description=__doc__);m=parser.add_mutually_exclusive_group();m.add_argument('--plan',action='store_true');m.add_argument('--submit',action='store_true');parser.add_argument('--save-receipt');parser.add_argument('--skip-prereq',action='store_true',help='judged rerun only: do not require the optimization benchmark result');args=parser.parse_args()
    if not args.submit:print(json.dumps(offline_plan(),indent=2));return
    if not args.save_receipt:parser.error('--submit requires a new --save-receipt path')
    try:submit(args.save_receipt,skip_prereq=args.skip_prereq)
    except (ValueError,OSError) as e:parser.exit(2,str(e)+'\n')
if __name__=='__main__':main()

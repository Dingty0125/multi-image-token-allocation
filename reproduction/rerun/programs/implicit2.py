"""Inference for the two-chart natural prompt protocol, no labels added to the reader prompt."""
import argparse,os,time,torch,transformers,json
from pathlib import Path
from probe import fingerprint,save_json
from vtc import data,engine,diversity
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from implicit_design import cases,PROMPT
from implicit_run2 import run

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev','test'),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    os.umask(0o077)
    torch.set_num_threads(2)
    blocks=cases(a.cache,a.split,a.limit,a.offset)
    assert blocks and a.limit>=0 and a.offset>=0
    src=[Path(__file__)]+[Path(__file__).with_name(x+'.py') for x in
       ('implicit_run2','implicit_design','chart_vision','query_page','mp_design','one_gallery','cord_pack','bundle_pack',
       'bundle_design','probe','design','cord_design')]+[Path(x.__file__) for x in (engine,data,diversity)]
    cfg=dict(split=a.split,model=a.model,limit=a.limit,offset=a.offset,smoke=a.smoke,blocks=len(blocks),max_answer=24,
          prefix=PROMPT,sources={x.name:fingerprint(x) for x in src},revisions=data.REVISIONS,
          versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name()))
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert cfg==json.loads(f.read_bytes())
    else:save_json(f,cfg)
    print(json.dumps(cfg),flush=True)
    eng=Engine(root_for(a.cache,MODELS[a.model]))
    start=time.perf_counter();done=0
    for i,(name,hw,pair) in enumerate(blocks):
        out=a.out/f'{i:04d}.json'
        if out.exists():
            old=json.loads(out.read_bytes())
            assert old['key']==name and [x['row'] for x in old['questions']]==[v.row for v in pair]
            continue
        t=time.perf_counter()
        raw=run(eng,pair,hw,a.smoke)
        save_json(out,dict(key=name,seconds=time.perf_counter()-t,**raw))
        done+=1
        tm=time.perf_counter()-start
        if done<=3 or done%5==0 or i==len(blocks)-1:
            print(json.dumps(dict(block=i+1,seconds=round(tm,2),remaining=round(tm/done*(len(blocks)-i-1)),
                     peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

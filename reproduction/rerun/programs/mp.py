"""Offline evaluation of native MP-DocVQA questions on complete page sets."""
from pathlib import Path
import json,argparse,os,time
from collections import defaultdict
import torch,transformers
from vtc import engine,data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from mp_design import tasks,H,W
from mp_index import iterate,DB
from mp_run import evaluate

def manifest(a,groups,meta):
    source=[Path(__file__)]+[Path(__file__).with_name(n+'.py') for n in ('mp_public','mp_design','mp_vision','mp_index','mp_run',
        'query_page','one_gallery','cord_pack','cord_design','bundle_pack','bundle_design','probe','design')]
    source.extend(Path(m.__file__) for m in (data,engine))
    return dict(split=a.split,offset=a.offset,limit=a.limit,model=a.model,blocks=len(groups),smoke=a.split=='smoke',
        hw=[H,W],index=fingerprint(meta),sources={p.name:fingerprint(p) for p in source},revisions=data.REVISIONS,
        max_answer=32,versions=dict(torch=torch.__version__,transformers=transformers.__version__,
             cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev','eval','smoke'),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset>=0 and a.limit>=0
    torch.set_num_threads(2);os.umask(0o077)
    path=Path('mp_data/index.json')
    meta=json.loads(path.read_bytes())
    assert meta['dataset']==DB and all(fingerprint(k)==v for k,v in meta['sources'].items())
    groups=tasks(meta['rows'],a.split,a.offset,a.limit)
    assert groups
    cfg=manifest(a,groups,path)
    a.out.mkdir(exist_ok=True)
    if (a.out/'spec.json').exists():assert json.loads((a.out/'spec.json').read_bytes())==cfg
    else:save_json(a.out/'spec.json',cfg)
    print(json.dumps(cfg),flush=True)
    need=defaultdict(dict)
    for i,z in enumerate(groups):
        v=z['row']
        f=a.out/f'{i:04d}.json'
        if f.exists():
            obj=json.loads(f.read_bytes())
            assert obj['key']==z['key'] and obj['qid']==v['qid']
            continue
        need[v['file']][v['index']]=(i,z)
    count=sum(len(t) for t in need.values())
    eng=Engine(root_for(a.cache,MODELS[a.model]))
    done=0;zero=time.perf_counter()
    for row,q,raw in iterate(need=need):
        i,z=need[row['file']][row['index']]
        assert row==z['row']
        t=time.perf_counter()
        result=evaluate(eng,row,q,raw,cfg['smoke'])
        save_json(a.out/f'{i:04d}.json',dict(key=z['key'],seconds=time.perf_counter()-t,**result))
        done+=1
        tm=time.perf_counter()-zero
        if done<=3 or done%4==0 or done==count:
            print(json.dumps(dict(block=done,total=count,seconds=round(tm,2),remaining=round(tm/done*(count-done)),
                    peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    assert done==count
    print('COMPLETE')
if __name__=='__main__':main()

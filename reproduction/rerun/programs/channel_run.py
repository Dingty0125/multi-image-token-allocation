"""Evaluate the nine actions for each question before opening archived continuations."""
from pathlib import Path
import argparse,json,os,time
import numpy as np
import torch
from mp_index import DB
from mp_run import resize
from probe import save_json,fingerprint
from native_pairs2 import read
from window_run import material,links,reader
from window_design import digest,schedule
from channel_design import ACTIONS,COUNTS,RECIPES,FILES,population,align
from channel_pack import run


def batch(part,source,dev,blobs,texts,e,trace):
    out=[]
    trace['displays']=out
    for j,g in enumerate(part['galleries']):
        progress=dict(stage='encode',display=j)
        trace['current']=progress
        images=[resize(blobs[t]) for t in g['pages']]
        queries=[texts[t['qid']] for t in g['items']]
        out.append(run(e,images,queries,dev,progress))
    # Read no prior answer, decision, or mask until both orders have finished.
    prior=read(source)
    assert prior['key']==part['key']
    for v,t in zip(out,prior['galleries'],strict=True):assert align(v,t,dev)
    return dict(key=part['key'],order=digest(part),parent=fingerprint(source),galleries=out)


@torch.inference_mode()
def main():
    process=time.perf_counter()
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev','eval'),required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    args=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    dev=args.smoke
    postfix=('sm' if dev else 'eval')+args.model[0]
    assert args.source=='arw'+postfix and args.out.name=='ch'+postfix
    assert args.split==('dev' if dev else 'eval') and args.offset==0 and args.limit==int(dev)
    base=Path(args.source)
    index=Path('mp_data/index.json')
    info=read(index)
    assert info['dataset']==DB and all(fingerprint(k)==v for k,v in info['sources'].items())
    groups=population(info['rows'],dev)
    parent=read(base/'spec.json')
    assert parent['order']==digest(schedule(info['rows'],'window',dev)[0])
    assert parent['model']==args.model and parent['smoke']==dev and parent['cap']==32
    assert not parent['select'] and parent['treatment']=='window'
    meta=links([args.source],args.model,index)
    assert meta['sources']==parent['sources']
    for name in FILES:
        value=fingerprint(name)
        assert meta['sources'].setdefault(name,value)==value
    inputs=8*len(groups)
    calls=inputs*9
    controls=inputs*12 if dev else 0
    assert calls==(72 if dev else 8568)
    del info
    e=reader(args.model,args.cache)
    assert sorted(e.eos)==parent['eos']
    spec=dict(model=args.model,source=args.source,dataset='mp',treatment='channels',split=args.split,
              smoke=dev,offset=args.offset,limit=args.limit,index=fingerprint(index),order=digest(groups),
              cap=32,eos=sorted(e.eos),backend='math_sdpa_split',versions_numpy=np.__version__,
              per_page=768,controls=controls,actions=list(ACTIONS),counts=list(COUNTS),
              recipes=[list(r) for r in RECIPES],
              blocks=len(groups),inputs=inputs,calls=calls,**meta)
    args.out.mkdir(exist_ok=False)
    cfg=args.out/'spec.json'
    save_json(cfg,spec)
    print('config',fingerprint(cfg),'calls',calls,flush=True)
    todo=[]
    for i,g in enumerate(groups):
        dst=args.out/f'{i:04d}.json'
        assert not dst.exists()
        todo.append((i,g,dst))
    torch.cuda.reset_peak_memory_stats(e.device)
    if todo:
        total_control=0.
        load_start=time.perf_counter()
        blobs,texts=material([g for _,g,_ in todo],[])
        start=time.perf_counter()
        for done,(i,g,dst) in enumerate(todo,1):
            t0=time.perf_counter()
            trace=dict(block=i)
            try:result=batch(g,base/dst.name,dev,blobs,texts,e,trace)
            except Exception as err:
                trace['exception']=type(err).__name__
                save_json(args.out.parent/f'{args.out.name}-{i:04d}-{time.time_ns()}-failure.json',trace)
                raise
            controls_s=sum(v['timing']['control'] for v in result['galleries'])
            total_control+=controls_s
            elapsed_case=time.perf_counter()-t0
            full=elapsed_case-controls_s
            assert full>0
            save_json(dst,dict(**result,seconds=elapsed_case,forward=full,
                               peak_bytes=torch.cuda.max_memory_allocated(e.device)))
            elapsed=time.perf_counter()-start
            print(json.dumps(dict(block=i+1,total=len(groups),seconds=round(elapsed,2),
                        remaining=round(elapsed*(len(todo)-done)/done),
                        peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
        print('WORKLOAD',time.perf_counter()-load_start-total_control,flush=True)
    print('PROCESS',time.perf_counter()-process,flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

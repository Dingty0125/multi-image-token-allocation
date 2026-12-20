"""Read all four candidate masks at fixed and asymmetric page quotas."""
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
from place_design import population,FILES,EPS,N,P,COLUMNS
from place_pack import run,align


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
    assert args.source=='arw'+postfix and args.out.name=='pl'+postfix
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
    for name in FILES:meta['sources'][name]=fingerprint(name)
    inputs=8*len(groups)
    calls=inputs*(len(COLUMNS)+int(dev))
    assert calls==(128 if dev else 14280)
    del info
    e=reader(args.model,args.cache)
    assert sorted(e.eos)==parent['eos']
    spec=dict(model=args.model,source=args.source,dataset='mp',treatment='locations',split=args.split,
              smoke=dev,offset=args.offset,limit=args.limit,index=fingerprint(index),order=digest(groups),
              cap=32,eos=sorted(e.eos),backend='default_sdpa',versions_numpy=np.__version__,
              per_page=N,prototypes=P,epsilon=EPS,columns=list(COLUMNS),
              blocks=len(groups),inputs=inputs,calls=calls,**meta)
    args.out.mkdir(exist_ok=True)
    cfg=args.out/'spec.json'
    if cfg.exists():assert read(cfg)==spec
    else:save_json(cfg,spec)
    print('config',fingerprint(cfg),'calls',calls,flush=True)
    todo=[]
    for i,g in enumerate(groups):
        dst=args.out/f'{i:04d}.json'
        if dst.exists():
            v=read(dst)
            assert v['order']==digest(g) and v['key']==g['key'] and v['parent']==fingerprint(base/dst.name)
        else:todo.append((i,g,dst))
    torch.cuda.reset_peak_memory_stats(e.device)
    if todo:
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
            save_json(dst,dict(**result,seconds=time.perf_counter()-t0))
            elapsed=time.perf_counter()-start
            print(json.dumps(dict(block=i+1,total=len(groups),seconds=round(elapsed,2),
                        remaining=round(elapsed*(len(todo)-done)/done),
                        peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

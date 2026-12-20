"""A clean page cache for selection and reading on fixed two-page displays."""
from pathlib import Path
import argparse,json,os,time
import torch
from mp_index import DB
from mp_run import resize
from probe import save_json,fingerprint
from native_pairs2 import read
from window_run import material,links,reader
from window_design import digest,distinct_requests
from bank_design import parts,paths,FILES
from bank_core import gallery,exchange,clock
from bank_time import timed


def historical(g,out,prior,choose,dev):
    assert out['mask']==prior['mask']['b768']
    assert out['metadata']['visual']==prior.get('visual',prior.get('metadata',{}).get('visual'))
    if choose:
        assert out['metadata']==choose['metadata']
        assert out['aliases']==prior['aliases']==choose['aliases']
    else:
        assert out['metadata']==prior['metadata']
        if not dev:assert out['aliases']==list(range(4))
        assert prior['prefixes']['b768']==out['prefixes'][2] if dev else len(out['prefixes'])==2
    for j,(v,r) in enumerate(zip(out['records'],prior['records'],strict=True)):
        for k in ('question_sha','user_sha','ids_sha','input_sha'):assert v[k]==r[k]
        assert v['pack']=={k:x for k,x in r['pack'].items() if k!='ids'}
        assert v['shapes']['wide']==r['shapes']['b768']
        if dev:
            assert v['answers']['wide']==r['answers']['b768']
            assert v['controls']['wide']==r['controls']['split']['b768']
        if choose:
            q=choose['target'][j]
            for k in ('question_sha','encoded','words','raw'):assert v[k]==q[k]
        else:
            for k in ('encoded','words','raw','user_count'):assert v[k]==r[k]
    return True


def group(e,t,dev,blobs,texts,trace):
    displays=[]
    trace['displays']=displays
    both=t['panel']=='window'
    for j,g in enumerate(t['galleries']):
        progress=dict(stage='prepare',gallery=j)
        trace['current']=progress
        images=[resize(blobs[k]) for k in g['pages']]
        alltext=[texts[r['qid']] for r in g['items']]
        aliases=distinct_requests(g)
        questions=list(dict.fromkeys(alltext))
        assert [questions[i] for i in aliases]==alltext
        assert len(questions)==len(set(aliases))
        displays.append(gallery(e,images,questions,aliases,dev or not both,dev,progress))
    # No decisions, grades or outputs loaded until all displays of this unit have run.
    if both:assert exchange(*displays)
    parents={}
    def prior(k):
        path=Path(k)/f"{t['doc']:04d}.json"
        parents[k]=fingerprint(path)
        s=read(path)
        assert s['key']==t['key']
        return s['galleries']
    old=prior(paths(dev)[0] if both else 'bpeval3')
    selection=[None]*len(old) if both else prior('aodeval3')
    for g,o,a,c in zip(t['galleries'],displays,old,selection,strict=True):
        assert historical(g,o,a,c,dev)
    return dict(order=digest(t),panel=t['panel'],doc=t['doc'],key=t['key'],parents=parents,galleries=displays)


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--model',choices=('3b',),required=True)
    p.add_argument('--split',choices=('dev','eval'),required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--skip-profile',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    dev=args.smoke
    assert args.out.name==('bksm3' if dev else 'bkeval3') and args.source==paths(dev)[0]
    assert args.split==('dev' if dev else 'eval') and args.offset==0 and args.limit==int(dev)
    index=Path('mp_data/index.json')
    info=read(index)
    assert info['dataset']==DB and all(fingerprint(k)==v for k,v in info['sources'].items())
    groups,profile=parts(info['rows'],dev)
    if args.skip_profile:
        assert not dev
        profile=[]
    del info
    meta=links(paths(dev),args.model,index)
    for name in FILES:meta['sources'][name]=fingerprint(name)
    e=reader(args.model,args.cache)
    inputs=8 if dev else 1783
    spec=dict(model=args.model,source=args.source,dataset='mp',treatment='page-bank',split=args.split,
              smoke=dev,offset=0,limit=args.limit,index=fingerprint(index),order=digest(groups),
              cap=32,eos=sorted(e.eos),backend='default_sdpa',per_page=768,retained=384,
              blocks=len(groups),inputs=inputs,calls=24 if dev else 4397,
              timing=digest(profile),sessions=len(profile)*8,**meta)
    args.out.mkdir(exist_ok=True)
    cfg=args.out/'spec.json'
    if cfg.exists():assert read(cfg)==spec
    else:save_json(cfg,spec)
    print('config',fingerprint(cfg),'calls',spec['calls'],'sessions',spec['sessions'],flush=True)
    todo=[]
    for i,g in enumerate(groups):
        dst=args.out/f'{i:04d}.json'
        if dst.exists():
            v=read(dst)
            assert v['order']==digest(g) and v['key']==g['key'] and (v['profile'] is not None)==(i<len(profile))
            for k,f in v['parents'].items():assert fingerprint(Path(k)/f"{g['doc']:04d}.json")==f
        else:todo.append((i,g,dst))
    torch.cuda.reset_peak_memory_stats(e.device)
    if todo:
        extra=[dict(galleries=[g]) for g in profile]
        blobs,texts=material([g for _,g,_ in todo]+extra,[])
        start=clock()
        peak=0
        for done,(i,g,dst) in enumerate(todo,1):
            t0=clock()
            trace=dict(block=i)
            try:
                measurement=timed(e,i,profile[i],blobs,texts,trace) if i<len(profile) else None
                if measurement:peak=max(peak,max(t['peak'] for t in measurement['rows']))
                result=group(e,g,dev,blobs,texts,trace)
            except Exception as err:
                trace['exception']=type(err).__name__
                save_json(args.out.parent/f'{args.out.name}-{i:04d}-{time.time_ns()}-failure.json',trace)
                raise
            peak=max(peak,torch.cuda.max_memory_allocated(e.device))
            save_json(dst,dict(**result,profile=measurement,seconds=clock()-t0))
            elapsed=clock()-start
            print(json.dumps(dict(block=i+1,total=len(groups),seconds=round(elapsed,2),
                        remaining=round(elapsed*(len(todo)-done)/done),peak_MB=round(peak/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

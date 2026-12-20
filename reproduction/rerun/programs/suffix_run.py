"""Tied completions after fixing 123 positions on each grid. No answer references or annotated directions enter generation."""
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory
from polar3 import inputs
from geometric_design import masks,CAP
from mixed_design import PAIRS
from suffix_design import TAGS,WIDTHS,DIRECT,T
from suffix_pack import run


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['mxsm3','mxsm7','mxtrain3','mxtrain7'],required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.limit==int(a.smoke) and a.offset==0 and a.smoke==('sm' in a.source)
    split='dev' if a.smoke else 'train'
    model=a.source[-1]+'b'
    rank='rk'+a.source[2:]
    layout_key='ez'+a.source[2:]
    detector=rank[:-1]+'3'
    parents=list(dict.fromkeys((rank,detector,layout_key,a.source)))
    tasks,stats,index=inventory('.','cord',split)
    if a.smoke:tasks=tasks[:1]
    assert len(tasks)==(1 if a.smoke else 186)
    vers=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    previous={}
    files={}
    for key in parents:
        path=Path(key)/'spec.json'
        obs=load(path)
        assert obs['model']==key[-1]+'b' and obs['smoke']==a.smoke
        assert obs['index']==index and obs['stats']==stats and obs['blocks']==len(tasks)
        assert obs['split']==split and obs['versions']==vers
        if key==a.source:
            assert obs['parents']==previous and obs['retriever']==detector
            assert obs['source']==layout_key and obs['rank']==rank and obs['cap']==CAP
            assert obs['widths']==[96,384] and obs['orders']==list(PAIRS)
            assert obs['backend']=='math' and obs['direct_backend']=='default_sdpa'
        elif key==layout_key:
            assert obs['parents']==previous and obs['retriever']==detector
            assert obs['source']==rank and obs['settings']==masks('cord',False) and obs['cap']==CAP
        else:assert obs['revisions']==data.REVISIONS
        for name,v in obs['sources'].items():
            assert name==Path(name).name
            package=Path(data.__file__).parent if name in ('data.py','diversity.py','engine.py') else Path('.')
            assert fingerprint(package/name)==files.setdefault(name,v)==v
        previous[key]=fingerprint(path)
    for name in ('suffix_run.py','suffix_pack.py','suffix_design.py'):
        files[name]=fingerprint(name)
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(model=model,source=a.source,origin=previous[a.source],retriever=detector,signal=previous[detector],
              rank=rank,layout_key=layout_key,parents=previous,limit=a.limit,offset=0,split=split,dataset='cord',smoke=a.smoke,
              blocks=len(tasks),questions=8*len(tasks),sources=files,versions=vers,
              cap=CAP,orders=list(TAGS),widths=list(WIDTHS),direct=list(DIRECT),prefix=T,eos=sorted(e.eos),
              index=index,stats=stats,backend='math',direct_backend='default_sdpa')
    assert spec['eos']==obs['eos']
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert load(path)==spec
    else:save_json(path,spec)
    print('config',fingerprint(path),'questions',spec['questions'],flush=True)
    images=inputs(tasks,'cord')
    torch.cuda.reset_peak_memory_stats(e.device)
    tic=time.perf_counter()
    done=0
    for i,(uid,pair) in enumerate(tasks):
        path=a.out/f'{i:04d}.json'
        refs={k:fingerprint(Path(k)/path.name) for k in parents}
        if path.exists():
            z=load(path)
            assert z['key']==uid and z['parents']==refs
            continue
        start=time.perf_counter()
        views=load(Path(a.source)/path.name)
        old=load(Path(rank)/path.name)
        assert uid==views['key']==old['key']
        assert views['parents']=={k:v for k,v in refs.items() if k!=a.source}
        assert old['detector']==(None if rank==detector else refs[detector])
        words=[dict(uid=v['uid'],query=v['query']) for v in pair]
        imgs=[images[r['uid']] for r in words]
        enc,qs,info=get_inputs(e,imgs,words,a.smoke,False)
        assert info['uids']==old['uids']==views['uids']
        assert info['value']==old['value']==views['value'] and info['weights']==old['weights']
        for x,y in zip(info['orders'],old['orders'],strict=True):
            assert x['preview']==y['preview'] and x['prompts']==y['prompts']
        controls=load(Path(layout_key)/path.name)
        assert controls['key']==uid and controls['uids']==info['uids']
        galleries=[]
        for j,(step,prior) in enumerate(zip((1,-1),views['galleries'],strict=True)):
            state=dict(block=i,display=j,reader=model)
            try:
                one=run(e,imgs[::step],enc[::step],qs,prior,controls['galleries'][j],a.smoke,state)
            except Exception as err:
                state.update(exception=type(err).__name__,earlier=galleries if a.smoke else [])
                save_json(a.out.parent/f'{a.out.name}-{i:04d}-{j}-{time.time_ns()}-failure.json',state)
                raise
            galleries.append(one)
        save_json(path,dict(key=uid,parents=refs,uids=info['uids'],value=info['value'],galleries=galleries,
                            seconds=time.perf_counter()-start))
        done+=1
        elapsed=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=len(tasks),seconds=round(elapsed,2),
              remaining=round(elapsed/done*(len(tasks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

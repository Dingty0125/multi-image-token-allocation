"""One development pair only. Repeat all 7B defaults and add two full math controls."""
from pathlib import Path
import argparse,json,os,time
import torch,transformers
import numpy as np
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory
from polar3 import inputs
from geometric_design import masks,CAP
from mixed_design import PAIRS
from ri_design import BAL,WIDTHS,EPS,PROTOTYPES,menu
from ri_dual_pack import run
from ri_controls import EXTRA,INITIAL,DSET,LABEL,preflight,digest
from ri_diagnosis import check
from ri_pack import query_features
from ri_design import design,priority
from encoding_run import joint
from one_gallery import One
from polar_design3 import layout


def diagnostic(e,imgs,enc,qs,views,versions):
    # On a clean reproduction, replay the same first-vector probes in memory.
    # On the experiment machine, authenticate the original diagnostic.
    ref=Path('ridiag7.json')
    if ref.exists():
        assert fingerprint(ref)==DSET
        return load(ref)
    records=[]
    for f,step in enumerate((1,-1)):
        pics=imgs[::step];val=enc[::step]
        gallery=views['galleries'][f]
        _,z,meta=joint(e,pics,qs[0][1],val,True)
        assert meta==gallery['meta']
        sal=[r[1].tolist() for r in val]
        for j,q in qs:
            b=One(e,z,*layout('cord'),q,pics,True)
            assert b.checks==gallery['answers'][j]['pack']
            scores=priority(z.float().contiguous().cpu().numpy(),query_features(e,b))
            for cfg,base in zip(design(sal,scores['scores']),gallery['configs'],strict=True):
                records.append(dict(f=f,j=j,**check(e,b,cfg,base)))
    return dict(spec=INITIAL,versions=versions,program=fingerprint('ri_diagnosis.py'),records=records)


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
    assert a.smoke and a.source=='mxsm7' and a.limit==1 and a.offset==0
    assert a.out.name=='rism7' and not a.out.exists()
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
            assert obs['widths']==list(WIDTHS) and obs['orders']==list(PAIRS)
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
    for name in ('ri_run.py','ri_pack.py','ri_design.py'):
        files[name]=fingerprint(name)
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(model=model,source=a.source,origin=previous[a.source],retriever=detector,signal=previous[detector],
              rank=rank,layout_key=layout_key,parents=previous,limit=a.limit,offset=0,split=split,dataset='cord',smoke=a.smoke,
              blocks=len(tasks),questions=16*len(tasks),sources=files,versions=vers,numpy=np.__version__,
              eps=EPS,prototypes=PROTOTYPES,menus=[list(menu(k)) for k in WIDTHS],
              cap=CAP,orders=list(BAL),widths=list(WIDTHS),eos=sorted(e.eos),
              index=index,stats=stats,backend='math',direct_backend='default_sdpa')
    assert spec['eos']==obs['eos']
    assert digest(spec)==INITIAL
    for name in EXTRA:
        assert name not in files
        files[name]=fingerprint(name)
    spec.update(base_spec=INITIAL,diagnostic=DSET,development_control=LABEL)
    a.out.mkdir(exist_ok=False)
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
        probe=diagnostic(e,imgs,enc,qs,views,vers)
        signed=preflight(spec,probe)
        galleries=[]
        for j,(step,prior) in enumerate(zip((1,-1),views['galleries'],strict=True)):
            state=dict(block=i,display=j,reader=model)
            try:
                one=run(e,imgs[::step],enc[::step],qs,prior,a.smoke,state,signed)
            except Exception as err:
                state.update(exception=type(err).__name__,earlier=galleries)
                save_json(a.out.parent/f'{a.out.name}-{i:04d}-{j}-{time.time_ns()}-failure.json',state)
                raise
            galleries.append(one)
        save_json(path,dict(key=uid,diagnostic=probe,parents=refs,uids=info['uids'],value=info['value'],galleries=galleries,
                            seconds=time.perf_counter()-start))
        done+=1
        elapsed=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=len(tasks),seconds=round(elapsed,2),
              remaining=round(elapsed/done*(len(tasks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()


"""Read each set of masks with each frozen checkpoint."""
from pathlib import Path
import torch,transformers,time,json,re,os,argparse
from probe import save_json,fingerprint
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from crossed_pack2 import run
from crossed_design import RANK,GRID,LABELS
from polar3 import inputs
from polar_design3 import inventory
def get(f):return json.loads(f.read_bytes())
def m_equal(a,b):
    return all(a[k]==b[k] for k in ('split','source','smoke','limit','blocks','offset','versions','revisions','index','stats','sources'))

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert re.fullmatch(r'p[hc](dev|eval)[37]',a.source) and min(a.offset,a.limit)>=0
    par=Path(a.source);parent=get(par/'spec.json')
    model=parent['model'];split=parent['split']
    assert not parent['smoke'] and parent['revisions']==data.REVISIONS
    if a.smoke:assert a.limit==1 and split=='dev'
    assert split==('dev' if a.smoke else 'eval') and a.offset==0 and a.limit==int(a.smoke)
    paths={m:Path(a.source[:-1]+m[0]) for m in RANK}
    relay=Path('r'+a.source[1]+('sm' if a.smoke else 'eval')+model[0])
    rel=get(relay/'spec.json')
    assert rel['model']==model and rel['source']==a.source and rel['smoke']==a.smoke
    assert rel['origin']==fingerprint(par/'spec.json')
    for k,v in paths.items():
        meta=get(v/'spec.json')
        assert meta['model']==k and m_equal(meta,parent)
    for nm,h in (parent['sources']|rel['sources']).items():
        assert re.fullmatch('[a-z0-9_]+[.]py',nm)
        r=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/nm)==h
    src=parent['source']
    groups,stats,hashes=inventory('.',src,split)
    assert parent['stats']==stats and parent['index']==hashes
    groups=groups[parent['offset']:]
    if parent['limit']:groups=groups[:parent['limit']]
    assert len(groups)==parent['blocks']
    cohort=groups[a.offset:]
    if a.limit:cohort=cohort[:a.limit]
    assert cohort
    ver=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert all(parent['versions'][k]==v for k,v in ver.items())
    sources=['crossed2','crossed_pack2','crossed_design','relay_design','mass_design','retained_bank',
             'coverage_reader','coverage_design','polar3','polar_design3','chart_vision','one_gallery']
    spec=dict(split=split,model=model,source=a.source,origin=fingerprint(par/'spec.json'),
              dataset=src,smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(cohort),shared=True,
              grid=GRID,labels=LABELS,origins={k:fingerprint(v/'spec.json') for k,v in paths.items()},
              hint=relay.name,hint_sha=fingerprint(relay/'spec.json'),limit_answer=24,backend='math',versions=ver,
              sources={s+'.py':fingerprint(Path(s+'.py')) for s in sources})
    a.out.mkdir(exist_ok=True);f=a.out/'spec.json'
    if f.exists():assert get(f)==json.loads(json.dumps(spec))
    else:save_json(f,spec)
    print(json.dumps(spec),flush=True)
    imgs=inputs(cohort,src)
    eng=Engine(root_for(a.cache,MODELS[model]))
    start=time.perf_counter();done=0
    for i,(uid,v) in enumerate(cohort):
        base=par/f'{i+a.offset:04d}.json'
        h=fingerprint(base);old=get(base)
        assert uid==old['key']
        path=a.out/f'{i:04d}.json'
        if path.exists():
            saved=get(path)
            assert saved['key']==uid and saved['parent']==h
            continue
        t=time.perf_counter()
        def conflict(x):
            where=a.out/f'mismatch_{i:04d}.json'
            if not where.exists():save_json(where,dict(key=uid,detail=x))
        payload=([imgs[r['uid']] for r in v],v)
        others={k:v/base.name for k,v in paths.items()}
        parents={k:get(v) for k,v in others.items()}
        refs=relay/base.name;hints=get(refs)
        assert hints['key']==uid and hints['parent']==h and all(w['key']==uid for w in parents.values())
        x=run(eng,src,payload,parents,hints,model,a.smoke,conflict)
        x.update(saliency={k:fingerprint(v) for k,v in others.items()},relay=fingerprint(refs))
        save_json(path,dict(key=uid,parent=h,seconds=time.perf_counter()-t,**x))
        elapsed=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(cohort),seconds=round(elapsed,2),
            remaining=round(elapsed/done*(len(cohort)-1-i)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

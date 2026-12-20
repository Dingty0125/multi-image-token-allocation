"""Private, offline data collection. Every ordinal and dose is read regardless of the actual retrieval."""
from pathlib import Path
import torch,transformers,json,time,re,os,argparse
from probe import fingerprint,save_json
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from polar3 import inputs
from polar_design3 import inventory
from wording_pack import run
from wording_design import recipe,TYPES,DOSE
def get(f):return json.loads(f.read_bytes())

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--source',required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    torch.set_num_threads(2);os.umask(0o077)
    assert a.offset==0 and a.limit==int(a.smoke)
    assert re.fullmatch('p[hc](dev|eval)[37]',a.source)
    root=Path(a.source);primary=Path(a.source[:-1]+'3')
    ref=get(root/'spec.json');alt=get(primary/'spec.json')
    assert not ref['smoke'] and not ref['offset'] and not ref['limit']
    assert ref['model']==a.source[-1]+'b' and alt['model']=='3b'
    assert all(ref[k]==alt[k] for k in ('split','source','blocks','index','revisions','offset','limit','smoke','sources','stats','versions'))
    assert data.REVISIONS==ref['revisions']
    split=ref['split'];src=ref['source']
    if a.smoke:assert split=='dev'
    for nm,h in ref['sources'].items():
        assert re.fullmatch('[a-z_0-9]+[.]py',nm)
        f=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(f/nm)==h
    groups,stats,hashes=inventory('.',src,split)
    assert stats==ref['stats'] and hashes==ref['index'] and ref['blocks']==len(groups)
    if a.smoke:groups=groups[:1]
    model=ref['model'];n=len(groups)
    ver=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert all(ref['versions'][k]==v for k,v in ver.items())
    files=('wording_run','wording_design','wording_pack','relay_design','retained_bank','coverage_reader','one_gallery',
           'polar3','polar_design3','chart_vision','bundle_pack','cord_pack','probe')
    cfg=dict(source=a.source,retriever=primary.name,model=model,dataset=src,smoke=a.smoke,offset=a.offset,limit=a.limit,
        split=split,blocks=n,backend='math',visual=288,terms=TYPES,ratios=DOSE,recipe=recipe(),versions=ver,
        origin=fingerprint(root/'spec.json'),signal=fingerprint(primary/'spec.json'),max_answer=24,
        sources={s+'.py':fingerprint(s+'.py') for s in files})
    print(json.dumps(cfg),flush=True)
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert get(f)==json.loads(json.dumps(cfg))
    else:save_json(f,cfg)
    imgs=inputs(groups,src)
    e=Engine(root_for(a.cache,MODELS[model]))
    tic=time.perf_counter();done=0
    for i,(uid,items) in enumerate(groups):
        name=f'{i:04d}.json'
        path=a.out/name
        a1,a2=get(root/name),get(primary/name)
        x,y=fingerprint(root/name),fingerprint(primary/name)
        assert uid==a1['key']==a2['key']
        if path.exists():
            v=get(path);assert v['key']==uid and v['parent']==x and v['first']==y
            continue
        def conflict(data):
            z=a.out/('mismatch_'+name)
            if not z.exists():save_json(z,dict(key=uid,detail=data))
        begin=time.perf_counter()
        v=run(e,src,([imgs[r['uid']] for r in items],items),a1,a2,a.smoke,conflict)
        save_json(path,dict(key=uid,parent=x,first=y,seconds=time.perf_counter()-begin,**v))
        done+=1;dt=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=n,seconds=round(dt,2),remaining=round(dt/done*(n-i-1)),
             peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

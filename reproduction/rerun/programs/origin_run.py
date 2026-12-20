"""Cross display order with donor orders of three probe decisions."""
from pathlib import Path
import torch,transformers,time,json,re,os,argparse
from probe import save_json,fingerprint
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from implicit_design import cases
from origin_pack import collect
from origin_design import SETTINGS,AXES

def get(f):return json.loads(f.read_bytes())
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
    assert re.fullmatch('imp(dev|test)[37]',a.source) and min(a.limit,a.offset)>=0
    par=Path(a.source);parent=get(par/'spec.json')
    model=parent['model'];split=parent['split']
    assert not parent['smoke'] and parent['revisions']==data.REVISIONS
    assert a.limit==int(a.smoke) and a.offset==0 and split==('dev' if a.smoke else 'test')
    prev=Path('ob'+('sm' if a.smoke else 'test')+model[0])
    hist=get(prev/'spec.json')
    assert hist['model']==model and hist['source']==a.source and hist['origin']==fingerprint(par/'spec.json')
    assert hist['smoke']==a.smoke and hist['split']==split and hist['offset']==0 and hist['limit']==a.limit
    assert all(fingerprint(k)==v for k,v in hist['sources'].items())
    for nm,h in parent['sources'].items():
        assert re.fullmatch('[a-z0-9_]+[.]py',nm)
        r=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/nm)==h
    groups=cases(a.cache,split,parent['limit'],parent['offset'])
    assert len(groups)==parent['blocks']
    cohort=groups[a.offset:]
    if a.limit:cohort=cohort[:a.limit]
    assert cohort
    ver=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert parent['versions']==ver
    names=['origin_run','origin_pack','origin_design','observed_pack','observed_design','retained_bank','coverage_reader',
           'chart_vision','cord_pack','one_gallery','bundle_pack','implicit_design','probe']
    spec=dict(split=split,source=a.source,model=model,dataset='charts',origin=fingerprint(par/'spec.json'),
              smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(cohort),axes=AXES,settings=SETTINGS,
              previous=str(prev),previous_sha=fingerprint(prev/'spec.json'),
              versions=ver,backend='math',max_answer=24,sources={v+'.py':fingerprint(v+'.py') for v in names})
    a.out.mkdir(exist_ok=True);f=a.out/'spec.json'
    if f.exists():assert get(f)==json.loads(json.dumps(spec))
    else:save_json(f,spec)
    print(json.dumps(spec),flush=True)
    eng=Engine(root_for(a.cache,MODELS[model]))
    start=time.perf_counter();done=0
    for i,(uid,hw,pair) in enumerate(cohort):
        base=par/f'{i+a.offset:04d}.json';old=get(base)
        assert uid==old['key'] and list(hw)==old['hw']
        h=fingerprint(base);dst=a.out/f'{i:04d}.json'
        oldpath=prev/f'{i:04d}.json';prior=get(oldpath);hash0=fingerprint(oldpath)
        assert prior['key']==uid and prior['parent']==h
        if dst.exists():
            saved=get(dst)
            assert saved['key']==uid and saved['parent']==h and saved['prior']==hash0
            continue
        t=time.perf_counter()
        def fail(x):
            where=a.out/f'mismatch_{i:04d}.json'
            if not where.exists():save_json(where,dict(key=uid,detail=x))
        x=collect(eng,hw,pair,old,prior,a.smoke,fail)
        save_json(dst,dict(key=uid,parent=h,prior=hash0,seconds=time.perf_counter()-t,**x))
        elapsed=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(cohort),seconds=round(elapsed,2),
            remaining=round(elapsed/done*(len(cohort)-1-i)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

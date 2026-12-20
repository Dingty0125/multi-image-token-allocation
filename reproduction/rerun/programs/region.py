"""Compare interchangeable saliency and annotated region features on the same receipt."""
from pathlib import Path
import torch,transformers,time,json,re,os,argparse
from probe import save_json,fingerprint
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from region_pack import run
from region_design import MODES,WIDTHS,WEIGHTS
from receipt_locations import locations
from polar3 import inputs
from polar_design3 import inventory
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
    assert re.fullmatch(r'pc(dev|eval)[37]',a.source) and min(a.offset,a.limit)>=0
    par=Path(a.source);parent=get(par/'spec.json')
    model=parent['model'];split=parent['split']
    assert not parent['smoke'] and parent['revisions']==data.REVISIONS
    if a.smoke:assert a.limit==1 and split=='dev'
    for nm,h in parent['sources'].items():
        assert re.fullmatch('[a-z0-9_]+[.]py',nm)
        r=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/nm)==h
    src=parent['source'];assert src=='cord' and split==('dev' if a.smoke else 'eval')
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
    sources=['region','region_pack','region_design','receipt_locations','retained_bank','cord_public','cord_index','cord',
             'coverage_reader','coverage_design','polar3','polar_design3','chart_vision','one_gallery']
    spec=dict(split=split,model=model,source=a.source,origin=fingerprint(par/'spec.json'),
              dataset=src,smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(cohort),shared=True,
              modes=MODES,widths=WIDTHS,weights=WEIGHTS,oracle=True,limit_answer=24,backend='math',versions=ver,
              sources={s+'.py':fingerprint(Path(s+'.py')) for s in sources})
    a.out.mkdir(exist_ok=True);f=a.out/'spec.json'
    if f.exists():assert get(f)==json.loads(json.dumps(spec))
    else:save_json(f,spec)
    print(json.dumps(spec),flush=True)
    imgs=inputs(cohort,src);loc=locations(cohort)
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
        payload=([imgs[r['uid']] for r in v],v,[loc[r['uid']] for r in v])
        x=run(eng,src,payload,old,a.smoke,conflict)
        save_json(path,dict(key=uid,parent=h,seconds=time.perf_counter()-t,**x))
        elapsed=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(cohort),seconds=round(elapsed,2),
            remaining=round(elapsed/done*(len(cohort)-1-i)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()



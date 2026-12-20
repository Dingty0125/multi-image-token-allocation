"""Replay corrected per-key shapes on the same retained observations."""
from pathlib import Path
import torch,transformers,time,json,re,os,argparse
from probe import save_json,fingerprint
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from implicit_design import cases
from correction_pack import collect
from correction_design import LABELS
from polar3 import inputs
from polar_design3 import inventory,layout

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
    assert re.fullmatch('(imp(dev|test)|p[hc](dev|eval))[37]',a.source) and min(a.limit,a.offset)>=0
    par=Path(a.source);parent=get(par/'spec.json')
    model=parent['model'];split=parent['split']
    assert not parent['smoke'] and parent['revisions']==data.REVISIONS
    chart=a.source.startswith('imp')
    assert a.limit==int(a.smoke) and a.offset==0 and split==('dev' if a.smoke else 'test' if chart else 'eval')
    src='charts' if chart else parent['source']
    stem='ob'+('sm' if a.smoke else 'test') if chart else 'm'+a.source[1]+('ck' if a.smoke else 'eval')
    prev=Path(stem+model[0])
    hist=get(prev/'spec.json')
    assert hist['model']==model and hist['source']==a.source and hist['origin']==fingerprint(par/'spec.json')
    assert hist['smoke']==a.smoke and hist['split']==split and hist['offset']==0 and hist['limit']==a.limit
    for nm,h in (parent['sources']|hist['sources']).items():
        assert re.fullmatch('[a-z0-9_]+[.]py',nm)
        r=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/nm)==h
    if chart:groups=cases(a.cache,split,parent['limit'],parent['offset'])
    else:
        raw,stats,index=inventory('.',src,split)
        assert parent['stats']==stats and parent['index']==index and parent['offset']==0
        groups=[(k,layout(src),rows) for k,rows in raw]
    assert len(groups)==parent['blocks']
    cohort=groups[a.offset:]
    if a.limit:cohort=cohort[:a.limit]
    assert cohort
    ver=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert all(parent['versions'][k]==v for k,v in ver.items())
    if not chart:data_map=inputs([(k,row) for k,_,row in cohort],src)
    names=['correction_run','correction_pack','correction_reader','correction_design','polar3',
           'polar_design3','mass_design','observed_pack','observed_design','retained_bank','coverage_reader',
           'chart_vision','cord_pack','one_gallery','bundle_pack','implicit_design','probe']
    spec=dict(split=split,source=a.source,model=model,dataset=src,origin=fingerprint(par/'spec.json'),
              smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(cohort),labels=LABELS,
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
        imgs=None if chart else [data_map[v['uid']] for v in pair]
        x=collect(eng,src,hw,pair,imgs,old,prior,a.smoke,fail)
        save_json(dst,dict(key=uid,parent=h,prior=hash0,seconds=time.perf_counter()-t,**x))
        elapsed=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(cohort),seconds=round(elapsed,2),
            remaining=round(elapsed/done*(len(cohort)-1-i)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

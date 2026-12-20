"""Paired support and mass on original questions. CPU audit reconstructs all references independently."""
import argparse,json,os,re,time
from collections import defaultdict
from pathlib import Path
import torch,transformers
from vtc import engine,data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from implicit_design import cases
from natural_pack2 import chart,native
from mp_design import tasks
from mp_index import iterate,DB

def read(p):return json.loads(p.read_bytes())
def source(parent,doc,cache):
    if doc:
        meta=Path('mp_data/index.json')
        assert fingerprint(meta)==parent['index']
        idx=read(meta)
        assert idx['dataset']==DB and all(fingerprint(k)==v for k,v in idx['sources'].items())
        return [(row['key'],row['row']) for row in tasks(idx['rows'],parent['split'],parent['offset'],parent['limit'])]
    return [(key,(hw,pair)) for key,hw,pair in cases(cache,parent['split'],parent['limit'],parent['offset'])]

def get_data(doc,need):
    if not doc:
        yield from need
        return
    mapping=defaultdict(dict)
    for i,row in need:
        mapping[row['file']][row['index']]=i,row
    for row,q,raw in iterate(need=mapping):
        i,original=mapping[row['file']][row['index']]
        assert row==original
        yield i,(row,q,raw)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--treatment',choices=('mass','share'),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    os.umask(0o077);torch.set_num_threads(2)
    assert re.fullmatch(r'(imp|mp)[a-z0-9_]+',a.source) and min(a.offset,a.limit)>=0
    doc=a.source.startswith('mp')
    par=Path(a.source);origin=par/'spec.json'
    parent=read(origin)
    assert ('mp.py' if doc else 'implicit2.py') in parent['sources']
    assert parent['revisions']==data.REVISIONS and not parent['smoke']
    assert parent['max_answer']==(32 if doc else 24)
    if a.smoke:assert parent['split']=='dev' and a.limit==1
    for name,h in parent['sources'].items():
        assert re.fullmatch('[a-z_0-9]+[.]py',name)
        r=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/name)==h
    names=('natural2','natural_pack2','natural_mass','natural_design','natural_share2','mass_design','share_check',
           'mp_vision','mp_run','mp_design','mp_index','mp_public','chart_vision','implicit_design')
    files={k+'.py':fingerprint(Path(k+'.py')) for k in names}
    all_rows=source(parent,doc,a.cache)
    assert len(all_rows)==parent['blocks']
    blocks=all_rows[a.offset:]
    if a.limit:blocks=blocks[:a.limit]
    assert blocks
    spec=dict(split=parent['split'],model=parent['model'],source=a.source,dataset='mp' if doc else 'charts',
        treatment=a.treatment,offset=a.offset,limit=a.limit,smoke=a.smoke,origin=fingerprint(origin),blocks=len(blocks),
        limit_answer=parent['max_answer'],sources=files,backend='math',versions=dict(torch=torch.__version__,
        transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    assert spec['versions']==parent['versions']
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert read(f)==spec
    else:save_json(f,spec)
    print(json.dumps(spec),flush=True)
    todo=[]
    for i,(key,v) in enumerate(blocks):
        out=a.out/f'{i:04d}.json'
        if out.exists():
            old=read(out)
            assert old['key']==key and old['parent']==fingerprint(par/f'{i+a.offset:04d}.json')
        else:todo.append((i,v))
    eng=Engine(root_for(a.cache,MODELS[spec['model']]))
    handler=native if doc else chart
    seen=set();start=time.perf_counter()
    for i,payload in get_data(doc,todo):
        assert i not in seen
        key=blocks[i][0]
        path=par/f'{i+a.offset:04d}.json'
        old=read(path)
        assert old['key']==key
        def conflict(x):
            err=a.out/f'mismatch_{i:04d}.json'
            if not err.exists():save_json(err,dict(detail=x,case=key))
        tic=time.perf_counter()
        row=handler(eng,payload,old,a.treatment,a.smoke,conflict)
        save_json(a.out/f'{i:04d}.json',dict(key=key,parent=fingerprint(path),seconds=time.perf_counter()-tic,**row))
        seen.add(i)
        n=len(seen);spent=time.perf_counter()-start
        if n<=3 or n%5==0 or n==len(todo):
            print(json.dumps(dict(block=n,total=len(todo),seconds=round(spent,2),remaining=round(spent/n*(len(todo)-n)),
                        peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    assert seen=={i for i,r in todo}
    print('COMPLETE',flush=True)
if __name__=='__main__':main()


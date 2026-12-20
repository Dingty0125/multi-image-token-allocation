"""Measure a fixed trace without a batch of independent responses."""
from pathlib import Path
import time,os,re,argparse,torch,json,transformers
from vtc import data
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import fingerprint,save_json
from cost_pack2 import run
from cost_design import COLD,CONTROL,COUNTS,REPEATS
from polar3 import inputs
from polar_design3 import inventory
from natural2 import get_data,source,read
def load(ident,parent,cache):
    if ident[0]=='p':
        src=parent['source']
        pairs,stats,index=inventory('.',src,'dev')
        assert stats==parent['stats'] and index==parent['index']
        return src,pairs
    doc=ident.startswith('mp')
    return ('mp' if doc else 'charts'),source(parent,doc,cache)
def select(src,groups):
    if src in ('cord','photo'):
        images=inputs(groups,src)
        for i,(_,pair) in enumerate(groups):
            yield i,([images[u['uid']] for u in pair],pair)
    else:yield from get_data(src=='mp',[(i,z) for i,(key,z) in enumerate(groups)])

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
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    os.umask(0o077);torch.set_num_threads(2)
    assert re.fullmatch(r'(imp|mp|ph|pc)dev[37]',a.source)
    assert a.offset==0 and a.limit==int(a.smoke)
    par=Path(a.source);parent=read(par/'spec.json')
    assert parent['revisions']==data.REVISIONS and not parent['smoke'] and parent['split']=='dev' and parent['offset']==0
    for name,h in parent['sources'].items():
        assert re.fullmatch('[a-z_0-9]+[.]py',name)
        root=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(root/name)==h
    names=('cost_run2','cost_pack2','cost_design','cost_reader','coverage_reader','natural2','natural_mass',
           'natural_design','mass_design','observed_pack','mp_vision','mp_run','mp_design','mp_index','mp_public',
           'polar3','polar_design3','query_page','one_gallery','cord_pack','chart_vision','implicit_design','probe')
    src,allrows=load(a.source,parent,a.cache)
    assert len(allrows)==parent['blocks']>=COUNTS[src]
    chosen=allrows[:1 if a.smoke else COUNTS[src]]
    ver=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert all(parent['versions'][k]==v for k,v in ver.items())
    spec=dict(split='dev',source=a.source,model=parent['model'],dataset=src,origin=fingerprint(par/'spec.json'),
            offset=a.offset,limit=a.limit,smoke=a.smoke,blocks=len(chosen),profile=True,trace=4,
            modes=COLD,controlled=CONTROL,repeats=REPEATS,backend='math',versions=ver,
            sources={name+'.py':fingerprint(name+'.py') for name in names})
    a.out.mkdir(exist_ok=True);f=a.out/'spec.json'
    assert not f.exists()
    save_json(f,spec);print(json.dumps(spec),flush=True)
    eng=Engine(root_for(a.cache,MODELS[spec['model']]))
    # Materialize the source images and warm up on the first fixed example even if document files are not in index order.
    ready=dict(select(src,chosen));assert len(ready)==len(chosen)
    begin=time.perf_counter()
    for i,(uid,_) in enumerate(chosen):
        start=time.perf_counter()
        filename=f'{i:04d}.json';old=read(par/filename);assert old['key']==uid
        item=run(eng,src,ready.pop(i),old,i,a.smoke)
        save_json(a.out/filename,dict(key=uid,parent=fingerprint(par/filename),seconds=time.perf_counter()-start,**item))
        elapsed=time.perf_counter()-begin
        print(json.dumps(dict(block=i+1,total=len(chosen),seconds=round(elapsed,2),
            remaining=round(elapsed/(i+1)*(len(chosen)-i-1)))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

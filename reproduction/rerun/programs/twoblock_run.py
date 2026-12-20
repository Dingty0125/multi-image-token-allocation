"""A new question on two native pages or paired charts, both orderings, without annotations in the reader."""
import time,torch,transformers,json,os,argparse,re
from pathlib import Path
from vtc import data
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import fingerprint,save_json
from twoblock_pack import documents,charts
from presentation_design import FLAGS
from twoblock_design import POL,STOP,LABELS
from native_pairs2 import load_docs
from native_pairs_design import selection,subset
from implicit_design import cases
from mp_index import DB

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
    assert re.fullmatch('(imp(dev|test)|mpp(sm|eval))[37]',a.source)
    doc=a.source.startswith('mpp')
    source=Path(a.source);f=source/'spec.json';parent=get(f)
    model=parent['model'];split=parent['split']
    assert a.offset==0 and a.limit==int(a.smoke)
    assert parent['offset']==0 and parent['smoke']==(a.smoke and doc)
    assert model==a.source[-1]+'b' and parent['revisions']==data.REVISIONS
    assert split==('dev' if a.smoke else 'eval' if doc else 'test')
    for nm,h in parent['sources'].items():
        assert re.fullmatch('[a-z_0-9]+[.]py',nm)
        root=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(root/nm)==h
    if doc:
        x=Path('mp_data/index.json')
        ix=get(x)
        assert fingerprint(x)==parent['index'] and ix['dataset']==DB
        assert all(fingerprint(k)==v for k,v in ix['sources'].items())
        groups=selection(ix['rows'],a.smoke,0,a.limit)
    else:groups=cases(a.cache,split,parent['limit'],0)
    assert len(groups)==parent['blocks']
    if a.smoke:groups=groups[:1]
    n=len(groups);nq=len(subset(groups)) if doc else n*2
    ver=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert parent['versions']==ver
    files=['twoblock_run','twoblock_design','twoblock_pack','twoblock_core',
           'presentation_design','presentation_pack','observed_design','observed_pack',
           'retained_bank','coverage_reader','chart_vision','native_pairs2','native_pairs_design',
           'native_pairs_pack','mp_index','mp_run','mp_design','mp_public','implicit_design',
           'cord_pack','one_gallery','bundle_pack','probe']
    cfg=dict(split=split,source=a.source,model=model,dataset='mp-pairs' if doc else 'charts',offset=a.offset,limit=a.limit,
            smoke=a.smoke,blocks=n,questions=nq,origin=fingerprint(f),backend='two-block-cut',max_answer=32 if doc else 24,
            labels=POL,stop=STOP,rankings=LABELS,flags=FLAGS,versions=ver,sources={nm+'.py':fingerprint(nm+'.py') for nm in files})
    a.out.mkdir(exist_ok=True);dest=a.out/'spec.json'
    if dest.exists():assert get(dest)==json.loads(json.dumps(cfg))
    else:save_json(dest,cfg)
    print(json.dumps(cfg),flush=True)
    if doc:images,bodies=load_docs(groups)
    engine=Engine(root_for(a.cache,MODELS[model]))
    start=time.perf_counter();done=0;completed=0
    for i,group in enumerate(groups):
        name=f'{i:04d}.json'
        prior=get(source/name);hash0=fingerprint(source/name)
        uid=group['key'] if doc else group[0];assert uid==prior['key']
        path=a.out/name
        steps=len(subset([group])) if doc else 2
        if path.exists():
            rec=get(path)
            assert rec['parent']==hash0 and rec['key']==uid
            completed+=steps;continue
        t=time.perf_counter()
        def fail(x):
            mismatch=a.out/('mismatch_'+name)
            if not mismatch.exists():save_json(mismatch,dict(key=uid,detail=x))
        views=[]
        if doc:
            for g,v in zip(group['galleries'],prior['galleries'],strict=True):
                assert g['pages']==v['pages']
                imgs=[images[p] for p in g['pages']]
                queries=[(r['qid'],bodies[r['qid']]) for r in g['items']]
                views.append(documents(engine,imgs,queries,v,a.smoke,fail))
        else:
            _,hw,pair=group
            assert list(hw)==prior['hw']
            views.append(charts(engine,pair,hw,prior,a.smoke,fail))
        assert sum(map(len,views))==steps
        save_json(path,dict(key=uid,parent=hash0,galleries=views,seconds=time.perf_counter()-t))
        done+=steps;completed+=steps;elapsed=time.perf_counter()-start
        print(json.dumps(dict(block=i+1,questions=completed,total=nq,seconds=round(elapsed,2),
            remaining=round(elapsed/done*(nq-completed)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert completed==nq
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

"""Apply the archived detector with a fixed geometric ordering on two readers."""
from pathlib import Path
import torch,transformers,time,json,re,os,argparse
from probe import save_json,fingerprint
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from alt_pack5 import trial
from mass_design import AXES,ACTIVE
from spatial_priority import choose
from polar3 import inputs
from polar_design3 import inventory
def get(f):return json.loads(f.read_bytes())

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--model',required=True,choices=('3b','smol2'))
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert re.fullmatch(r'p[ch](dev|eval)3',a.source) and min(a.offset,a.limit)>=0
    par=Path(a.source);parent=get(par/'spec.json')
    model=a.model;split=parent['split']
    assert parent['model']=='3b' and parent['offset']==parent['limit']==0
    assert a.offset==0 and a.limit==int(a.smoke)
    smol=model=='smol2'
    assert not parent['smoke'] and parent['revisions']==data.REVISIONS
    if a.smoke:assert a.limit==1 and split=='dev'
    for nm,h in parent['sources'].items():
        assert re.fullmatch('[a-z0-9_]+[.]py',nm)
        r=Path(data.__file__).parent if nm in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(r/nm)==h
    src=parent['source'];assert src in ('photo','cord') and split==('dev' if a.smoke else 'eval')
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
    sources=['alternative5','alt_pack5','ordinary_proof3','alt_reader','spatial_priority','natural_mass','natural_design','mass_design',
        'relay_design','polar3','polar_design3','chart_vision','one_gallery','bundle_pack','cord_pack','probe']
    extra={}
    if smol:
        from smol_engine import Smol
        from smol_inputs import REPO,REV
        sources+=['smol_inputs','smol_engine','alt_smol']
        extra.update(manifest=fingerprint('SmolVLM2.json'),longest_edge=768,repo=REPO,revision=REV)
    spec=dict(split=split,model=model,source=a.source,origin=fingerprint(par/'spec.json'),
              dataset=src,smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(cohort),selector='3b',
              modes=ACTIVE,grid=AXES,limit_answer=24,backend='math',versions=ver,**extra,
              sources={s+'.py':fingerprint(Path(s+'.py')) for s in sources})
    a.out.mkdir(exist_ok=True);f=a.out/'spec.json'
    if f.exists():assert get(f)==json.loads(json.dumps(spec))
    else:save_json(f,spec)
    print(json.dumps(spec),flush=True)
    imgs=inputs(cohort,src)
    eng=Smol() if smol else Engine(root_for(a.cache,MODELS[model]))
    if smol:eng.image_id=eng.net.config.image_token_id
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
        assert old['uids']==[r['uid'] for r in v]
        x=trial(eng,src,v,[imgs[r['uid']] for r in v],smol,old,a.smoke,conflict)
        save_json(path,dict(key=uid,parent=h,seconds=time.perf_counter()-t,**x))
        elapsed=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(cohort),seconds=round(elapsed,2),
            remaining=round(elapsed/done*(len(cohort)-1-i)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

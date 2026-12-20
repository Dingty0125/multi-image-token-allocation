"""Share transfer comparisons, offline batch width matched to the parent pilot."""
import os,re,time,json,argparse
from pathlib import Path
import numpy,transformers,torch
from vtc import data,engine
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import fingerprint,save_json
from polar3 import inputs
from polar_design3 import inventory
from share_pack3 import run
def read(p):return json.loads(p.read_bytes())
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--hint',required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert re.fullmatch('[a-z0-9_]+',a.source) and min(a.limit,a.offset)>=0
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    os.umask(0o077);torch.set_num_threads(2)
    assert re.fullmatch('[a-z0-9_]+',a.hint)
    par=Path(a.source);rp=Path(a.hint)
    origin=read(par/'spec.json')
    assoc=read(rp/'spec.json')
    assert assoc['origin']==fingerprint(par/'spec.json') and assoc['source']==a.source and assoc['offset']==0
    assert all(assoc[k]==origin[k] for k in ('model','split','versions'))
    assert (a.smoke and assoc['smoke']) or (not a.smoke and not assoc['smoke'] and assoc['blocks']==origin['blocks'])
    assert all(re.fullmatch('[a-z0-9_]+[.]py',k) and fingerprint(Path(k))==v for k,v in assoc['sources'].items())
    split=origin['split'];model=origin['model'];src=origin['source']
    assert origin['policy']==dict(positions=384,preview=48,early=288,split=144,max_answer=24)
    if a.smoke:assert split=='dev' and a.limit==1
    allrows,stats,hashes=inventory('.',src,split)
    assert hashes==origin['index'] and stats==origin['stats'] and origin['revisions']==data.REVISIONS
    orig=allrows[origin['offset']:]
    if origin['limit']:orig=orig[:origin['limit']]
    assert len(orig)==origin['blocks']
    blocks=orig[a.offset:]
    if a.limit:blocks=blocks[:a.limit]
    assert blocks
    for nm,sha in origin['sources'].items():
        assert re.fullmatch('[a-z_0-9]+[.]py',nm)
        root=Path(data.__file__).parent if nm in ('data.py','engine.py','diversity.py') else Path(__file__).parent
        assert fingerprint(root/nm)==sha
    scripts=[Path(__file__),Path('share_pack3.py'),Path('mass_design.py'),Path('share_check.py'),Path('mass_reader4.py'),Path('share_reader2.py'),Path('relay_design.py'),Path('sweep_run2.py'),Path('sweep_design.py')]
    cfg=dict(hint=a.hint,hint_sha=fingerprint(rp/'spec.json'),split=split,model=model,source=a.source,dataset=src,origin=fingerprint(par/'spec.json'),
             sources={s.name:fingerprint(s) for s in scripts},smoke=a.smoke,limit=a.limit,offset=a.offset,
             blocks=len(blocks),policy=dict(levels=[36,144,252],k=288,batch=9,limit=24,preview=48,bias='prefill',arm=['relative','total','joint','prior']),
             versions=dict(torch=torch.__version__,numpy=numpy.__version__,transformers=transformers.__version__,
                          cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    assert cfg['versions']==origin['versions']
    a.out.mkdir(exist_ok=True)
    dest=a.out/'spec.json'
    if dest.exists():assert cfg==read(dest)
    else:save_json(dest,cfg)
    print(json.dumps(cfg),flush=True)
    gallery=inputs(blocks,src)
    eng=Engine(root_for(a.cache,MODELS[model]))
    tic=time.perf_counter();done=0;steps=0
    for i,(key,rows) in enumerate(blocks):
        f=par/f'{i+a.offset:04d}.json'
        link=fingerprint(f)
        uid=[r['uid'] for r in rows]
        parent=read(f)
        assert parent['key']==key and parent['uids']==uid
        fh=rp/f'{i+a.offset:04d}.json';side=read(fh);rsha=fingerprint(fh)
        assert side['key']==key and side['uids']==uid and side['parent']==link
        path=a.out/f'{i:04d}.json'
        if path.exists():
            prev=read(path)
            assert prev['key']==key and prev['parent']==link and prev['relay']==rsha
            continue
        t0=time.perf_counter()
        def conflict(x):
            dest=a.out/f"mismatch_{i:04d}.json"
            if not dest.exists():save_json(dest,dict(block_key=key,detail=x))
        obj=run(eng,[gallery[u] for u in uid],src,rows,parent,side,a.smoke,conflict)
        save_json(path,dict(key=key,uids=uid,parent=link,relay=rsha,seconds=time.perf_counter()-t0,**obj))
        done+=1
        steps+=obj['batches']
        spent=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=len(blocks),batches=steps,seconds=round(spent,2),
            remaining=round(spent/done*(len(blocks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()








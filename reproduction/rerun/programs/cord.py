"""Offline CORD gallery. One frozen model, physically compacted inputs, common answerer."""
from pathlib import Path
import time,sys,argparse,os,json,hashlib
from collections import defaultdict
import torch,transformers,numpy as np
from vtc import data,engine
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from cord_index import receipts,DB
from cord_design import galleries,eligible,R,SOURCES
from cord_pack import canvas,gallery_vectors,Pack,language,literal
from cord_probe import dense_scores,answer,addgrades

def load_images(groups):
    need=defaultdict(dict)
    for key,rows,perms in groups:
        for r in rows:need[r['file']][r['idx']]=r
    out={}
    for m,x in receipts(need=need):
        assert m==need[m['file']][m['idx']]
        assert m['uid'] not in out
        out[m['uid']]=canvas(x)
    assert len(out)==sum(len(z) for z in need.values())
    return out

def run(eng,imgs,rows,perms,a):
    n=len(rows)
    now=lambda:time.perf_counter()
    def sync():
        if eng.device.type=='cuda':torch.cuda.synchronize()
        return now()
    t0=sync()
    values=gallery_vectors(eng,imgs)
    t1=sync()
    exact=literal(eng,values)
    addgrades({'literal':exact},rows,list(range(n)))
    t2=sync()
    out=[]
    for perm in perms:
        b=Pack(eng,imgs,values,perm,a.smoke)
        ta=sync()
        lang=language(eng,b.prompts)
        tb=sync()
        full,ranks,gaps,checks=dense_scores(b,a.dense_batch,a.smoke)
        tc=sync()
        y,extra=answer(b,rows,lang,ranks,a.keep,a.batch,a.smoke,a.pure)
        y['dense']=full
        addgrades(y,rows,b.target)
        td=sync()
        out.append(dict(perm=perm,proof=b.proof,ids=b.uid,label_ids=b.name_ids,verify=b.checks,language=lang,
            answer=y,checks=checks,ranks=ranks,gaps=gaps,extras=extra,time=dict(language=tb-ta,dense=tc-tb,decodes=td-tc)))
        del b
    return dict(uids=[r['uid'] for r in rows],literal=exact,rounds=out,encode=t1-t0,literal_time=t2-t1)

def manifest(a,meta,n):
    base=Path(__file__).parent
    files=[Path(__file__)]+[base/f for f in ('cord_public.py','cord_index.py','cord_design.py','cord_pack.py',
        'cord_probe.py','probe.py','bundle_design.py','bundle_pack.py','design.py')]
    files.extend(Path(m.__file__) for m in [data,engine])
    return dict(split=a.split,model=a.model,smoke=a.smoke,limit=a.limit,offset=a.offset,pages=a.pages,
                rounds=a.rounds,blocks=n,keep=a.keep,batch=a.batch,dense_batch=a.dense_batch,pure=a.pure,
                sources={p.name:fingerprint(p) for p in files},revisions=data.REVISIONS,limit_answer=24,
                index=fingerprint('cord_data/index.json'),inventory=eligible(meta)[1],
                versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
                              gpu=torch.cuda.get_device_name(),numpy=np.__version__))
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=SOURCES,required=True)
    p.add_argument('--pages',type=int,choices=(2,4,8,16),default=8)
    p.add_argument('--rounds',type=int,choices=(1,2,4),default=1)
    p.add_argument('--keep',type=int,choices=(R,R//2,R//4),default=R)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--dense-batch',type=int,default=2)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--pure',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert a.offset>=0 and a.limit>=0 and a.pages%a.dense_batch==0 and 0<a.batch<=32
    if a.smoke:assert 0<a.limit<=2
    if a.pages==2:a.rounds=2
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    os.umask(0o077)
    torch.set_num_threads(2)
    meta=json.loads(Path('cord_data/index.json').read_bytes())
    assert meta['dataset']==DB
    assert all(fingerprint(k)==v for k,v in meta['sources'].items())
    sets=galleries(meta,a.split,a.pages,a.offset,a.limit,a.rounds)
    assert sets
    cfg=manifest(a,meta,len(sets))
    a.out.mkdir(exist_ok=True)
    info=a.out/'spec.json'
    if info.exists():assert cfg==json.loads(info.read_bytes())
    else:save_json(info,cfg)
    print(json.dumps(cfg),flush=True)
    imgs=load_images(sets)
    print('Files verified. Canvases',len(imgs),flush=True)
    eng=Engine(root_for(a.cache,MODELS[a.model]))
    start=time.perf_counter();done=0
    for i,(key,rows,perms) in enumerate(sets):
        dest=a.out/f'{i:04d}.json'
        if dest.exists():
            assert json.loads(dest.read_bytes())['key']==key
            continue
        t=time.perf_counter()
        obj=run(eng,[imgs[r['uid']] for r in rows],rows,perms,a)
        save_json(dest,dict(key=key,**obj,seconds=time.perf_counter()-t))
        done+=1
        if done<=3 or done%3==0 or i==len(sets)-1:
            tm=time.perf_counter()-start
            print(json.dumps(dict(block=i+1,seconds=round(tm,2),remaining=round(tm/done*(len(sets)-i-1)),
                  peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

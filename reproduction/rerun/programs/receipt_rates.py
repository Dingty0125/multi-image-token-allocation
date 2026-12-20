"""Disjoint CORD receipt evaluation. The original gallery function emits both orientations."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import time
import torch
import transformers
from vtc import data,engine,diversity
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from polar3 import inputs
from polar_design3 import inventory,layout,parse,request,read
from chart_vision import vision
from cord_pack import bits
from fraction_design import schedule,widths
from fraction_pack import gallery
from query_page import likelihood
from one_gallery import One

def load(path):
    return json.loads(path.read_bytes())

def get_inputs(e,images,rows,smoke,run_detector):
    h,w=layout('cord')
    enc=[vision(e,img,smoke) for img in images]
    weights=[v[1].tolist() for v in enc]
    visual=[bits(v[0]) for v in enc]
    prompts=[(j,request('cord',rows,*divmod(j,2))) for j in range(4)]
    orders=[]
    for f,s in enumerate((1,-1)):
        z=torch.cat([v[0] for v in enc[::s]])
        preview=[sorted(j*h*w+i for i in sorted(range(h*w),key=lambda i:(-a[i],i))[:48])
                 for j,a in enumerate(weights[::s])]
        signals={};cases=[]
        for j,q in prompts:
            tag,name,neg=parse(q)
            assert tag=='cord' and neg==bool(j%2)
            if run_detector and name not in signals:
                ll=likelihood(e,z,preview,h,w,name,read(tag),smoke)
                signals[name]=dict(ll=ll)
            b=One(e,z,h,w,q,images[::s],smoke)
            cases.append(dict(name=name,neg=neg,user=b.user,pack=b.checks,prompt_sha=sha256(q.encode()).hexdigest()))
        assert len(signals)==(2 if run_detector else 0)
        orders.append(dict(flip=f,preview=preview,signals=signals,prompts=cases))
    info=dict(uids=[r['uid'] for r in rows],weights=weights,value=visual,orders=orders)
    return enc,prompts,info

def compare(e,parent,smoke):
    ref,_,index=inventory('.','cord','dev' if smoke else 'eval')
    assert load(parent/'spec.json')['index']==index
    ref=ref[:1] if smoke else ref
    assert len(ref)==(1 if smoke else 36)
    images=inputs(ref,'cord')
    details=[]
    for i,(uid,rows) in enumerate(ref):
        file=parent/f'{i:04d}.json'
        old=load(file)
        assert uid==old['key']
        _,_,info=get_inputs(e,[images[v['uid']] for v in rows],rows,False,True)
        for k in ('uids','weights','value'):
            assert info[k]==old[k]
        for a,b in zip(info['orders'],old['orders'],strict=True):
            assert a['flip']==b['flip']
            assert set(a['signals'])==set(b['signals'])
            for name,sig in a['signals'].items():
                assert sig['ll']==b['signals'][name]['ll']
            for now,before in zip(a['prompts'],b['prompts'],strict=True):
                for k in ('user','name','neg','pack'):
                    assert now[k]==before[k]
        details.append(dict(anchor=fingerprint(file),replay=info))
    return details

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev','train'),required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and a.smoke==(a.split=='dev')
    os.umask(0o077)
    torch.set_num_threads(2)
    main_reader=a.model=='3b'
    pairs,stats,index=inventory('.','cord',a.split)
    if a.smoke:
        pairs=pairs[:1]
    else:
        assert stats=={'selected':186,'distinct':184}
        ids={v['uid'] for _,rows in pairs for v in rows}
        for split in ('dev','eval'):
            others=inventory('.','cord',split)[0]
            assert ids.isdisjoint(v['uid'] for _,rows in others for v in rows)
    parent=Path(('pcdev3' if a.smoke else 'pceval3') if main_reader else ('rksm3' if a.smoke else 'rktrain3'))
    anchor=load(parent/'spec.json')
    assert anchor['model']=='3b' and anchor['revisions']==data.REVISIONS and anchor['index']==index
    vers=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert all(v==anchor['versions'][k] for k,v in vers.items())
    for name,v in anchor['sources'].items():
        assert name==Path(name).name
        directory=Path(data.__file__).parent if name in ('data.py','engine.py','diversity.py') else Path('.')
        assert v==fingerprint(directory/name)
    files=('receipt_rates','fraction_design','fraction_pack','retained_bank','coverage_reader','coverage_design',
           'natural_design','mass_design','polar_design3','polar3','one_gallery','chart_vision','query_page',
           'probe','cord_pack','bundle_pack','cord','cord_index','cord_public','cord_design','menu_design')
    scripts=[Path(u+'.py') for u in files]+[Path(x.__file__) for x in (engine,data,diversity)]
    e=Engine(root_for(a.cache,MODELS[a.model]))
    refs=compare(e,parent,a.smoke) if main_reader else []
    spec=dict(dataset='cord',model=a.model,split=a.split,limit=a.limit,offset=0,smoke=a.smoke,
              blocks=len(pairs),questions=8*len(pairs),stats=stats,index=index,versions=vers,revisions=data.REVISIONS,
              n=384,cap=24,backend='math',levels=list(widths(384)),settings=[schedule(384,k) for k in widths(384)],
              retriever=parent.name,signal=fingerprint(parent/'spec.json'),checks=refs,
              sources={p.name:fingerprint(p) for p in scripts})
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert load(f)==spec
    else:save_json(f,spec)
    print(json.dumps({k:v for k,v in spec.items() if k!='checks'}),flush=True)
    print('anchors',len(refs),'config',fingerprint(f),flush=True)
    images=inputs(pairs,'cord')
    h,w=layout('cord')
    start=time.perf_counter();done=0
    for i,(uid,rows) in enumerate(pairs):
        path=a.out/f'{i:04d}.json'
        key=None if main_reader else fingerprint(parent/path.name)
        if path.exists():
            prior=load(path)
            assert prior['key']==uid and prior['detector']==key
            continue
        def fail(details):
            file=a.out/('mismatch_'+path.name)
            if not file.exists():save_json(file,dict(key=uid,detail=details))
        tic=time.perf_counter()
        imgs=[images[v['uid']] for v in rows]
        enc,prompts,info=get_inputs(e,imgs,rows,a.smoke,main_reader)
        if not main_reader:
            prev=load(parent/path.name)
            assert prev['key']==uid and prev['uids']==info['uids']
            for a0,b0 in zip(prev['orders'],info['orders'],strict=True):
                assert all(x['user']==y['user'] for x,y in zip(a0['prompts'],b0['prompts'],strict=True))
        results=[gallery(e,imgs[::s],enc[::s],h,w,prompts,a.smoke,fail,24) for s in (1,-1)]
        save_json(path,dict(key=uid,detector=key,**info,galleries=results,seconds=time.perf_counter()-tic))
        dt=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(pairs),seconds=round(dt,2),remaining=round(dt/done*(len(pairs)-i-1)),
                              peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()

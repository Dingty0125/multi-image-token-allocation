"""Endpoint readout with common visual probabilities on identical receiver histories."""
from hashlib import sha256
from pathlib import Path
import argparse
import os
import time
import json
import torch
import transformers
from vtc import data,engine,diversity
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from polar3 import inputs
from polar_design3 import inventory,layout,request
from chart_vision import vision
from cord_pack import bits
from one_gallery import One
from fraction_design import planner
import visual_function_design as design
from visual_function_reader import decode,endpoints
from visual_function_fixture import run
from visual_function_control import check,summary


def read(path):
    return json.loads(path.read_bytes())


def family(model,split):
    m=model[0]
    if split=='train':return 'rktrain'+m,'rktrain'+m,'rktrain3'
    key='sm' if split=='dev' else 'eval'
    return 'kc'+key+m,'pc'+split+m,'pc'+split+'3'


def anchor(path,versions):
    cfg=read(path)
    if path.parent.name.startswith('kc'):
        assert cfg['origin']==fingerprint(Path(cfg['source'])/'spec.json')
    else:
        assert cfg['revisions']==data.REVISIONS
    assert all(v==cfg['versions'][k] for k,v in versions.items())
    for name,v in cfg['sources'].items():
        assert name==Path(name).name
        directory=Path(data.__file__).parent if name in ('data.py','engine.py','diversity.py') else Path('.')
        assert v==fingerprint(directory/name),(path,name)
    return cfg


def compact(audit,form):
    # Keep safety checks per phase and layer. Exclude post-stop filler from the transfer records.
    joined={}
    for i,r in enumerate(form['rows']):
        if r['feed']!=r['name']:continue
        keep=audit['decision'][i][:audit['steps'][i]]
        joined[r['name']]=[[round(v,8) for v in step] for step in keep]
    assert sorted(joined)==sorted(design.report_keys())
    audit['decision']=joined
    return audit


def gallery(e,images,encoded,rows,parent,dev,control):
    h,w=layout('cord')
    values=torch.cat([v[0] for v in encoded])
    levels=planner([v[1].tolist() for v in encoded])
    chosen=[levels[0],levels[-1]]
    for l,old in zip(levels,parent['levels'],strict=True):
        assert all(l[k]==old[k] for k in l)
    answers=[]
    banks=None
    for j in range(4):
        q=request('cord',rows,*divmod(j,2))
        b=One(e,values,h,w,q,images,dev)
        primary=dict(key=j,user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                     prompt_sha=sha256(q.encode()).hexdigest(),pack=b.checks)
        for v in parent['levels']:
            assert all(v['answers'][j][k]==x for k,x in primary.items())
        if banks is None:
            banks=endpoints(e,b,[v[1].tolist() for v in encoded])
            assert [g.choices for g in banks]==[k['ids'] for k in chosen]
        y,a,z=decode(b,banks,certify=dev)
        extra={}
        if control and not j:
            other,diag,permuted=decode(b,banks,permuted=True,certify=True)
            extra=dict(permutation=summary(z,permuted),permuted=other,errors=diag['max_error'])
            alt,checked,dummy=decode(b,banks,dummy=.5,certify=True)
            assert torch.equal(z,dummy) and y==alt
            extra.update(dummy=checked['max_error'],**check(b,banks,y,z,24))
        answers.append(dict(**primary,outputs=y,audit=compact(a,design.layout(384)),controls=extra))
    return dict(levels=chosen,visual=[bits(v[0]) for v in encoded],answers=answers,
                payload=[k.persist for k in banks])


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev','eval','train'),required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and a.smoke==(a.split=='dev')
    os.umask(0o077)
    torch.set_num_threads(2)
    pairs,stats,index=inventory('.','cord',a.split)
    if a.smoke:pairs=pairs[:1]
    assert len(pairs)==dict(dev=1,eval=36,train=186)[a.split]
    src,base,detector=family(a.model,a.split)
    parents=list(dict.fromkeys([src,base,detector]))
    vers=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    inputs0={k:anchor(Path(k)/'spec.json',vers) for k in parents}
    assert inputs0[base]['index']==inputs0[detector]['index']==index
    assert inputs0[src]['model']==inputs0[base]['model']==a.model and inputs0[detector]['model']=='3b'
    assert inputs0[src]['blocks']==len(pairs) and inputs0[src]['split']==a.split
    if a.split!='train':
        assert inputs0[src]['source']==base
    elif a.model=='7b':
        assert inputs0[src]['retriever']==detector
        assert inputs0[src]['signal']==fingerprint(Path(detector)/'spec.json')
    files=('visual_function_run','visual_function_design','visual_function_reader',
           'visual_function_attention','visual_function_fixture','visual_function_control',
           'fraction_design','retained_bank','coverage_reader','coverage_design','natural_design',
           'polar_design3','polar3','one_gallery','chart_vision','probe','cord_pack','bundle_pack',
           'cord','cord_index','cord_public','cord_design','menu_design')
    scripts=[Path(u+'.py') for u in files]+[Path(x.__file__) for x in (engine,data,diversity)]
    e=Engine(root_for(a.cache,MODELS[a.model]))
    spec=dict(dataset='cord',model=a.model,split=a.split,limit=a.limit,offset=0,smoke=a.smoke,
              blocks=len(pairs),questions=8*len(pairs),stats=stats,index=index,versions=vers,revisions=data.REVISIONS,
              n=384,cap=24,eos=sorted(e.eos),backend='math',settings=design.layout(384),source=src,base=base,retriever=detector,
              parents={k:fingerprint(Path(k)/'spec.json') for k in parents},
              sources={p.name:fingerprint(p) for p in scripts},test=run(e.device) if a.smoke else None)
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert read(f)==spec
    else:save_json(f,spec)
    print(json.dumps({k:v for k,v in spec.items() if k not in ('settings','sources')}),flush=True)
    images=inputs(pairs,'cord')
    start=time.perf_counter();done=0
    for i,(uid,rows) in enumerate(pairs):
        path=a.out/f'{i:04d}.json'
        files0={k:Path(k)/path.name for k in parents}
        match={k:fingerprint(file) for k,file in files0.items()}
        if path.exists():
            old=read(path)
            assert old['key']==uid and old['parents']==match
            continue
        tic=time.perf_counter()
        origin=read(files0[src])
        target=read(files0[base])
        assert origin['key']==target['key']==uid
        assert target['uids']==[r['uid'] for r in rows]
        if a.split!='train':assert origin['parent']==match[base]
        imgs=[images[v['uid']] for v in rows]
        enc=[vision(e,img,a.smoke) for img in imgs]
        assert [v[1].tolist() for v in enc]==target['weights']
        assert [bits(v[0]) for v in enc]==target['value']
        displays=[gallery(e,imgs[::s],enc[::s],rows,origin['galleries'][j],a.smoke,a.smoke and not j)
                  for j,s in enumerate((1,-1))]
        save_json(path,dict(key=uid,parents=match,galleries=displays,seconds=time.perf_counter()-tic))
        dt=time.perf_counter()-start;done+=1
        print(json.dumps(dict(block=i+1,total=len(pairs),seconds=round(dt,2),remaining=round(dt/done*(len(pairs)-i-1)),
                              peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()


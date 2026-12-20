"""Singleton control of an outcome-selected case list. No new population test."""
from hashlib import sha256
from pathlib import Path
import argparse,json,os,time
import torch
import transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from polar3 import inputs
from polar_design3 import inventory,request,layout
from fraction_design import schedule,planner,widths
from one_gallery import One
from chart_vision import vision
from cord_pack import bits
from neighbor_reader import split,ordinary
from polar_design3 import parse

# Fixed after viewing the rate experiment. The display/queried slot and preview
# choice are distinct. Only the former selects a request here.
CASES=[[36,0,0],[36,1,0],[36,1,3],[51,1,1],[51,1,2],[90,1,1],[103,1,1],[104,0,0],[104,1,0],[104,1,3],[111,0,1],[111,1,1],[115,0,3],[115,1,3],[116,0,0],[116,1,0]]


def read(p):
    return json.loads(p.read_bytes())


def task(e,pair,old,photos,raw,f,j):
    h,w=layout('photo')
    q=request('photo',pair,*divmod(j,2))
    prev=old['orders'][f]
    prompt=prev['prompts'][j]
    prior=prev['signals'][prompt['name']]['yn']
    source,name,negative=parse(q)
    assert source=='photo' and name==prompt['name']
    a0,a1=prior['scores']
    d=int(a1<a0 if negative else a1>a0)
    assert d in (0,1)
    imgs=[photos[row['uid']] for row in pair][::1-2*f]
    encoded=[vision(e,img,False) for img in imgs]
    a=raw['galleries'][f]
    assert [bits(t[0]) for t in encoded]==a['visual']==old['value'][::1-2*f]
    weights=[t[1].tolist() for t in encoded]
    assert weights==old['weights'][::1-2*f]
    b=One(e,torch.cat([t[0] for t in encoded]),h,w,q,imgs,False)
    units=[]
    for recipe,ref in zip(planner(weights),a['levels'],strict=True):
        assert recipe['ids']==ref['ids']
        z=ref['answers'][j]
        assert z['prompt_sha']==sha256(q.encode()).hexdigest()
        assert z['pack']==b.checks and prompt['user']==b.user
        assert z['user_sha']==sha256(str(b.user).encode('ascii')).hexdigest()
        k=recipe['k']
        specification=schedule(384,k)
        entries=[]
        for name,i,keys in [('equal',0,'BM'),('unequal',1+d,'OC')]:
            ids=[recipe['ids'][i]]
            def read_one(m):
                # Construct a new prefix even for the second suffix at this same mask.
                return split(b,ids,[[0,*m]],True)
            suffixes={}
            for tag in (['native','fixed'] if k!=384 else ['native']):
                for key in keys:
                    index=specification['lookup'][tag][d][key]
                    row,x,y=specification['outputs'][index]
                    assert row==i
                    suffixes[tag[0]+key]=dict(recipe=[0,x,y],read=read_one([x,y]))
            entries.append(dict(name=name,ids=ids[0],direct=ordinary(b,ids),suffixes=suffixes))
        units.append(dict(k=k,masks=entries))
    return dict(slot=d,visual=a['visual'],pack=b.checks,prompt=z['prompt_sha'],
                user=z['user_sha'],eos=sorted(e.eos),units=units)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--offset',type=int,required=True)
    p.add_argument('--limit',type=int,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    assert args.source=='kheval3' and args.offset==0 and args.limit==int(args.smoke)
    os.umask(0o077)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    torch.set_num_threads(2)
    path=Path(args.source)
    cfg=read(path/'spec.json')
    root=Path(cfg['source'])
    assert root.name=='pheval3' and cfg['origin']==fingerprint(root/'spec.json')
    assert cfg['model']=='3b' and cfg['split']=='eval' and not cfg['smoke']
    assert cfg['settings']==[schedule(384,k) for k in widths(384)]
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert cfg['versions']==versions
    sources={name:fingerprint(Path(name)) for name in cfg['sources']}
    assert sources==cfg['sources']
    for name in ('neighbor_reader','endpoint_retest'):
        sources[name+'.py']=fingerprint(Path(name+'.py'))
    groups,stats,index=inventory(Path('.'),'photo','eval')
    upstream=read(root/'spec.json')
    assert upstream['stats']==stats and upstream['index']==index and upstream['revisions']==data.REVISIONS
    cases=CASES[:1] if args.smoke else CASES
    assert len(CASES)==len(set(map(tuple,CASES)))==16
    spec=dict(source=path.name,model='3b',dataset='photo',split='eval',offset=0,limit=args.limit,
              smoke=args.smoke,answer_informed=True,origin=fingerprint(path/'spec.json'),
              versions=versions,sources=sources,blocks=len(cases),cases=cases,cap=24,backend='math')
    args.out.mkdir(exist_ok=True)
    target=args.out/'spec.json'
    if target.exists():assert read(target)==spec
    else:save_json(target,spec)
    photos=inputs([groups[i] for i in sorted(set(t[0] for t in cases))],'photo')
    e=Engine(root_for(args.cache,MODELS['3b']))
    start=time.perf_counter()
    for u,(i,f,j) in enumerate(cases):
        rawpath=path/f'{i:04d}.json'
        current=read(rawpath)
        prior=root/rawpath.name
        earlier=read(prior)
        uid,pair=groups[i]
        assert current['key']==uid==earlier['key']
        assert current['parent']==fingerprint(prior)
        dest=args.out/f'{u:04d}.json'
        if not dest.exists():
            tic=time.perf_counter()
            row=task(e,pair,earlier,photos,current,f,j)
            row.update(case=[i,f,j],seconds=time.perf_counter()-tic,parent=fingerprint(rawpath))
            save_json(dest,row)
        elapsed=time.perf_counter()-start
        print(json.dumps(dict(block=u+1,total=len(cases),seconds=round(elapsed,2),
           remaining=round(elapsed/(u+1)*(len(cases)-u-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

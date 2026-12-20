"""Standalone verification of one fixed image pair. The discovery case is outcome-selected."""
import argparse
import json
from pathlib import Path
import os

import torch
import transformers

from vtc.data import MODELS,root_for, REVISIONS
from vtc.engine import Engine
from probe import fingerprint,save_json
from one_gallery import One
from chart_vision import vision
from cord_pack import bits
from polar_design3 import base,layout,inventory,clean
from polar3 import inputs
from relay_design import ordinal
from neighbor_design import rank_lists,T


def read(path):
    return json.loads(path.read_bytes())


def save_once(path,record):
    if path.exists():
        assert read(path)==json.loads(json.dumps(record))
    else:
        save_json(path,record)


def settings(retest=False):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--offset',type=int,required=True)
    p.add_argument('--limit',type=int,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert a.source==('phdev3' if a.smoke else 'pheval3')
    assert a.limit==1 and a.offset==(0 if a.smoke else 118)
    assert not (a.smoke and retest)
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    a.out.mkdir(exist_ok=True)
    return a


def data(a,modules):
    model='3b'
    split='dev' if a.smoke else 'eval'
    groups,stats,hashes=inventory(Path('.'),'photo',split)
    uid,items=groups[a.offset]
    weights={}
    archive={}
    ver=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             transformers=transformers.__version__)
    for m in ('3b','7b'):
        parent=Path(a.source[:-1]+m[0])
        old=read(parent/'spec.json')
        instance=parent/f'{a.offset:04d}.json'
        earlier=read(instance)
        assert old['source']=='photo' and not old['smoke'] and old['model']==m
        assert old['index']==hashes and old['stats']==stats and old['split']==split
        assert old['revisions']==REVISIONS and all(old['versions'][k]==v for k,v in ver.items())
        assert old['offset']==old['limit']==0 and old['blocks']==len(groups)
        assert earlier['key']==uid and earlier['uids']==[r['uid'] for r in items]
        weights[m]=earlier['weights']
        archive[m]=dict(spec=fingerprint(parent/'spec.json'),group=fingerprint(instance))
    if not a.smoke:
        assert [clean(t['label']) for t in items]==['yes','no']
    names=['neighbor_inputs','neighbor_design','neighbor_reader','polar3','polar_design3','relay_design',
           'retained_bank','one_gallery','chart_vision','coverage_reader','cord_pack','probe']+modules
    cfg=dict(archive=archive,source=a.source,offset=a.offset,limit=1,split=split,versions=ver,index=hashes,
             blocks=1,model=model,smoke=a.smoke,dataset='photo',key=uid,answer_informed=True,
             backend='math',max_answer=24,target=T,sources={s+'.py':fingerprint(Path(s+'.py')) for s in names})
    return cfg,items,rank_lists(weights)


def build(a,cfg,items):
    uid=cfg['key']
    initial=read(Path(a.source)/f'{a.offset:04d}.json')
    photos=inputs([(uid,items)],'photo')
    imgs=[photos[t['uid']] for t in items]
    h,w=layout('photo')
    e=Engine(root_for(a.cache,MODELS['3b']))
    vi=[vision(e,x,a.smoke) for x in imgs]
    values=[x[0] for x in vi]
    assert initial['value']==[bits(x) for x in values] and [x[1].tolist() for x in vi]==initial['weights']
    tasks=[]
    evidence=[]
    for f in (0,1):
        text=ordinal(T^f,base('photo',items))
        b=One(e,torch.cat(values[::1-2*f]),h,w,text,imgs[::1-2*f],a.smoke)
        tasks.append(b)
        evidence.append(dict(prompt=bits(b.ids),pack=b.checks,values=bits(b.values)))
        if not a.smoke:
            run=read(Path('yheval3')/f'{a.offset:04d}.json')
            prior=run['orders'][f]['hints'][T^f]
            assert run['key']==uid and run['visual']==initial['value']
            assert prior['all_input_ids']==bits(b.ids) and prior['user']==b.user
            assert prior['pack']==b.checks
    return tasks,evidence

"""Rescore command variants in both directions, independently of any template choice."""
import argparse
import gzip
import json
from pathlib import Path
from hashlib import sha256
from .inputs import check_modules
from .score import (checked,digest,inventory,item,plan,quota,read,request,request_choice,score,
                    store_grade)
from analysis import wording
from wording_design import TYPES,DOSE,recipe,asks
from polar_design3 import base
from route import two_scores

KEYS=tuple('j'+d+split+m for split in ('dev','eval') for d in 'hc' for m in '37')
def response(src,labels,readout):
    marks=[score(src,readout['pred'],v) for v in labels]
    result={field:[v[grade] for v in marks] for field,grade in [('score','correct'),('exact','strict')]}
    if src=='photo':
        result['consensus']=[v['consensus'] for v in marks]
    return result

def generate(root,key):
    if key not in KEYS:
        raise KeyError(key)
    for t in plan([key]):
        checked(t,root)
    cfg=read(root/key/'spec.json')
    assert cfg['terms']==list(TYPES) and cfg['ratios']==list(DOSE) and cfg['recipe']==recipe()
    src=cfg['dataset']
    parent=cfg['source']
    signals=cfg['retriever']
    full=cfg['split']=='eval'
    groups,_,hashes=inventory(root,src,cfg['split'])
    assert len(groups)==cfg['blocks']
    assert hashes==read(root/signals/'spec.json')['index']
    group_id={u:i for i,u in enumerate(sorted(k for k,t in groups))}
    pairs=[]
    for i,(k,items) in enumerate(groups):
        a=item(root,parent,i)
        b=item(root,signals,i)
        z=read(item(root,key,i))
        old=read(a)
        ref=read(b)
        assert z['parent']==digest(a) and z['first']==digest(b)
        assert z['key']==old['key']==ref['key']==k and old['value']==z['visual']
        if full:
            aux=read(item(root,'r'+key[1:-1]+'3',i))
            assert aux['key']==k and aux['parent']==digest(b)
        entry=dict(group=group_id[k],orders=[])
        commands=asks(base(src,items))
        for f,o in enumerate(z['orders']):
            assert f==o['flip'] and o['ids']==quota(ref['weights'][::1-2*f])[4]
            routes={'signed':[]}
            if full:
                routes.update(clause=[],full=[])
            for j in range(4):
                text=request(src,items,*divmod(j,2))
                d=request_choice(text,ref['orders'][f]['signals'])
                routes['signed'].append(d)
                if full:
                    row=aux['orders'][f]['signals'][j]
                    for n,v in zip(('clause','full'),row,strict=True):
                        routes[n].append(two_scores(*v['scores']))
            reads=[]
            for (style,d,text),r in zip(commands,o['reads'],strict=True):
                assert (style,d)==(r['style'],r['slot']) and r['sha']==sha256(text.encode()).hexdigest()
                assert r['check']['verified']==2*r['check']['layers']
                assert len(r['answers'])==11 and r['check']['active']==[[144,144]]*11
                marks=[response(src,items[::1-2*f],x) for x in r['answers']]
                reads.append({k:[v[k] for v in marks] for k in marks[0]})
            entry['orders'].append(dict(routes=routes,reads=reads))
        pairs.append(entry)
    return dict(name=key,source=src,split=cfg['split'],style=list(TYPES),doses=list(DOSE),pairs=pairs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    check_modules()
    for key in a.keys:
        data=generate(a.work,key)
        dst=a.work/'graded'/'wording'/(key+'.json.gz')
        store_grade(data,dst)
        assert wording.load(dst)==data
        if data['split']=='dev':
            print(key,'fixed development template',wording.choose(data))
        else:
            print(key,len(data['pairs']),'held-out pairs graded')
        ref=wording.DATA/dst.name
        if ref.is_file():
            matches=wording.load(ref)==data
            print('Matches original run',matches)
            if a.require_identical and not matches:
                raise ValueError('grade mismatch')
        elif a.require_identical:
            raise FileNotFoundError(ref)
if __name__=='__main__':
    main()

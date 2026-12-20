"""Regrade every group against its original inventory before certifying the row order."""
from pathlib import Path
from hashlib import sha256
import argparse,os
from .score import inventory,request,request_choice,amount,read,digest,item,store_grade
from . import geometric,receipt_rates
from analysis import pair_identity as ids
from analysis import receipt_rates as receipt
from analysis import geometric as geo

KEYS=('rktrain3','rktrain7','zxtrain3','zxtrains')


def generate(work,key):
    if key not in KEYS:raise KeyError(key)
    raw=geometric if key.startswith('zx') else receipt_rates
    obj=raw.generate(work,key)
    tasks,stats,index=inventory(work,'cord','train')
    assert len(tasks)==186 and stats==dict(selected=186,distinct=184)
    sealed=read(work/key/'spec.json')
    assert index==sealed['index']
    cohort=[]
    for i,(uid,pair) in enumerate(tasks):
        reader=read(item(work,key,i))
        route=read(item(work,'rktrain3',i))
        assert reader['key']==uid==route['key']
        assert route['uids']==[x['uid'] for x in pair]
        if key.startswith('zx'):
            assert reader['parent']==digest(item(work,'rktrain3',i))
        else:assert reader['uids']==route['uids']
        same=amount(pair[0]['totals'][0])==amount(pair[1]['totals'][0])
        order=[]
        for f,d in enumerate(route['orders']):
            assert d['flip']==f and len(d['prompts'])==4
            for j,q in enumerate(d['prompts']):
                text=request('cord',pair,*divmod(j,2))
                s=request_choice(text,d['signals'])
                assert q['prompt_sha']==sha256(text.encode()).hexdigest()
                order.append((f,j,s,(j//2)^(j%2)^f,same))
        cohort.append((uid,route['uids'],order))
    cohort.sort(key=lambda r:r[0])
    assert len({x[0] for x in cohort})==186
    labels=[(i,*r) for i,(_,_,group) in enumerate(cohort) for r in group]
    assert labels==ids.identifiers(obj)
    return obj,ids.certificate(obj,ids.fingerprint([index,cohort]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    graded=args.work/'graded'
    known=set()
    for k in args.keys:
        obj,cert=generate(args.work,k)
        module=receipt if k.startswith('rk') else geo
        name=k+'.json.gz'
        assert module.read(graded/module.DATA.name/name)==obj
        store_grade(cert,graded/ids.DIR/name)
        known.add(ids.verify(obj,graded))
        if args.require_identical:assert ids.verify(obj) in known and obj==module.read(module.DATA/name)
        assert len(known)==1
        print(k,cert['cohort'],cert['order'])


if __name__=='__main__':main()


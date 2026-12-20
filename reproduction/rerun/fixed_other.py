"""Check both oriented nesting relations and the identities of the untouched image sites."""
import argparse
from pathlib import Path
from .score import checked,plan,item,read
from fraction_design import schedule
from analysis.assignment import PANELS


KEYS=tuple(stem+r for _,stem,_ in PANELS for r in '37')


def specs(spec):
    key=spec['model']
    n=spec['n']
    assert n in (384,768) and key in ('3b','7b') and not spec['smoke']
    assert spec['settings']==[schedule(n,k) for k in (n//4,n//2,n*3//4,n)]
    lo,hi=spec['settings'][0],spec['settings'][-1]
    for d in (0,1):
        for early,later in [('B','C'),('M','O')]:
            a=lo['outputs'][lo['lookup']['fixed'][d][early]]
            b=hi['outputs'][hi['lookup']['native'][d][later]]
            assert a[0]==0 and b[0]==1+d
            assert a[1:]==b[1:] and sum(a[1:])==n
            assert a[1+d]==(n//2 if early=='B' else 7*n//8)
            assert lo['sizes'][0]==n//8
            assert hi['sizes'][1+d]==(7*n//8 if d==0 else n//8)
    return n


def gallery(g,n):
    a,b=g['levels'][0],g['levels'][-1]
    assert a['k']==n//4 and b['k']==n
    assert len(a['answers'])==len(b['answers'])>0
    for short,long in zip(a['answers'],b['answers'],strict=True):
        assert all(short[key]==long[key] for key in ('pack','prompt_sha','user_sha','key'))
        assert len(short['outputs'])==14 and len(long['outputs'])==7
    def pair(ids):
        assert list(ids)==sorted(set(ids)) and all(0<=x<2*n for x in ids)
        return tuple([x for x in ids if x//n==j] for j in (0,1))
    low=pair(a['ids'][0])
    assert [len(t) for t in low]==[n//8,n//8]
    for d in (0,1):
        high=pair(b['ids'][1+d])
        assert high[1-d]==low[1-d]
        assert len(high[d])==7*n//8 and set(low[d])<set(high[d])
        assert len(set(high[d])-set(low[d]))==3*n//4
    return len(a['answers'])


def verify(root,key):
    if key not in KEYS:raise KeyError(key)
    for task in plan([key]):checked(task,root)
    cfg=read(root/key/'spec.json')
    n=specs(cfg)
    groups=cfg['blocks']
    questions=galleries=0
    for i in range(groups):
        for g in read(item(root,key,i))['galleries']:
            questions+=gallery(g,n)
            galleries+=1
    assert cfg['questions']==questions
    return dict(groups=groups,galleries=galleries,requests=questions,
                small=n//8,large=7*n//8,fixed=n//8,orientations_checked=2*galleries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    arg=p.parse_args()
    for key in arg.keys:
        print(key,verify(arg.work,key))


if __name__=='__main__':
    main()

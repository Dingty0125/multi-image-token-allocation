"""Audit hit movement and price exact recovery when the two workload laws are supplied."""
from fractions import Fraction as F
from pathlib import Path
from argparse import ArgumentParser
import json
from . import mix_inputs as data, mix_profiles as profiles
from .mix_laws import mean
from .arrival_policy import CELLS


def inventory(views):
    result=[]
    for g in views:
        questions=g['questions']
        for i,v in enumerate(questions):
            t,=v['targets']
            assert t==i//2^g['display']
            p=[F(int(v['large']==t)+int(questions[i^a]['large']==t),2) for a in (1,2,3)]
            row={}
            for c in CELLS:
                m,k=c.split('.')
                def grade(h):
                    z,=v['readers'][m]['calls'][k+str(h)]
                    return F(z[0])
                row[c]=(grade(t),grade(1-t))
            result.append((g['group'],p,int(t==v['small']),row))
    return result


def direction(changes,slopes):
    ups=[max(F(),x) for x in changes]
    downs=[max(F(),-x) for x in changes]
    mass=mean(ups)
    assert mass==mean(downs)
    raw=mean(a*b for a,b in zip(changes,slopes,strict=True))
    centered=mean(slopes)
    assert raw==mean(a*(b-centered) for a,b in zip(changes,slopes,strict=True))
    if not mass:
        assert raw==0
        return dict(mass=0.,added=None,removed=None,net=0.,exact='0')
    def unit(w):return sum(a*b for a,b in zip(w,slopes,strict=True))/sum(w)
    inc,dec=unit(ups),unit(downs)
    assert mass*(inc-dec)==raw
    return dict(mass=float(mass),added=float(inc),removed=float(dec),net=float(raw),exact=str(raw))


def evaluate(items,x,y):
    prob=lambda p,z:p[0]*z+(p[1]+p[2])*(1-z)/2
    counts=dict(difference=0,both_levels=0,three_matchings=0,rising=0,falling=0,X=0,Y=0)
    changes=[]
    first=[]
    second=[]
    for j,p,t,_ in items:
        a,b=prob(p,x[j]),prob(p,y[j])
        assert min(p)<=min(a,b)<=max(a,b)<=max(p)
        first.append(a)
        second.append(b)
        changes.append(a-b)
        counts['difference']+=int(a!=b)
        counts['rising']+=int(a>b)
        counts['falling']+=int(a<b)
        counts['both_levels']+=int(a!=t or b!=t)
        counts['three_matchings']+=int(any(u!=t for u in p))
        counts['X']+=int(a!=t)
        counts['Y']+=int(b!=t)
    assert mean(first)==mean(second)
    assert counts['rising']+counts['falling']==counts['difference']
    assert counts['difference']<=counts['both_levels']<=counts['three_matchings']<=len(items)
    summary={}
    for c in CELLS:
        slope=[row[c][0]-row[c][1] for _,_,_,row in items]
        q=summary[c]=direction(changes,slope)
        def total(v):
            return mean(w*row[c][0]+(1-w)*row[c][1] for w,(_,_,_,row) in zip(v,items,strict=True))
        assert total(first)-total(second)==F(q['exact'])
        q.update(X=float(total(first)),Y=float(total(second)))
    return dict(rows=len(items),movements=counts,hit=float(mean(first)),cells=summary)


def report(root=data.DATA):
    if not __debug__:raise RuntimeError('enable assertions')
    v,_=data.base.read('window',root)
    cert=json.loads((root/profiles.FROZEN).read_bytes())
    expected=profiles.collect('window',root,cert)
    items=inventory(v)
    results={}
    for name,record in expected['joint'].items():
        target,kind=name.split('.')
        x,y=[list(map(F,cert[target][kind][k])) for k in ('x','y')]
        z=results[name]=evaluate(items,x,y)
        assert z['rows']==952
        for c,row in z['cells'].items():
            old=record['cells'][c]
            assert row['X']==old['x'] and row['Y']==old['y'] and row['exact']==old['exact']
    return results


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=data.DATA)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=report(args.data)
    with args.out.open('x') as f:json.dump(result,f,allow_nan=False,indent=2)

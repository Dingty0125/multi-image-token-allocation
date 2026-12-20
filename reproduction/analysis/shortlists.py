"""Exact bounds for transferring a shortlist of distinct pages. Standard library only."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from .transfer_frontier import Chain


def validate(views):
    if type(views) is not list or not views:raise ValueError('expected a list of galleries')
    sizes=Counter()
    denominators={}
    with_ranks=set()
    for v in views:
        if not isinstance(v,dict) or set(v)-{'group','pages','labels','denominator','rankings'}:
            raise ValueError('unrecognized gallery field')
        g=v.get('group')
        if type(g) not in (str,int):raise ValueError('group must be an integer or a string')
        m=v.get('pages')
        if type(m) is not int or m<1:raise ValueError('need a positive physical page count')
        y=v.get('labels')
        if type(y) is not list or not y:raise ValueError('no questions')
        sizes[g]+=len(y)
        for t in y:
            if type(t) is not list or not t:raise ValueError('use [null] for a missing label')
            if any(j is not None and (type(j) is not int or not 0<=j<m) for j in t):
                raise ValueError('labels must be zero-based slots or null')
        if 'denominator' in v:
            d=v['denominator']
            if type(d) is not int or denominators.setdefault(g,d)!=d:
                raise ValueError('inconsistent number of questions in the component')
        with_ranks.add('rankings' in v)
        if 'rankings' in v:
            rankings=v['rankings']
            if (type(rankings) is not list or len(rankings)!=len(y) or
                any(type(r) is not list or any(type(j) is not int for j in r) or
                    sorted(r)!=list(range(m)) for r in rankings)):
                raise ValueError('one permutation of the physical page slots per question')
    if len(with_ranks)>1:raise ValueError('provide all rankings or none')
    for g,size in sizes.items():
        if denominators.setdefault(g,size)<size:raise ValueError('component denominator too small')
    active=[(F(1,denominators[v['group']]),v) for v in views if len(v['labels'])>1]
    norm=sum(w*len(v['labels']) for w,v in active)
    if not norm:raise ValueError('no display with two distinct questions')
    return [(w/norm,v) for w,v in active]


def choices(labels,other,k):
    """Smallest and largest borrowed score per own hit count for exactly k selected pages."""
    m=len(other)
    assert 0<k<=m and labels
    hits=Counter(labels)
    present=[j for j in range(m) if hits[j]]
    absent=sorted((j for j in range(m) if not hits[j]),key=lambda j:(other[j],j))
    best={}
    for sign in (1,-1):
        dp={(0,0):(F(0),())}
        for j in present:
            for (size,count),(score,z) in list(dp.items()):
                if size==k:continue
                key=(size+1,count+hits[j])
                candidate=score+sign*other[j],z+(j,)
                if key not in dp or candidate<dp[key]:dp[key]=candidate
        fill=absent if sign==1 else absent[::-1]
        for (size,count),(score,z) in dp.items():
            if k-size>len(fill):continue
            extra=fill[:k-size]
            candidate=score+sign*sum(other[t] for t in extra),tuple(sorted(z+tuple(extra)))
            key=(sign,count)
            if key not in best or candidate<best[key]:best[key]=candidate
    return sorted(set(z for _,z in best.values()))


def suppliers(views,depth):
    if type(depth) is not int or depth<=0:raise ValueError('positive integer shortlist size required')
    for w,v in validate(views):
        n,m=len(v['labels']),v['pages']
        k=min(depth,m)
        fractions=[]
        for labels in v['labels']:
            count=Counter(labels)
            fractions.append(tuple(F(count[j],len(labels)) for j in range(m)))
        sums=list(map(sum,zip(*fractions,strict=True)))
        for i,(keys,own) in enumerate(zip(v['labels'],fractions,strict=True)):
            borrowed=tuple((s-a)/(n-1) for s,a in zip(sums,own,strict=True))
            options=choices(keys,borrowed,k)
            selected=tuple(v['rankings'][i][:k]) if 'rankings' in v else None
            yield w,k,own,borrowed,options,selected


def value(x):
    return dict(exact=str(x),value=float(x))


def digest(obj):
    return sha256(json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()


def affine(label):
    # Coefficients on own, borrowed and uniform scores.
    return {'O':(0,1,0),'O-Z':(0,1,-1),'J':(-1,2,-1)}[label]


def payoff(row,selected):
    w,k,c,o,_,_=row
    assert len(selected)==k==len(set(selected)) and min(selected)>=0 and max(selected)<len(c)
    return w*sum(c[i] for i in selected),w*sum(o[i] for i in selected)


def uniform(row):
    w,k,c,_,_,_=row
    return w*F(k,len(c))*sum(c)


def candidates(data,label):
    a,b,e=affine(label)
    for row in data:
        z=uniform(row)
        points=[]
        for option in row[4]:
            c,o=payoff(row,option)
            points.append((c,a*c+b*o+e*z))
        yield points


def certify(data,label,sign,witness,saved,cache):
    """Direct order statistic support bound over all subsets, independent of the DP candidates."""
    a,b,e=affine(label)
    lam=witness.slope
    picks=[]
    own=other=z=F(0)
    key=(sign*a-lam,sign*b)
    new=key not in cache
    dual=F(0)
    for i,(row,t) in enumerate(zip(data,witness.slots,strict=True)):
        w,k,c,o,choices_,_=row
        chosen=choices_[t]
        u,v=payoff(row,chosen)
        z+=uniform(row)
        if new:
            costs=sorted(key[0]*r+key[1]*s for r,s in zip(c,o,strict=True))
            dual+=w*sum(costs[:k])
        picks.append(list(chosen))
        if witness.extra and witness.extra[0]==i:
            _,j,p=witness.extra
            assert 0<p<1 and j!=t
            alt=choices_[j]
            x,y=payoff(row,alt)
            u,v=(1-p)*u+p*x,(1-p)*v+p*y
            picks[-1]=dict(base=list(chosen),alternate=list(alt),probability=str(p))
        own+=u
        other+=v
    if new:cache[key]=dual
    assert own==witness.x and a*own+b*other+e*z==witness.y
    assert cache[key]+sign*e*z+lam*own==sign*witness.y
    h=digest(picks)
    if saved is not None:assert saved.setdefault(h,picks)==picks
    return dict(C=value(own),O=value(other),target=value(witness.y),slope=str(lam),mixed=bool(witness.extra),assignment=h)


def analyze(views,k,floor=F(4,5),saved=None):
    if not __debug__:raise RuntimeError('enable Python assertions for certificates')
    if not 0<=floor<=1:raise ValueError('floor must be in [0,1]')
    data=list(suppliers(views,k))
    assert sum(x[0] for x in data)==1
    z=sum(map(uniform,data))
    floors={'specified':F(floor)}
    observed=None
    if data[0][-1] is not None:
        c,o=map(sum,zip(*(payoff(t,t[-1]) for t in data),strict=True))
        floors['observed']=c
        observed={k:value(t) for k,t in zip(('C','O','O-Z','J'),(c,o,o-z,2*o-c-z),strict=True)}
    cache={}
    report=dict(requests=len(data),k=k,saturated=sum(x[1]==len(x[2]) for x in data),
                uniform=value(z),observed=observed,floors={t:str(v) for t,v in floors.items()})
    minimum=sum(w*sum(sorted(c)[:size]) for w,size,c,_,_,_ in data)
    maximum=sum(w*sum(sorted(c,reverse=True)[:size]) for w,size,c,_,_,_ in data)
    report['own_range']=[value(minimum),value(maximum)]
    for label in ('O','O-Z','J'):
        shape=report[label]={}
        points=list(candidates(data,label))
        for sign,name in ((1,'lower'),(-1,'upper')):
            chain=Chain(points,sign)
            assert chain.x[0]==minimum and chain.x[-1]==maximum
            def pack(w):
                return certify(data,label,sign,w,saved,cache) if w else None
            result=shape[name]={}
            if label!='O':
                last=chain.failure()
                result['last']=pack(last)
                if last is None:
                    no=chain.witness(chain.x[chain.best],F(0))
                    assert sign*no.y>0
                    result['global']=pack(no)
                elif last.x<maximum:assert last.slope>0 and last.y==0
                else:assert sign*last.y<=0
            for key,bound in floors.items():
                t=chain.optimize(bound,False)
                if t:
                    assert t.x>=bound and t.slope>=0 and t.slope*(t.x-bound)==0
                    if key=='observed':assert sign*(t.y-F(observed[label]['exact']))<=0
                else:assert maximum<bound
                result[key]=pack(t)
        for f in floors:
            lo,hi=(shape[s][f] for s in ('lower','upper'))
            assert lo is hi is None or F(lo['target']['exact'])<=F(hi['target']['exact'])
    return report


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path,help='JSON list of ordered galleries')
    cli.add_argument('--k',type=int,default=1)
    cli.add_argument('--floor',type=F,default=F(4,5))
    cli.add_argument('--witnesses',action='store_true')
    args=cli.parse_args()
    saved={} if args.witnesses else None
    report=analyze(json.loads(args.input.read_bytes()),args.k,args.floor,saved)
    if saved is not None:report['witnesses']=saved
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':main()

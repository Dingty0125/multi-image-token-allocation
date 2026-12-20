"""Assess one preview per ordered page pair, integrating over the first question."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from . import bundle_inputs as src, bundle_policy as design, same_pages as p
from .orientation import values,bracket,near

SEED=261277
MODELS=src.a.MODELS
MENUS=('ratio','one')
CELLS=[m+'.'+mnu for m in MODELS for mnu in MENUS]
LABELS=[k+'.'+term for k in CELLS for term in design.rules(k[0])]
assert len(LABELS)==54 and len(set(LABELS))==54


def charges(rows,cost):
    """Separate the request-weighted ledger from the score's component-based accounting."""
    hist=Counter()
    logs=[]
    weighted=np.zeros((len(design.LEDGER),len(design.HEADS)))
    raw=np.zeros_like(weighted)
    mass=0.
    for g,j,w,items in p.groups(rows,True):
        n=len(items)
        hist[n]+=1
        if n==1:continue
        text=[]
        for ids in items:
            c={cost[i] for i in ids}
            assert len(c)==1
            text.append(c.pop())
        charges=design.costs(text)
        matrix=np.array([list(z.values()) for z in charges.values()])
        assert matrix.shape==weighted.shape
        raw+=matrix
        weighted+=w*matrix/n
        mass+=w
        logs.append(dict(group=g,gallery=j,inputs=n,mass=w,
                         calls=len(text),text_sum=sum(text),expected_text=sum(text)/n,
                         matched=int(matrix[0,4])))
    assert sum(hist.values())==184 and hist[1]==18
    assert len(logs)==166 and sum(v['inputs'] for v in logs)==813
    def as_dict(t):
        return {k:dict(zip(design.HEADS,row.tolist(),strict=True)) for k,row in zip(design.LEDGER,t,strict=True)}
    for k in ('share','discard','widen','two','extra'):
        assert as_dict(raw)[k]['visual']==384*(813+166)
    assert as_dict(raw)['wide']['visual']==as_dict(raw)['fresh']['visual']==768*813
    return dict(histogram={str(n):v for n,v in sorted(hist.items())},galleries=logs,mass=mass/p.G,
                total=as_dict(raw),per_input=as_dict(raw/813),weighted=as_dict(weighted/mass))


def extra(auxiliary,field):
    x=np.array([[r[k][field] for k in src.PATHS] for r in auxiliary])
    flags=np.array([[r[k]['tie'] or r[k]['cap'] for k in src.PATHS] for r in auxiliary],dtype=bool)
    out=values(x)
    out[flags,1:]=[0.,1.]
    return bracket(out)


def records(rows,other,field,literal):
    main=p.table(rows,field,literal)
    tail=extra(other,field)
    for g,j,w,items in p.groups(rows,True):
        n=len(items)
        bits=[];calls=[];extensions=[]
        for group in items:
            choices={tuple(1-rows[i][k] for k in ('small','large')) for i in group}
            assert len(choices)==1
            bits.append(choices.pop())
            # Merge reference-specific grades before using floors, maxima or a randomized policy.
            calls.append(main[group].mean(0))
            extensions.append(tail[group].mean(0))
        choices=np.array(bits,dtype=int)
        main_grades=np.stack(calls)
        extra_grades=np.stack(extensions)
        assert main_grades.shape==(n,3,17,3) and extra_grades.shape==(n,3,3)
        for k in CELLS:
            m,policy=k.split('.')
            pair=[3,4] if policy=='ratio' else [5,6]
            first_four=main_grades[:,MODELS.index(m)][:,[0,2]+pair]
            extended=np.zeros((n,2,3))
            for e,how in enumerate(('split','single')):
                path=m+'.'+how
                if path in src.PATHS:extended[:,e]=extra_grades[:,src.PATHS.index(path)]
                else:assert how not in design.rules(m)
            level,effects=design.evaluate(choices,m,np.concatenate((first_four,extended),axis=1))
            yield g,j,w,n,k,level,effects


def aggregate(rows,other,field,literal):
    matrix=np.zeros((p.G,len(LABELS),3))
    weights=np.zeros(p.G)
    keep=[defaultdict(float) for _ in (0,1)]
    sizes=[defaultdict(int),defaultdict(int)]
    by_size=defaultdict(lambda:defaultdict(float))
    masses=defaultdict(float)
    seen=set()
    for g,j,w,n,k,levels,effects in records(rows,other,field,literal):
        assert (j,k) not in seen
        seen.add((j,k))
        if k==CELLS[0] and n>=2:
            weights[g]+=w
            masses[n]+=w
        for scope in range(1+int(n>=2)):
            sizes[scope][k]+=n
            for u,val in levels.items():keep[scope][k,u]+=w*val
        if n<2:continue
        for name,e in effects.items():
            key=k+'.'+name
            matrix[g,LABELS.index(key)]+=w*e
            by_size[n][key]+=w*e[0]
    assert len(seen)==184*6
    assert weights.min()>=0 and weights.max()<=1+1.e-12 and (weights>0).sum()==160
    assert all(len(t)==6 for t in sizes)
    assert set(sizes[0].values())=={831} and set(sizes[1].values())=={813}
    denom=weights.sum()
    def normalize(d,f):
        return {cell:{k:v/f for (c,k),v in d.items() if c==cell} for cell in CELLS}
    eligible=normalize(keep[1],denom)
    strata={str(n):dict(mass=masses[n]/denom,conditional={k:v/masses[n] for k,v in by_size[n].items()})
            for n in sorted(masses)}
    for j,key in enumerate(LABELS):
        k,ref=key.rsplit('.',1)
        near(eligible[k]['share']-eligible[k][ref],matrix[:,j,0].sum()/denom)
        near(sum(v['mass']*v['conditional'][key] for v in strata.values()),matrix[:,j,0].sum()/denom)
    return bracket(matrix),weights,normalize(keep[0],p.G),eligible,strata


def draws():
    samples=np.random.default_rng(SEED).integers(p.G,size=(10000,p.G))
    out=np.stack([np.bincount(s,minlength=p.G) for s in samples])
    assert out.shape==(10000,173) and np.all(out.sum(1)==p.G)
    return out


def analyze(matrix,weights,counts):
    bracket(matrix)
    assert matrix.shape==(p.G,len(LABELS),3) and weights.shape==(p.G,)
    points=matrix.sum(0)/weights.sum()
    den=counts@weights
    assert den.min()>0
    dist=(counts@matrix[:,:,0])/den[:,None]
    result=p.panels.intervals(points[:,0],dist,LABELS)
    def sign(v):
        if 'sim_lo' not in v:return 'unresolved'
        return 'positive' if v['sim_lo']>0 else 'negative' if v['sim_hi']<0 else 'unresolved'
    for name,(y,lo,hi) in zip(LABELS,points,strict=True):
        v=result['scores'][name]
        near(y,v['est'])
        v.update(adverse=float(lo),favorable=float(hi),direction=sign(v))
    result.update(seed=SEED,planned=len(LABELS),varied=sum('sim_lo' in v for v in result['scores'].values()),
                  mass_range=[float(den.min()/p.G),float(den.max()/p.G)])
    return result


def report(root=src.a.DATA):
    data,metadata,(base,changed,cost)=src.read(root)
    rows=data['rows']
    main=charges(rows,cost)
    counts=draws()
    panels={}
    for literal,aux in enumerate((base,changed)):
        for field in ('score','exact'):
            matrix,weights,full,eligible,strata=aggregate(rows,aux,field,bool(literal))
            near(main['mass'],weights.mean())
            result=analyze(matrix,weights,counts)
            result.update(full=full,eligible=eligible,by_size=strata)
            panels[('literal.' if literal else 'default.')+field]=result
    return dict(charges=main,metadata=metadata,panels=panels)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=src.a.DATA)
    args=parser.parse_args()
    print(json.dumps(report(args.data),allow_nan=False))

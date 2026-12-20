"""Finite sensitivity to assigning a two-factor interaction. Integer counts with no resampling."""
from collections import Counter
import gzip,json
from pathlib import Path

DIR=Path(__file__).resolve().parents[1]/'data'/'encoding'
COLUMNS=[r+'.'+a for r in ('f1','n1','n4') for a in ('B','M0','M1','C0','C1','O0','O1')]
READINGS=('B','M','C','O')
SCOPES=('common','by_pair','by_request')
TYPES=('separate','joint')
SETTINGS=('saliency3','spatial3','saliency7')
N=1488


def square(cells):
    """Return total, relative gain and interaction for one grade square."""
    b,m,c,o=cells
    assert all(type(x)==int and x in (0,1) for x in cells)
    amount=(m-b,o-c)
    count=(c-b,o-m)
    d=m-c
    inter=o-m-c+b
    assert d==amount[0]-count[0]==amount[1]-count[1]
    assert d-inter==amount[0]-count[1] and d+inter==amount[1]-count[0]
    assert (min(amount)-max(count),max(amount)-min(count))==(d-abs(inter),d+abs(inter))
    return o-b,d,inter


def profile(group,values):
    """One shared allocation weight per block, chosen after observing its outcomes."""
    assert len(values)==len(group) and group
    impact,score,interaction=zip(*values)
    h,d,i=map(sum,(impact,score,interaction))
    sums=Counter()
    for u,v in zip(group,interaction,strict=True):sums[u]+=v
    radius=dict(common=abs(i),by_pair=sum(map(abs,sums.values())),by_request=sum(map(abs,interaction)))
    assert 0<=radius['common']<=radius['by_pair']<=radius['by_request']
    return dict(total=h,d=d,interaction=i,coefficient_first=d-i,count_first=d+i,
                ranges={k:[d-w,d+w] for k,w in radius.items()})


def two_widths(group,low,high):
    assert len(group)==len(low)==len(high)>0
    x=profile(group,low)
    y=profile(group,high)
    z=profile(group,[tuple(b-a for a,b in zip(u,v,strict=True)) for u,v in zip(low,high,strict=True)])
    assert z['d']==y['d']-x['d']
    free={}
    for k in SCOPES:
        l1,l2=x['ranges'][k]
        h1,h2=y['ranges'][k]
        m1,m2=z['ranges'][k]
        assert h1-l2<=m1<=m2<=h2-l1
        free[k]=[h1-l2,h2-l1]
    robust={k:x['ranges'][k][1]<0<y['ranges'][k][0] for k in SCOPES}
    assert list(robust.values())==sorted(robust.values(),reverse=True)
    return dict(low=x,high=y,change=z,independent_change=free,strict_reversal=robust)


def block(z,order,layout,grade):
    assert layout in TYPES and grade in ('score','exact')
    assert z['name']=='eztrain'+order[-1] and order in SETTINGS
    assert z['groups']==186 and z['columns']==COLUMNS+['full','one0','one1']
    rows=z['examples']
    assert len(rows)==N
    costs={r:[] for r in ('f1','n1','n4')}
    raw={r:[] for r in costs}
    group=[]
    for i,x in enumerate(rows):
        assert (x['group'],x['display'],x['prompt'])==(i//8,i//4%2,i%4)
        s=x['slot']
        assert type(s)==int and s in (0,1)
        u=x['results'][order[:-1]][layout][grade]
        assert len(u)==24
        group.append(x['group'])
        for t in costs:
            arms=[u[COLUMNS.index(t+'.'+q+('' if q=='B' else str(s)))] for q in READINGS]
            raw[t].append(arms)
            costs[t].append(square(arms))
    arm_totals={k:dict(zip(READINGS,map(sum,zip(*z)),strict=True)) for k,z in raw.items()}
    out={t:two_widths(group,costs[t],costs['n4']) for t in ('f1','n1')}
    assert out['f1']['high']==out['n1']['high']
    for k,entry in arm_totals.items():
        stats=out[k]['low'] if k!='n4' else out['f1']['high']
        b,m,c,o=entry.values()
        assert stats['total']==o-b and stats['d']==m-c and stats['interaction']==o-m-c+b
        assert stats['coefficient_first']==2*m-o-b and stats['count_first']==o+b-2*c
        assert stats['ranges']['common']==[min(m-b,o-c)-max(c-b,o-m),max(m-b,o-c)-min(c-b,o-m)]
    return dict(counts=arm_totals,**out)


def evaluate(directory=DIR):
    inputs={m:json.loads(gzip.decompress((directory/('eztrain'+m+'.json.gz')).read_bytes())) for m in '37'}
    for r,s in zip(inputs['3']['examples'],inputs['7']['examples'],strict=True):
        for k in ('group','display','prompt','slot','annotated'):assert r[k]==s[k]
    assert sum(x['slot']!=x['annotated'] for x in inputs['3']['examples'])==16
    return dict(pairs=186,questions=N,misses=16,grades={grade:{
        arm:{layout:block(inputs[arm[-1]],arm,layout,grade) for layout in TYPES} for arm in SETTINGS}
        for grade in ('score','exact')})


if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2,allow_nan=False))


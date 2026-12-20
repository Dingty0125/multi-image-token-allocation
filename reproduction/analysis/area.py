"""Recompute coverage and reassignment tables from sums over sites. No images or weights required."""
from argparse import ArgumentParser
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
from math import fsum,sqrt,comb,isclose
import json,gzip
from .plateau import history

DATA=Path(__file__).resolve().parents[1]/'data'/'area.json.gz'


def load(path=DATA):
    return json.loads(gzip.decompress(path.read_bytes()))


def eq(a,b):
    assert isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),(a,b)


def report(t):
    n=t['images']
    assert n==372 and t['grid']==[24,16] and t['within']==n-t['sizes'].get('1',0)==347
    assert sum(int(k)*v for k,v in t['sizes'].items())==n
    assert set(t['summaries'])=={'192','336'}
    rank,u,_=history(*t['grid'])
    assert tuple(t['prefix'])==rank[:u] and u==123
    p,r=rank[:u],rank[u:]
    hashed=sorted(r,key=lambda i:(sha256(f'261270|{i}'.encode('ascii')).digest(),i))
    area=t['area']
    assert len(area)==384 and all(0<=q<=n for q in area)
    eq(fsum(area),n)
    fixed=fsum(area[i] for i in p)/n
    values=sorted(area[i]/n for i in r)
    M=len(values)
    z=values.count(0)
    mu=fsum(values)/M
    out={}
    for size,q in t['summaries'].items():
        k=int(size)
        m=k-u
        assert set(q)=={'G','J','A3','A7'}
        a=set(rank[:k])
        zero=all(area[i]==0 for i in r[:m])
        low=fixed+fsum(values[:m])
        high=fixed+fsum(values[M-m:])
        expect=fixed+m*mu
        sd=sqrt(m*(M-m)*fsum((x-mu)**2 for x in values)/(M*(M-1)))
        totals=comb(M,m)
        minima=comb(z,m)
        chance=float(Fraction(minima,totals)) if zero else None
        rows={}
        for label,s in q.items():
            assert set(s)=={'selected','joint','within'}
            f,b=s['selected'],s['joint']
            assert len(f)==len(b)==384 and sum(f)==k*n
            assert all(type(x) is int and 0<=x<=n for x in f)
            assert all(0<=x<=min(y+1e-12,t0+1e-12) for x,y,t0 in zip(b,f,area,strict=True))
            for i in p:
                assert f[i]==n
                eq(b[i],area[i])
            if label in ('G','J'):
                sites=a if label=='G' else set(p)|set(hashed[:m])
                assert [int(i in sites)*n for i in range(384)]==f
                for i in range(384):eq(b[i],area[i] if i in sites else 0)
            own=fsum(b)/n
            donor=(fsum(x*y for x,y in zip(f,area,strict=True))-fsum(b))/(n*(n-1))
            same,other=(v/t['within'] for v in s['within'])
            assert all(-1.e-12<=v<=1+1.e-12 for v in [own,donor,same,other])
            if label in ('G','J'):
                eq(own,donor);eq(same,other)
                assert low-1e-12<=own<=high+1e-12
            rows[label]=dict(own=own,donor=donor,gap=own-donor,within=same,within_donor=other,
                             within_gap=same-other,replaced=sum(n-f[i] for i in a)/n)
        if zero:eq(rows['G']['own'],low)
        for row in rows.values():
            row['marginal']=row['donor']-rows['G']['own']
            row['within_marginal']=row['within_donor']-rows['G']['within']
        out[size]=dict(common=dict(fixed=fixed,expected=expect,lower=low,upper=high,sd=sd),
                       zero_sites=z,total_masks=totals,zero_masks=minima,fraction_equal_G=chance,observed=rows)
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions for validation')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    args=p.parse_args()
    print(json.dumps(report(load(args.data)),indent=2,allow_nan=False))

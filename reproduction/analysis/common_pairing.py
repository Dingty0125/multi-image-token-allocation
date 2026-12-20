"""An illustrative homogeneous-pair probability with simultaneous bounds for any common probability."""
import argparse
from math import isclose,isfinite
import json
from pathlib import Path
from . import arrival_inputs as inp

P=.7
CELLS=tuple(r+'.'+g for r in ('3','7','s') for g in ('ratio','one'))
LIMITS=('est','sim_lo','sim_hi','adverse','favorable','adverse_any','favorable_any')


def mix(h,m,p):
    assert isfinite(p) and 0<=p<=1
    z={k:p*h[k]+(1-p)*m[k] for k in LIMITS}
    assert all(isfinite(t) for t in z.values())
    assert z['sim_lo']<=z['est']<=z['sim_hi']
    assert z['adverse_any']<=z['adverse']<=z['est']+1e-12
    assert z['favorable_any']>=z['favorable']>=z['est']-1e-12
    return z


def zero(h,m):
    """Record the roots in the probability domain, including constant functions."""
    assert isfinite(h) and isfinite(m)
    if h==m:return 'all' if h==0 else None
    p=-m/(h-m)
    if min(h,m)<=0<=max(h,m):
        assert 0<=p<=1 and abs(h*p+m*(1-p))<1e-12
        return p
    return None


def evaluate(z):
    assert z['panel']=='window'
    result={}
    for key,panel in z['panels'].items():
        family=panel['pairing']
        assert len(family['simultaneous'])==60
        out={}
        for cell in CELLS:
            v=panel['eligible'][cell]
            arms=[]
            for c in ('H','M'):
                name=cell+'.'+c+'-short'
                assert name in family['simultaneous']
                row=family['scores'][name]
                assert abs(v[c]-v['short']-row['est'])<1.e-12
                assert isclose(sum(family['totals'][name])/sum(family['group_mass']),row['est'],abs_tol=1.e-12)
                arms.append(row)
            h,m=arms
            check=mix(h,m,P)
            assert abs(check['est']-(P*v['H']+(1-P)*v['M']-v['short']))<1e-12
            out[cell]=dict(fraction=P,shared=P*v['H']+(1-P)*v['M'],short=v['short'],
                           h=h['est'],m=m['est'],zero=zero(h['est'],m['est']),contrast=check)
        result[key]=out
    return result


def report(root=inp.DATA):
    return evaluate(inp.report('window',root))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=inp.DATA)
    print(json.dumps(report(p.parse_args().data),allow_nan=False))

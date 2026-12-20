"""Common successful integer choices, with arbitrary grades on flagged calls."""
from itertools import groupby
import gzip
import json
from . import dense_case as case


def agreement(x,y):
    """Require one and the same coordinate. Values are (observed success, flag)."""
    assert x.keys()==y.keys() and x and all(p in (False,True) and q in (False,True)
            for run in (x,y) for p,q in run.values())
    def allowed(v):
        success={j for j,(hit,_) in v.items() if hit}
        flags={j for j,(_,flag) in v.items() if flag}
        return success-flags,success,success|flags
    possible = [sorted(a&b) for a,b in zip(allowed(x),allowed(y),strict=True)]
    assert set(possible[0])<=set(possible[1])<=set(possible[2])
    return dict(zip(('forced','observed','possible'),possible,strict=True))


def ranges(seq,step=1):
    assert step>0 and list(seq)==sorted(set(seq))
    items=[]
    for _,group in groupby(enumerate(seq),lambda a:a[1]-step*a[0]):
        z=[j for i,j in group]
        items.append([z[0],z[-1]])
    assert list(seq)==[i for a,b in items for i in range(a,b+1,step)]
    return items


def project(k,arm,grade,points,zeros):
    ix=case.GRADES[grade]
    def take(row):
        r,s=row[:2]
        return r==k//2 and (zeros or 0<s<384) if arm=='M' else s==192
    assert arm in ('M','C') and k in (96,384) and type(zeros) is bool
    result={}
    for row in points:
        if not take(row):continue
        r,s,a,b,_,_,_,_,cap,_,tie=row
        j=s if arm=='M' else (384*r)//k
        assert j not in result
        result[j]=((a,b,max(a,b))[ix],int(cap or tie))
    assert sorted(result)==list(range(0 if zeros else 1,385 if zeros else 384)) if arm=='M' else (
            sorted(result)==list(range(384//k,384,384//k)))
    return result


def study(anon):
    base=case.analyze(anon)
    result={}
    for grade,g in base['grades'].items():
        both=result[grade]={}
        for k in case.WIDTHS:
            for arm in ('M','C'):
                for zeros in ([False,True] if arm=='M' else [False]):
                    joint=[]
                    step=1 if arm=='M' else 384//k
                    name=f'{arm}{k}'+('.including_suppression' if zeros else '')
                    entry=both[name]={'step':step}
                    for layout in case.LAYOUTS:
                        rows=anon['runs'][layout][str(k)]
                        points=project(k,arm,grade,rows,zeros)
                        old=g[layout]['widths'][str(k)][arm]
                        keep=set(points)
                        hits=sorted(j for j,(ok,_) in points.items() if ok)
                        flags=sorted(j for j,(_,flag) in points.items() if flag)
                        assert hits==sorted(keep.intersection(old['pass_at']))
                        assert flags==sorted(keep.intersection(old['flagged']))
                        entry[layout]=dict(actions=len(keep),hits=len(hits),
                            successes=ranges(hits,step),flags=flags,
                            clear_hits=len(set(hits)-set(flags)))
                        joint.append(points)
                    lower=agreement(*joint)
                    entry['shared']={t:dict(n=len(v),intervals=ranges(v,step)) for t,v in lower.items()}
                    if (arm,k) in (('M',96),('C',384)):
                        status='suppression_included' if zeros else 'positive'
                        for field,key in [('success','observed'),('clear_success','forced')]:
                            assert [j for width,j in g[status][field] if width==k]==lower[key]
    return result


def main():
    if not __debug__:raise RuntimeError('enable checks')
    data=json.loads(gzip.decompress(case.DATA.read_bytes()))
    print(json.dumps(study(data),indent=2,allow_nan=False))


if __name__=='__main__':
    main()

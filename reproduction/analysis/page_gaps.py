"""Descriptive margins at each usable native page cutoff. Equal weight per distinct request."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from . import document_reuse as src


def summarize(entries):
    if not entries:return dict(questions=0,ties=0)
    ordered=sorted(entries)
    n=len(ordered)
    assert all(math.isfinite(v) and v>=0 for v in ordered)
    return dict(questions=n,ties=ordered.count(0.),minimum=ordered[0],
                p05=ordered[math.ceil(n/20)-1],median=median(ordered),
                p95=ordered[math.ceil(19*n/20)-1],maximum=ordered[-1])


def distribution(docs):
    rows={k:{s:[] for s in ('all','short','full','touches_tail','away_from_tail')}
          for k in range(1,6)}
    n=0
    for e in docs:
        m=len(e['pixel'])
        short=m%4!=0
        for values in e['scores']:
            assert m==len(values)>=4 and all(math.isfinite(x) for x in values)
            rank=sorted(range(m),key=lambda j:(-values[j],j))
            n+=1
            for k,t in rows.items():
                if m<=k:continue
                i,j=rank[k-1:k+1]
                gap=values[i]-values[j]
                assert gap>0 or (gap==0 and i<j)
                t['all'].append(gap)
                t['short' if short else 'full'].append(gap)
                if short:
                    t['touches_tail' if max(i,j)>=m-m%4 else 'away_from_tail'].append(gap)
    result={}
    for k,t in rows.items():
        assert len(t['all'])==len(t['short'])+len(t['full'])
        assert len(t['short'])==len(t['touches_tail'])+len(t['away_from_tail'])
        result[str(k)]=dict(no_boundary=n-len(t['all']),**{g:summarize(q) for g,q in t.items()})
    return dict(queries=n,cutoffs=result)


def report(root=src.data.DATA):
    obj=src.read(root)
    out={k:distribution(obj[k]) for k in src.PANELS}
    assert sum(s['queries'] for s in out.values())==2393
    assert sum(s['cutoffs']['1']['short']['questions'] for s in out.values())==1435
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=src.data.DATA)
    print(json.dumps(report(p.parse_args().data),allow_nan=False))

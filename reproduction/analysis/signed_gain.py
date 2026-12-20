"""Check the 7B high-width sign bounds by two counting inequalities, without optimization."""
from collections import Counter
from itertools import combinations
import gzip,json
from pathlib import Path
from . import grade_reports as data


def proof(rows,witness=None):
    totals=Counter()
    assert len(rows)==1488
    for i in range(0,len(rows),8):
        seq=rows[i:i+8]
        numbers=Counter((b,o) for b,m,c,o in seq)
        z,y,w,x=[numbers[j//2,j%2] for j in range(4)]
        m=sum(r[1] for r in seq);c=sum(r[2] for r in seq)
        om=sum(r[3]*r[1] for r in seq)
        bc=sum(r[0]*r[2] for r in seq)
        bm=sum(r[0]*r[1] for r in seq)
        oc=sum(r[3]*r[2] for r in seq)
        mc=sum(r[1]*r[2] for r in seq)
        d=sum((1-b)*o*(p-q) for b,p,q,o in seq)
        left=sum(p*b*o+q*int(bool(b or o)) for b,p,q,o in seq)
        right=sum((p-q)*b*(1-o) for b,p,q,o in seq)
        assert -d+om+bc==left<=min(m,x)+min(c,8-z)
        assert d+bm-om-bc+oc==right<=min(m,w)-max(0,c-8+w)
        totals.update(BM=bm,OM=om,BC=bc,OC=oc,MC=mc,success_M_11=min(m,x),
                      success_C_outside_00=min(c,8-z),success_M_10=min(m,w),forced_C_10=max(0,c-8+w),
                      G=y,D=d)
    p=totals
    p['floor']=p['OM']+p['BC']-p['success_M_11']-p['success_C_outside_00']
    p['ceiling']=p['success_M_10']-p['forced_C_10']-p['BM']+p['OM']+p['BC']-p['OC']
    assert p['floor']<=p['D']<=p['ceiling']
    if witness is not None:
        def joint(v):
            return tuple(Counter((r[i],r[j]) for r in v) for i,j in combinations(range(4),2))
        for name,example in zip(('floor','ceiling'),witness,strict=True):
            proposed=[]
            for j,t in enumerate(example['table']):
                q=rows[8*j:8*j+8]
                alt=[(i//8,i//2%2,i%2,i//4%2) for i,n in enumerate(t) for _ in range(n)]
                assert len(alt)==len(q)==8
                assert Counter((b,o) for b,m,c,o in alt)==Counter((b,o) for b,m,c,o in q)
                assert list(map(sum,zip(*alt)))==list(map(sum,zip(*q)))
                proposed.extend(alt)
            assert joint(proposed)==joint(rows)
            assert proof(proposed)['D']==example['value']==p[name]
    return dict(p)


def run():
    rows,=[r for grade,ex,level,r in data.take('7') if (grade,ex,level)==('score','original','n4')]
    path=Path(__file__).resolve().parents[1]/'data'/'switches'/'signed-gain.json.gz'
    witness=json.loads(gzip.decompress(path.read_bytes()))
    return proof(rows,witness)


if __name__=='__main__':
    if not __debug__:raise ValueError('requires assertions')
    print(json.dumps(run(),sort_keys=True))

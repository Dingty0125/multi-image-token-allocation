"""Check the pair projection on the earlier receipt comparison, with B,O,M,C."""
from functools import lru_cache
import unittest

from analysis import grade_reports as data
from analysis import success_margins as old
import pair_limits


@lru_cache(maxsize=None)
def compare(hist):
    n=old.margins(hist,2)
    b,o,m,c,bo,bm,bc,om,oc,mc=n[4:]
    assert n[3]==bo and sum(n[:2])+b==sum(n[:4]) and n[1]+bo==o
    bounds=pair_limits.projections(n[:4],m,c,bm,om,bc,oc,mc,counts=True)
    lo,hi=bounds["difference"]
    interval=(om-oc-hi,om-oc-lo)
    values=[]
    for count,x,y,*_ in old.paired(hist):
        assert count==n[1]
        values.append(x-y)
    assert interval==(min(values),max(values))
    return tuple(map(int,interval))


def check():
    out={}
    for model in ("3","7"):
        for grade,layout,level,rows in data.take(model):
            key=".".join((model,grade,layout,level))
            pooled=compare(old.counts(rows))
            groups=[compare(old.counts(rows[i:i+8])) for i in range(0,len(rows),8)]
            assert len(groups)==186 and key not in out
            by_pair=tuple(map(sum,zip(*groups,strict=True)))
            assert pooled[0]<=by_pair[0]<=by_pair[1]<=pooled[1]
            out[key]=dict(paired=list(pooled),groups=list(by_pair))
    return out


class PooledReceipts(unittest.TestCase):
    def test_reference_projection(self):
        out=check()
        self.assertEqual(len(out),24)
        self.assertEqual(out["7.score.original.n4"]["paired"],[-79,26])
        self.assertEqual(out["7.score.original.n4"]["groups"],[-21,-18])


if __name__=="__main__":
    unittest.main()

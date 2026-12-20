"""Enumerate the choices behind the paired path comparison, including arbitrary flagged answers."""
import unittest
from itertools import product
try:
    import numpy as np
    from analysis import matched_gaps as q
    from analysis import mixed as m
except ModuleNotFoundError:
    np=None


def common(x,n):
    return [sum((x[2*s][i]-x[2*s+1][i]) for i,s in enumerate(t))
            for t in product((0,1),repeat=n)]


def independent(x,n):
    return [sum((x[2*t[2*i]][i]-x[2*t[2*i+1]+1][i]) for i in range(n))
            for t in product((0,1),repeat=2*n)]


def spread(values):
    return [min(values),max(values)]


@unittest.skipIf(np is None,'NumPy required for matched paths')
class MatchedGaps(unittest.TestCase):
    def test_two_requests(self):
        for tuple8 in product((0,1),repeat=8):
            x=[tuple8[2*i:2*i+2] for i in range(4)]
            r=q.compare(*x)
            t=common(x,2)
            self.assertEqual(r['coupled'],spread(t))
            self.assertEqual(r['independent'],spread(independent(x,2)))
            self.assertEqual([r['direct_net'],r['split_net']],[t[0],t[-1]])
            self.assertEqual(r['bound'],sum(s!=u for s,u in zip(tuple8[:4],tuple8[4:])))
            self.assertEqual(r['shared_sign'],1 if min(t[0],t[-1])>0 else -1 if max(t[0],t[-1])<0 else 0)
            self.assertEqual(r['coupled_flags'],r['coupled'])

    def test_flagged_trace_regrading(self):
        for values in product((0,1),repeat=4):
            x=[[v] for v in values]
            for flags in product((0,1),repeat=4):
                options=list(product(*[(0,1) if flag else (v,) for flag,v in zip(flags,values,strict=True)]))
                r=q.compare(*x,flags=[[f] for f in flags])
                d=[a-b for a,b,_,_ in options]
                s=[a-b for _,_,a,b in options]
                self.assertEqual(r['direct_flags'],spread(d))
                self.assertEqual(r['split_flags'],spread(s))
                self.assertEqual(r['coupled_flags'],spread(d+s))

    def test_select(self):
        rows=[]
        rng=np.random.default_rng(5262)
        links=m.links('mxtrain7')
        t=q.comparisons()
        for k in (96,384):
            tag=k==384
            for a in 'BO':
                seq=t[f'{k}.{a}SG-{a}SS']
                self.assertEqual(seq[2],('n4' if tag else 'n1','SG',a))
                self.assertEqual(seq[3],('n4' if tag else 'n1','SS',a))
        self.assertEqual(len(t),16)
        self.assertTrue(all(('one' not in k and 'only' not in k) for k in t))
        for i in range(1488):
            rec={k:rng.integers(0,2,len(m.COLS)).tolist() for k in m.FIELDS}
            rec.update(slot=int(i%3==0),annotated=int((i+1)%3==0),changes={})
            for f in ('score','exact','cap'):
                drift=[]
                for v in m.DIRECT:
                    k,tail=v.split('.',1)
                    w=('n1' if k=='96' else 'n4')+'.'+tail
                    drift.append(int(rec[f][m.INDEX[v]]!=rec[f][m.INDEX[w]]))
                rec['changes'][f]=drift
            rows.append(rec)
        z=dict(name='mxtrain7',examples=rows,links=links)
        out=q.reader(z)
        self.assertEqual(len(out['score']),16)
        vals=out['score']['7.96.BSG-OSG']
        self.assertEqual(vals['split'],[sum(r['score'][m.INDEX[('n1.GS.'+s if r['slot'] else 'n1.SG.'+t)]]
                                           for r in rows) for s,t in [('B','B'),('O1','O0')]])
        rows[1]['changes']['score'][0]^=1
        with self.assertRaises(AssertionError):q.reader(z)

    def test_counterexample(self):
        # Both implementations contribute one win. The question-wise lower endpoint is zero.
        r=q.compare([1,0],[0,0],[0,1],[0,0])
        self.assertEqual((r['shared_sign'],r['coupled'],r['bound']),(1,[0,2],2))
        # Equal shifts to both arms cancel when they run together.
        r=q.compare([1],[1],[0],[0])
        self.assertEqual((r['coupled'],r['independent']),([0,0],[-1,1]))
        with self.assertRaises(ValueError):q.compare([2],[1],[1],[0])

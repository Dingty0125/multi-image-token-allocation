"""Compare threshold bounds with direct fractional grades and exhaustive completions."""
import itertools
import random
import unittest
import numpy as np
from analysis import onset_votes as v


def grade(b,m,c,o):
    return sum((int(m>=t)-int(c>=t)) for t in range(b+1,o+1))


class Votes(unittest.TestCase):
    def test_all_ternary_patterns(self):
        for row in itertools.product((-1,0,1),repeat=6):
            all_terms=[]
            for a in itertools.product((0,1),repeat=row.count(-1)):
                choices=iter(a)
                b,o,l,r,m,c=[next(choices) if d==-1 else d for d in row]
                p=grade(b,l,r,o)
                q=grade(b,m,c,o)
                all_terms.append([max(0,o-b),p,q,q-p])
            self.assertEqual(v.row_range(row),[(min(x),max(x)) for x in zip(*all_terms,strict=True)])

    def test_monotone_envelope(self):
        # Vary every flagged entry on small integer scales after a nonlinear grade transform.
        rng=random.Random(799)
        for _ in range(20):
            a=np.array([rng.choices(range(11),k=8) for _ in range(17)])
            f=np.array([rng.choices([True]+[False]*4,k=8) for _ in range(17)])
            for t in (a,f):
                t[:,[4,7]]=t[:,[0,3]]
                t.shape=(-1,2,4)
            panel=v.panel((a>=5).astype(int),a,f)
            for _ in range(12):
                rule=np.array([0,*sorted(rng.choices(range(32),k=9)),31])
                x=rule[a]
                y=x.copy()
                y[f]=rng.choices(range(32),k=int(f.sum()))
                y[:,1,::3]=y[:,0,::3]
                for z,k in ((x,"envelope"),(y,"free")):
                    p,q=[sum(grade(*r.tolist()) for r in z[:,i,:]) for i in (0,1)]
                    g=int(np.maximum(z[:,0,3]-z[:,0,0],0).sum())
                    self.assertEqual([g,p,q,q-p],v.terms(z).sum(axis=0).tolist())
                    for name,value in zip(v.NAMES,(g,p,q,q-p),strict=True):
                        lo,hi=panel[k][name]
                        self.assertLessEqual(31*lo,value)
                        self.assertLessEqual(value,31*hi)

    def test_historical_votes(self):
        results=v.analyze()
        for key in ("mheval3","mheval7"):
            all_rows=results[key]["all"]
            self.assertEqual(all_rows["n"],1088)
            self.assertEqual(results[key]["disjoint"]["n"],592)
            for subset in ("all","disjoint"):
                a=results[key][subset]
                self.assertLess(a["free"]["P"][1],0)
                self.assertGreater(a["free"]["Q"][0],0)
        self.assertEqual(results["mheval7"]["all"]["free"]["change"],[46,126])
        self.assertLessEqual(results["mheval7"]["overlap"]["free"]["Q"][0],0)
        self.assertGreaterEqual(results["mheval3"]["overlap"]["free"]["P"][1],0)


if __name__=="__main__":
    unittest.main()

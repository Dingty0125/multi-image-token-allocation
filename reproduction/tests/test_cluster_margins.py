import itertools
import json
import unittest
from analysis import cluster_margins as h


def flat(bits):
    return tuple(int(x) for x in bits)


class Clusters(unittest.TestCase):
    def test_costs(self):
        for i,b in enumerate(h.g.BITS):
            one=tuple(int(i==j) for j in range(16))
            B,O,M,C=b
            self.assertEqual(h.costs(one),(B*M,O*M,B*C,O*C,M*C))

    def test_exhaustive(self):
        # Four requests in each of two clusters. Hold all four arm scores inside each
        # cluster fixed. Independently bin all 1,296 ways to place both isolated grades.
        b0,b1=flat('0011'),flat('1100')
        o0,o1=flat('0101'),flat('1100')
        masks=[b for b in itertools.product(range(2),repeat=4) if sum(b)==2]
        bins={}
        for a,b,c,d in itertools.product(masks,repeat=4):
            y=[h.g.counts(zip(b0,a,b,o0)),h.g.counts(zip(b1,c,d,o1))]
            bits=list(zip(b0+b1,o0+o1,a+c,b+d))
            key=tuple(sum(q[i]*q[j] for q in bits)
                      for i,j in itertools.combinations(range(4),2))
            diff=sum((1-v)*w*(s-t) for v,w,s,t in bits)
            bins.setdefault(key,[]).append((diff,y))
        varied=0
        for candidates in bins.values():
            mm=[q[0] for q in candidates]
            if min(mm)<max(mm):varied+=1
            y=candidates[0][1]
            for sign,expect in [(-1,min(mm)),(1,max(mm))]:
                out=json.loads(json.dumps(h.optimize(y,sign)))
                self.assertTrue(h.check(y,sign,out))
                self.assertEqual(out['value'],expect)
        self.assertGreater(varied,0)

    def test_damaged(self):
        y=[h.g.counts([(0,0,1,1),(0,1,0,0),(1,1,1,1),(1,0,0,0)])]
        valid=h.optimize(y,-1)
        for k,z in [('denominator',0),('value',13),('bound',-11),('price',[0,0,0]),
                    ('slack',1),('table',[[0]*16])]:
            with self.assertRaises(AssertionError):h.check(y,-1,{**valid,k:z})

    def test_ambiguity(self):
        # Odd and even parity on B,O,M with C=1-M. Two copies of the same
        # four rows demonstrate sign reversal even after group scores are disclosed.
        groups=[]
        for s in (0,1):
            t=h.g.counts((b,b^o^s,1-(b^o^s),o) for b,o in itertools.product(range(2),repeat=2))
            groups.append((t,t))
        self.assertEqual(h.g.margins(h.total(groups[0]),2),h.g.margins(h.total(groups[1]),2))
        self.assertEqual([h.fixed(t) for t in groups[0]],[h.fixed(t) for t in groups[1]])
        self.assertEqual([h.optimize(groups[0],s)['value'] for s in (-1,1)],[-2,2])

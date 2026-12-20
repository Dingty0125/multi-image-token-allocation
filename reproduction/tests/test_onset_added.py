"""Verify extrema by explicit simultaneous completions, then reachable numerator and denominator pairs."""
from functools import lru_cache
from itertools import product
from fractions import Fraction
import unittest
from analysis import onset_added as f


@lru_cache(None)
def brute(q,p,native):
    shared=(0,3,4,7) if native else (4,7)
    where=tuple(i-8 if i>=8 and i-8 in shared else i for i in range(16))
    free=sorted({i for i,s in zip(where,q+p,strict=True) if s=="?"})
    result=set()
    for choice in product("01",repeat=len(free)):
        values=dict(zip(free,choice))
        bits="".join(values.get(k,s) for k,s in zip(where,q+p,strict=True))
        a,b=bits[:8],bits[8:]
        if a!="00110101" or a==b:
            outcome=0
        elif (b[2],b[3],b[5],b[7])!=("1","1","1","1"):
            outcome=1
        elif b=="00110111":
            outcome=4
        elif b in ("01110101","01110111"):
            outcome=3
        else:
            outcome=2
        result.add(outcome)
    return frozenset(result)


def dynamic(cases,k):
    reachable={(0,0)}
    for v in cases:
        if v=={0}:continue
        new={(int(event>=k),int(event>0)) for event in v}
        reachable={(n+a,d+b) for n,d in reachable for a,b in new}
    ds=[d for _,d in reachable]
    margins=[2*n-d for n,d in reachable]
    return reachable, [min(ds),max(ds)], [min(margins),max(margins)]


class TestAdded(unittest.TestCase):
    def test_categorical(self):
        for b in product("01",repeat=8):
            p="".join(b)
            q="00110101"
            if q[4]==p[4] and q[7]==p[7]:
                self.assertEqual({f.event(q,p)},brute(q,p,False))
        self.assertEqual(f.event("00110101","10110101"),2)
        self.assertEqual(f.event("00110101","10110111"),2)
        self.assertEqual(f.event("00110101","10010111"),1)
        self.assertEqual(f.event("00110101","01110111"),3)
        self.assertEqual(f.event("00110101","00110111"),4)

    def test_denominator(self):
        self.assertIsNone(f.limits([{0,1},{0,3}],3)["share"])
        self.assertEqual(f.limits([{1,2},{0,1,3},{2}],3)["share"],[[0,3],[1,3]])

    def test_aggregate(self):
        before=f.o.before(f.o.load(f.o.DATA/"rktrain3.json.gz"))
        now=f.results.validated(f.o.load(f.o.DATA/"oitrain3.json.gz"),before)
        actual=f.analyze()
        for path in ("fixed","native"):
            rows=f.results.observations(now,before,path)
            for grade in ("score","literal"):
                for cohort in ("original","all","reverse"):
                    subset=[r for r in rows if cohort!="original" or r["history"]["score"]=="00110101"]
                    directions=("PR","QR") if cohort=="reverse" else ("QR","PR")
                    def flagged(c):
                        return "".join("?" if t=="1" or z=="1" else v
                                       for v,t,z in zip(c[grade],c["tie"],c["cap"],strict=True))
                    options=[]
                    for r in subset:
                        one,two=[flagged(r[k]) for k in directions]
                        ok=brute(one,two,path=="native")
                        self.assertEqual(ok,f.possible(one,two,path=="native"))
                        options.append(ok)
                    for metric,k in (("U",2),("A",3),("J",4)):
                        record=actual[path][grade][cohort][metric]
                        points,lost,margin=dynamic(options,k)
                        self.assertEqual(lost,record["lost"])
                        self.assertEqual(margin,record["margin"])
                        self.assertGreater(lost[0],0)
                        fractions=[Fraction(x,y) for x,y in points]
                        for z,t in zip(record["share"],[min(fractions),max(fractions)],strict=True):
                            self.assertIn(tuple(z),points)
                            self.assertEqual(Fraction(*z),t)
                for metric in ("U","J"):
                    z=actual[path][grade]
                    lo=Fraction(*z["all"][metric]["share"][0])
                    hi=Fraction(*z["reverse"][metric]["share"][1])
                    self.assertEqual(lo>hi,path=="fixed" or metric=="J")
                    self.assertGreater(lo,Fraction(1,2) if metric=="U" else Fraction(1,3))


if __name__=="__main__":unittest.main()

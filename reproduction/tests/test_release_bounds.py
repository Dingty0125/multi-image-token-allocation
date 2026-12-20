"""Compare the data release against exhaustive permutations on tiny panels."""
from fractions import Fraction as F
from itertools import permutations,product
import json
import random
import unittest
import overlap_audit as a
import release_bounds as b


def oracle(x,y):
    # Explicit threshold integration, retaining the same matched pair for all t.
    def cost(r,s):
        values=sorted(set([0,1,*r,*s]))
        z=F(0)
        for v,w in zip(values,values[1:]):
            d,m,c,o=(int(k>=w) for k in r)
            e,l,t,u=(int(k>=w) for k in s)
            if o>d and u>e:z+=(w-v)*(l-t-m+c)
        return z
    n=len(x)
    cc=[[cost(r,s) for s in y] for r in x]
    ys={}
    for p in permutations(range(n)):
        count=sum(x[i][3]>x[i][0] and y[j][3]>y[j][0] for i,j in enumerate(p))
        val=sum(cc[i][j] for i,j in enumerate(p))
        ys.setdefault(count,[]).append(val)
    return {k:(min(t),max(t)) for k,t in ys.items()}


class Count(unittest.TestCase):
    def test_all_counts(self):
        rng=random.Random(344)
        for step in (1,3,5):
            vals=list(product([F(i,step) for i in range(step+1)],repeat=4))
            for n in range(1,7):
                for _ in range(20):
                    x,y=(rng.choices(vals,k=n) for _ in range(2))
                    expected=oracle(x,y)
                    low,high=[[row for row in side if row[3]>row[0]] for side in (x,y)]
                    js=list(range(max(0,len(low)+len(high)-n),1+min(len(low),len(high))))
                    self.assertEqual(list(sorted(expected)),js)
                    self.assertEqual(dict(zip(js,b.conditional(low,high,js),strict=True)),expected)
                    target=sum(r[3]>r[0] and s[3]>s[0] for r,s in zip(x,y,strict=True))
                    for code in ("U","F","K"):
                        if code=="U":use=js
                        if code=="F":use=[j for j in js if bool(j)==bool(target)]
                        if code=="K":use=[target]
                        z=json.loads(json.dumps(b.pack(x,y,code)))
                        lo,hi=b.group(z,code)[2:]
                        self.assertEqual((lo,hi),(min(expected[j][0] for j in use)/n,
                                                  max(expected[j][1] for j in use)/n))

    def test_zero_negative_and_extreme_counts(self):
        z=(1,0,0,1)
        x=(0,1,0,1)
        y=(0,0,1,1)
        for left,right in [([z],[z]),([x,z],[z,z]),([x,z],[z,y]),([x,x],[y,y])]:
            t=b.pack(left,right,"K")
            self.assertEqual(b.group(t,"K")[2:],(F(-t["common_count"]*2,len(left)),)*2)
        for m in ([[0,0],[0,0]],[[-9,-2],[-7,-6]],[[5,1],[9,1]]):
            self.assertEqual(b.fixed(m,2,2,1),(min(map(min,m)),max(map(max,m))))
            self.assertEqual(b.fixed(m,2,2,2),a.extrema(m))

    def test_fractional_count_and_overlap(self):
        h=F(1,2)
        x=[(0,1,0,1),(0,0,0,h)]
        y=[(0,0,0,h),(0,0,0,0)]
        self.assertEqual(b.group(b.pack(x,y,"K"),"K")[2:],(F(-1,4),0))
        self.assertEqual(a.one_group(x,y,"bo")[1]["P"],(F(-1,4),)*2)
        self.assertEqual(a.one_group(x,y[::-1],"bo")[1]["P"],(0,0))
        low=[(0,h,0,h)]
        high=[(h,1,h,1)]
        s=b.pack(low,high,"K")
        self.assertEqual(s["common_count"],1)
        self.assertEqual(a.common(*low,*high),0)
        self.assertEqual(b.group(s,"K")[2:],(0,0))

    def test_discard_and_reorder(self):
        v=F(1,2)
        left=[(0,1,0,v),(0,0,0,0)]
        right=[(0,0,1,1),(1,0,1,0)]
        for code in ("U","F","K"):
            z=b.pack(left,right,code)
            self.assertEqual(z,b.pack([(0,v,0,v),(1,1,1,0)],[(0,0,1,1),(0,1,0,0)],code))
            self.assertEqual(z,b.pack(left[::-1],right[::-1],code))
            self.assertEqual(z["high"],{"labels":[1,0,0]})
            if code=="U":self.assertEqual(z,b.pack(left,right[::-1],code))
        self.assertNotEqual(b.pack(left,right,"K"),b.pack(left,right[::-1],"K"))

    def test_released_example(self):
        data=[("g",str(i),j,0,i,1,j-i) for i in (0,1) for j in (0,1) if j-i>=0]
        rows=[("g","key",1,0,0,1,1),("g","key",2,0,1,0,1)]
        for mode in ("U","F","K"):
            z=b.build(rows,"full",mode)
            w=json.dumps(z)
            self.assertNotIn("key",w)
            self.assertEqual(b.evaluate(json.loads(w))["S"],(2,2))
        with self.assertRaises(ValueError):b.build(data,"none","K")

    def test_bad_disclosures(self):
        for release in ("U","F","K"):
            ok=b.pack([(0,1,0,1)],[(0,0,1,1)],release)
            invalid=[dict(ok,n=0),dict(ok,uid="x"),dict(ok,low={"labels":[0,0,-1]}),
                     dict(ok,low={"labels":[True,0,0]}),dict(ok,high={"gains":[["0","0","1","1/2"]]}),
                     dict(ok,high={"gains":[["1","0","0","0"]]})]
            if release=="F":invalid.extend([dict(ok,any_common=1),dict(ok,any_common=False)])
            if release=="K":invalid.extend([dict(ok,common_count=0),dict(ok,common_count=True)])
            for bad in invalid:
                with self.assertRaises(ValueError):b.group(bad,release)


if __name__=="__main__":unittest.main()

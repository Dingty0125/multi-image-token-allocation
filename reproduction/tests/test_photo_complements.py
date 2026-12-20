"""Exercise the complementary-answer estimand without opening any data."""
from itertools import product
from random import Random
import unittest

from analysis import photo_complements as pc


class PhotoComplements(unittest.TestCase):
    def test_logical_grades_and_free_calls(self):
        rng=Random(422)
        for n in (2,4):
            for _ in range(160):
                x=[[rng.randrange(2) for _ in range(6)] for i in range(n)]
                f=[[0]*6 for _ in range(n)]
                slots=rng.sample(list(product(range(n),range(6))),rng.randrange(8))
                for i,j in slots:f[i][j]=1
                bits,candidates=pc.collapse(list(zip(x,f)))
                self.assertEqual(bits,tuple(int(all(t)) for t in zip(*x)))
                actual=set()
                for val in product((0,1),repeat=len(slots)):
                    a=[r[:] for r in x]
                    for (i,j),v in zip(slots,val):a[i][j]=v
                    actual.add(tuple(min(t) for t in zip(*a)))
                self.assertEqual(actual,set(candidates))
                outcomes=[pc.measure(v) for v in actual]
                r,_=pc.report({(9,2):list(zip(x,f))})
                self.assertEqual(r["bounds"],{key:[min(t),max(t)] for key,t in zip(pc.TERMS,zip(*outcomes))})

    def test_joint_gain_need_not_be_two_gains(self):
        a=(1,1,0,1,1,1); b=(0,1,1,1,1,0)
        packet={(0,1):[(x,(0,)*6) for x in (a,b)]}
        t,ids=pc.report(packet)
        self.assertEqual(ids,{(0,1)})
        self.assertEqual(t["all_failed"],0)
        self.assertEqual(t["counts"],dict(gain=1,P=-1,Q=1,delta=2))
        self.assertEqual((t["forward"],t["reverse"],t["movement"]),(1,0,1))
        self.assertEqual(pc.measure(a),(0,0,0,0))
        self.assertEqual(pc.measure(b),(1,0,1,1))
        no,_=pc.report({(1,0):[(a,(0,)*6)]*4})
        self.assertEqual(no["gain_pairs"],0)
        self.assertEqual(set(no["recovered"].values()),{0})
        self.assertEqual(no["bounds"]["P"],[0,0])

    def test_order_polarity_and_choices(self):
        for cues in (1,2):
            rows=[]
            for i in range(4):
                for flip in (0,1):
                    for j in range(2*cues):
                        arm=dict(score=[0]*18,tie=[0]*18,cap=[0]*18)
                        for k in [0,1,3,5,7,8,9,10,12,14,16,17]:arm["score"][k]=1
                        first=i%2 if cues==1 else j//2
                        rows.append(dict(group=i,display=flip,iteration=j,slot=(j%2)^flip,
                            preview=[1,0] if not flip else [0,1],annotated=first^flip^(j%2),primary=arm))
            a=pc.group(rows,4,cues,"primary",False)
            b=pc.group(rows,4,cues,"primary",True)
            self.assertEqual((len(a),len(b)),(8*cues,4*cues))
            for key,block in b.items():
                self.assertEqual(block,a[(*key,0)]+a[(*key,1)])
                self.assertTrue(all(z[0]==(0,1,1,1,1,1) for z in block))
            for k in ("annotated","slot"):
                rows[1][k]^=1
                with self.assertRaises(AssertionError):pc.group(rows,4,cues,"primary",True)
                rows[1][k]^=1
            with self.assertRaises(AssertionError):pc.group(rows[:-1],4,cues,"primary",False)
            rows[2]["primary"]["tie"][13]=1
            with self.assertRaises(AssertionError):pc.group(rows,4,cues,"primary",True)

    def test_grid_orientation(self):
        for neg in (0,1):
            for a,b in ((1,2),(3,3),(1,0)):
                slot=int(b<a if neg else b>a)
                indices=[4,0,3,1,12,10] if slot else [4,8,5,7,14,16]
                for i in range(18):
                    if i in (9,13,17):continue
                    bits=[0]*18
                    bits[i]=1
                    if i in (0,4,8):bits[i+9]=1
                    arm=dict(score=bits,cap=bits,tie=[0]*18)
                    row=dict(iteration=neg,slot=slot,preview=(a,b),primary=arm)
                    x=tuple(int(k==i) for k in indices)
                    self.assertEqual(pc.selected(row,"primary"),(x,x))


if __name__=="__main__":unittest.main()

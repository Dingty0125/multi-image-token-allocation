"""Mixed partners can affect ordered sites even with per-recipient page decisions fixed."""
from fractions import Fraction as F
from itertools import product
import unittest
from analysis import identical_choices as mod


def views(first=(0,0,1,1),second=(0,0,1,1)):
    return [dict(questions=[dict(large=a^flip,small=b^flip) for a,b in zip(first,second)]) for flip in (0,1)]


def sample():
    masks={k:format((1<<384)-1,'0384x') for k in mod.actions.COLUMNS}
    for i in range(4):
        for k in mod.actions.SIZES:masks[f'r{i}.'+k]=format(((1<<384)-1)<<(i*32),'0384x')
    rows=[]
    for i in range(4):
        pairs={}
        for k,v in masks.items():
            grade=float(v==masks[f'r{i^2}.b384'])
            pairs[v]=[grade,grade,2,0,int(grade),1,0,0]
        typed={v:j for j,v in enumerate(pairs)}
        rows.append(dict(calls={k:pairs[v] for k,v in masks.items()},
                         strings={k:typed[v] for k,v in masks.items()}))
    return dict(masks=masks,records=rows)


class Choices(unittest.TestCase):
    def test_identity(self):
        v=list(product((0,1),repeat=4))
        hits=0
        for a,b in product(v,v):
            flag=mod.eligibility(views(a,b))
            self.assertEqual(flag,all(s[0]==s[1] and s[2]==s[3] for s in (a,b)))
            hits+=int(flag)
        self.assertEqual(hits,16)
        t=views()
        t[1]['questions'][1]['small']^=1
        self.assertFalse(mod.eligibility(t))

    def test_cancel(self):
        y=views()
        for tag in ('S','10'):
            score,c,w=mod.compare(y,[sample(),sample()],tag)
            self.assertEqual(score,[0]*5)
            self.assertEqual((c['masks'],c['rows'],w),(0,8,0))

    def test_free(self):
        for tag in ('11','01','E'):
            score,c,w=mod.compare(views(),[sample(),sample()],tag)
            self.assertEqual(score,[F(1,2),0,F(1,2),F(-1,2),F(1,2)])
            self.assertEqual((c['grades'],c['rows'],w),(8,8,F(8)))
            self.assertEqual(mod.orient([score],[-1]),[F(-1,2),F(-1,2),0,F(-1,2),F(1,2)])
            self.assertEqual(mod.orient([score],[0]),[0]*5)

    def test_independent(self):
        t=sample()
        a,b=mod.intersections([t,t])
        self.assertEqual(a,b)
        for j in range(4):
            t['masks'][f'r{j}.b384']=format(((1<<384)-1)<<((j%2)*120),'0384x')
        a,b=mod.intersections([t,t])
        self.assertEqual(a,1536)
        self.assertEqual(a-b,480)

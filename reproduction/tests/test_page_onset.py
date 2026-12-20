"""Portable preflight for the two-page, two-start comparison."""
import unittest
from math import log
from copy import deepcopy
import numpy as np
from rerun import page_onset_check as c
from rerun.jobs import plan
from page_onset_design import layout,recipe,questions,pair_indices,TWINS,stopped


class Arguments(unittest.TestCase):
    def test_grid(self):
        for weights in (None,[[float(j//5) for j in range(768)],[float(768-j) for j in range(768)]]):
            table=layout(weights)
            for x,y in TWINS:self.assertEqual(table[x],table[y])
            for direction in range(2):
                indices=pair_indices(direction)
                positions=768 if weights else 405
                for onset in (0,9):
                    actions=recipe(list(range(18)),False)
                    early=recipe(list(range(18)),True)
                    for i,j in enumerate(indices):
                        cols=table[onset+j]
                        if weights:self.assertTrue(set(cols).issubset(range(1536)))
                        expected=192 if i<2 else 336
                        self.assertEqual(expected,sum(z//positions==direction for z in cols))
                        val=192 if i%2==0 else 336
                        self.assertEqual(val,actions[onset+j][1+direction])
                        self.assertEqual(expected if onset==9 else val,early[onset+j][1+direction])
            reverse=recipe(list(range(17,-1,-1)),False)
            self.assertEqual([x[1:] for x in actions],[x[1:] for x in reverse[::-1]])
        with self.assertRaises(ValueError):pair_indices(True)
        with self.assertRaises(AssertionError):recipe([1]*18,True)

    def test_stop(self):
        self.assertEqual(stopped([1]*31+[3],[.1]*32,[3]),(0,0,0))
        self.assertEqual(stopped([1]*32,[.1]*31+[0],[3]),(1,0,1))
        self.assertEqual(stopped([1,2],[0.,.25],[2,3]),(0,1,1))
        for ids,gaps in [([1],[.2]),([2,3],[1.,0.]),([2],[-.4]),([1,3],[1.,float("nan")]),
                          ([2],[]),([True],[0.])]:
            with self.assertRaises(AssertionError):stopped(ids,gaps,[2,3])

    def test_shared_inputs_different_grades(self):
        reps,starts,keys=questions(["A","B","A","a","C","B","C"])
        self.assertEqual(reps,[0,1,0,2,3,1,3])
        self.assertEqual(starts,[0,1,3,4])
        self.assertEqual(keys[0],keys[2])
        def values(target,text):
            r=c.grade(text,[target])
            return r["anls"],r["correct"]
        self.assertEqual(values(" AB ","aa"),(.5,0))
        self.assertEqual(values(" AB "," ab"),(1,1))
        self.assertEqual(values("none","NONE"),(0,0))
        self.assertEqual(values("Q",""),(0,0))
        self.assertEqual(values("ABC","zzc"),(0,0))
        out=[dict(pred="a",generated=2,gaps=[1,0],margin=1,capped=False)]
        self.assertEqual(c.marks(out,dict(labels=["a"]))["exact"],[1])
        self.assertEqual(c.marks(out,dict(labels=["ba"]))["score"],[.5])
        self.assertEqual(c.marks(out,dict(labels=["none"]))["tie"],[1])
        self.assertEqual(c.marks(out,dict(labels=["a"]))["first"],[0])

    def test_positions_and_coordinates(self):
        z=c.positions(False,1556)
        np.testing.assert_array_equal(z[:,15],[15]*3)
        np.testing.assert_array_equal(z[:,782],[15,46,38])
        np.testing.assert_array_equal(z[:,785],[49]*3)
        np.testing.assert_array_equal(z[:,1553],[81]*3)
        np.testing.assert_array_equal(c.positions(True,840),np.stack([np.arange(840)]*3))
        w=[list(range(768))]*2
        g=dict(plan=c.masks(w),metadata=dict(weights=w))
        v,k,p,t=c.expected(g,False)
        self.assertEqual(p.shape,(3,18,402))
        self.assertEqual(v["layers"],28)
        self.assertEqual(v["cut"],402)
        self.assertEqual(t.shape,(18,402))
        for j,a in enumerate(t):
            n=[48,192,336][(j//3)%3]
            s=[48,192,336][j%3]
            self.assertEqual(a[15],np.float32(log(s/n)))
            self.assertEqual(a[-2],np.float32(log((384-s)/(384-n))))
            self.assertTrue((a[:15]==0).all() and (a[15+n:17+n]==0).all() and a[-1]==0)
        u=deepcopy(g)
        u["plan"]["rows"][2].reverse()
        with self.assertRaises(AssertionError):c.expected(u,False)

    def test_rerun_dependency_order(self):
        jobs=plan(["poevals","poeval7"])
        x=[q.key for q in jobs]
        for k in ("poevals","poeval7"):
            for parent in ("posms","posm7","mppeval3","mpp"+k[2:]):
                self.assertLess(x.index(parent),x.index(k))
            self.assertEqual(jobs[x.index(k)].command()[-2:],["--source","mpp"+k[2:]])
            self.assertEqual(jobs[x.index(k)].blocks,173)


if __name__=="__main__":unittest.main()

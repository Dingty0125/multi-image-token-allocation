"""Exhaustive two-change and two-width checks independent of the closed form."""
from itertools import product
import unittest
from analysis.attribution import square,profile,two_widths

BITS=list(product((0,1),repeat=4))


def path(x,first):
    b,m,c,o=x
    return (o-c)-(c-b) if first else (m-b)-(o-m)


def realized(x,labels):
    n=max(labels)+1
    return [sum(path(s,v[i]) for s,i in zip(x,labels,strict=True)) for v in product((0,1),repeat=n)]


class TestAttribution(unittest.TestCase):
    def test_every_grade_square(self):
        for t in BITS:
            b,m,c,o=t
            h,d,i=square(t)
            self.assertEqual([o-b,m-c,o+b-c-m],[h,d,i])
            self.assertEqual([path(t,z) for z in (0,1)],[d-i,d+i])
            self.assertEqual(d,((o-c)+(m-b)-(o-m)-(c-b))/2)

    def test_every_pair_of_squares(self):
        for x,y in product(BITS,repeat=2):
            terms=[square(x),square(y)]
            for group in ([0,0],[0,1]):
                p=profile(group,terms)
                for name,label in [('common',[0,0]),('by_pair',group),('by_request',[0,1])]:
                    scores=realized([x,y],label)
                    self.assertEqual(p['ranges'][name],[min(scores),max(scores)])

    def test_coupled_widths(self):
        for a,b,c in product(BITS,repeat=3):
            h=(b,c,a)
            l=(a,b,c)
            tags=[0,0,1]
            q=two_widths(tags,list(map(square,l)),list(map(square,h)))
            for k,labels in [('common',[0,0,0]),('by_pair',tags),('by_request',[0,1,2])]:
                lo,hi=[realized(z,labels) for z in (l,h)]
                bound=[u-v for u,v in zip(hi,lo,strict=True)]
                separate=[u-v for u,v in product(hi,lo)]
                self.assertEqual(q['change']['ranges'][k],[min(bound),max(bound)])
                self.assertEqual(q['independent_change'][k],[min(separate),max(separate)])
                self.assertEqual(q['strict_reversal'][k],all(x<0<y for x in lo for y in hi))

    def test_nonzero_changes_and_zero_boundary(self):
        a=(0,0,1,1)
        b=(0,1,0,1)
        c=(1,1,0,1)
        q=two_widths([0],[square(a)],[square(b)])
        self.assertTrue(all(q['strict_reversal'].values()))
        self.assertEqual(q['change']['ranges']['common'],[2,2])
        q=two_widths([0],[square(a)],[square(c)])
        self.assertEqual(q['high']['ranges']['common'],[0,2])
        self.assertFalse(any(q['strict_reversal'].values()))

    def test_failures(self):
        with self.assertRaises(AssertionError):square((0,0,0,2))
        with self.assertRaises(AssertionError):square((True,0,0,1))
        with self.assertRaises(AssertionError):profile([0],[])
        with self.assertRaises(AssertionError):two_widths([],[],[])


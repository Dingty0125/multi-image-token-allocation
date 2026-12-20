"""Small exhaustive checks of reversed-direction eligibility and exact endpoint choices."""
from itertools import product
import unittest
import numpy as np
from analysis import reversed_gains as r


def direct(u, floor):
    """Evaluate one request, [width, arm], by an explicit shared threshold sweep."""
    out = np.zeros(6)
    last = 0.
    for t in sorted(set(u.flat)-{0}):
        status = []
        for line in u:
            b, m, c, o, mm, cc, oo = line >= t
            eligible = o and not b
            if floor in ("joint", "all") and oo:
                eligible = False
            if floor == "all" and (mm or cc):
                eligible = False
            status.append((int(eligible), int(m)-int(c)))
        (g, x), (h, y) = status
        out += (t-last)*np.array([h*y-g*x, g*h*(y-x), g*h,
                                   g*h*(x == -1 and y == 1),
                                   g*h*(x == 1 and y == -1), h*y])
        last = t
    return out


def brute(pair, free, floor):
    candidates = [[0., 1.] if f else [v] for v,f in zip(pair.flat, free.flat, strict=True)]
    p = np.vstack([direct(np.array(u).reshape(2,7), floor) for u in product(*candidates)])
    return p.min(0), p.max(0)


class DirectionTests(unittest.TestCase):
    def test_all_binary_transitions(self):
        x = np.array(list(product([0.,1.], repeat=14))).reshape(-1,2,7).transpose(1,0,2)
        for floor in r.FLOORS:
            y = r.project(x, np.zeros(x.shape,bool),floor)
            z = r.across(*y)
            check = np.array([direct(pair,floor) for pair in x.transpose(1,0,2)])
            vals = np.stack([z[t] for t in ("change", "same", "common", "forward", "reverse")],axis=-1)
            np.testing.assert_equal(vals,check[:,:5])
            np.testing.assert_equal(z["change"], z["same"]+z["entry_exit"])
            if floor == "all":
                self.assertEqual(z["forward"].sum(), 1)
                self.assertEqual(z["reverse"].sum(), 1)
                j = np.argmax(z["forward"])
                np.testing.assert_equal(x[:,j], [[0,0,1,1,0,0,0],[0,1,0,1,0,0,0]])

    def test_binary_all_flag_states(self):
        raw = np.array(list(product([0.,1.,2.], repeat=7)))
        x, free = raw % 2, raw == 2
        for floor in r.FLOORS:
            _, lo, hi = r.project(x,free,floor)
            expected = []
            for line in raw:
                choices = [[0.,1.] if b == 2 else [b] for b in line]
                values = [direct(np.array([[0.]*7,u]),floor)[5] for u in product(*choices)]
                expected.append((min(values),max(values)))
            np.testing.assert_equal(np.array(expected).T, [r.h_bound(lo,hi,w) for w in (False,True)])

    def test_partial_scores_and_free_endpoints(self):
        rng = np.random.default_rng(261346)
        x = rng.integers(0,9,(2,175,7))/8.
        release = rng.random(x.shape) < .25
        for floor in r.FLOORS:
            y,lo,hi = r.project(x, release, floor)
            z = r.across(y,lo,hi)
            for i in range(x.shape[1]):
                v = direct(x[:,i],floor)
                for j,k in enumerate(("change","same","common","forward","reverse")):
                    self.assertEqual(v[j],z[k][i])
                ends = brute(x[:,i],release[:,i],floor)
                for b,s in zip(ends,("_low","_high"),strict=True):
                    for j,k in ((0,"change"),(3,"forward"),(4,"reverse")):
                        self.assertEqual(b[j],z[k+s][i])

    def test_flags_do_not_erase_known_reversed_splits(self):
        x = np.array([[0.,1.,0.,1.,.5,.75,0.]])
        free = np.array([[1,0,0,0,0,0,1]],bool)
        y,lo,hi = r.project(x,free,"all")
        self.assertEqual(lo[0,0], .75)
        self.assertEqual(hi[0,0], 1.)
        self.assertEqual(r.signed(y)[0], .25)
        self.assertEqual(r.h_bound(lo,hi,True)[0], .25)

    def test_zero_same_mass_nonzero_movement(self):
        x = np.array([[[0.,0.,1.,1.,0.,0.,1.]], [[0.,1.,0.,1.,0.,0.,0.]]])
        z = r.across(*r.project(x, np.zeros(x.shape,bool), "joint"))
        self.assertEqual((z["same"][0],z["entry_exit"][0],z["change"][0]),(0.,1.,1.))

    def test_slot_only_selects(self):
        src = {"examples":[dict(slot=i, score=list(range(49)), annotated=2,
                                cap=[0]*49, tie=[0]*49) for i in (1,0)]}
        x,flags = r.select(src,"score","n1")
        np.testing.assert_equal(x,[[0,2,4,6,1,3,5],[0,1,3,5,2,4,6]])
        self.assertFalse(flags.any())


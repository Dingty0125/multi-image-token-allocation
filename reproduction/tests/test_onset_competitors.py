"""Independent checks of the two start times and the five correction sets."""
import unittest
from itertools import product

import numpy as np
from analysis import onset_competitors as a


def expand(raw):
    """Fifteen independent cells, with three reused at the second start."""
    return np.array((raw[:9], [raw[0],*raw[9:12],raw[4],*raw[12:15],raw[8]]),dtype=int)


def direct(both,name):
    p,q=both
    zero=p[4] or not p[8]
    if name=="also":zero|=not p[0]
    elif name!="any":
        zero|=p[0]
        if name in ("single","cross"):
            zero|=any(r[1] or r[3] for r in both)
        if name=="cross":
            zero|=any(r[2] or r[6] for r in both)
    if zero:return (0,)*6
    x,y=p[5]-p[7],q[5]-q[7]
    return (1,x,y,y-x,int(x==-1 and y==1),int((x,y)==(1,-1)))


def free(raw,name):
    m=np.array([direct(expand(r),name) for r in
                product(*[(x,) if x!=-1 else (0,1) for x in raw])])
    return np.column_stack([m.min(axis=0),m.max(axis=0)])


class Competition(unittest.TestCase):
    def test_every_grid(self):
        arr=np.stack([expand(t) for t in product((0,1),repeat=15)])
        self.assertEqual((32768,2,9),arr.shape)
        for k in a.CELLS:
            expected=np.array([direct(z,k) for z in arr])
            np.testing.assert_array_equal(a.points(arr,k),expected[:,:4])
            np.testing.assert_array_equal(a.band(arr,k),np.stack([expected,expected],axis=-1))
            sums,_=a.table(arr,np.zeros_like(arr,bool),np.zeros(len(arr),bool))
            np.testing.assert_array_equal(list(sums["cuts"][k]["observed"].values()),expected.sum(axis=0))

    def test_freed_cells_include_shared_diagonals(self):
        rng=np.random.default_rng(49215)
        bits=rng.integers(2,size=(110,15))
        for i,row in enumerate(bits):
            row[rng.choice(15,size=i%8,replace=False)]=-1
        bits=np.vstack((bits,np.full((1,15),-1)))
        for k in a.CELLS:
            found=a.band(np.stack([expand(row) for row in bits]),k)
            np.testing.assert_array_equal(found,[free(row,k) for row in bits])

    def test_grade_reconstruction(self):
        rng=np.random.default_rng(29037)
        ratings=np.stack([expand(row) for row in rng.integers(11,size=(120,15))])
        for _ in range(6):
            steps=rng.integers(8,size=10)
            grades=np.cumsum([0,*steps])
            for k in a.CELLS:
                oracle=np.stack([[direct((z>=t).astype(int),k)[:4] for t in range(1,11)] for z in ratings])
                np.testing.assert_array_equal(oracle.transpose(0,2,1)@steps,a.points(grades[ratings],k))

    def test_free_cutoff_aggregation(self):
        rng=np.random.default_rng(3874)
        ratings=rng.integers(11,size=(6,15))
        flags=rng.random((6,15))<.18
        z=a.vote_summary(np.stack(list(map(expand,ratings))),np.stack(list(map(expand,flags))).astype(bool))
        for k,row in z.items():
            for mode in ("free","fixed"):
                bits=[np.where(flags & (mode=="free"),-1,ratings>=t) for t in range(1,11)]
                oracle=np.array([[free(r,k)[:4] for r in requests] for requests in bits])
                lo=oracle[:,:,:,0]
                hi=oracle[:,:,:,1]
                common=np.stack([lo.sum(1).min(0),hi.sum(1).max(0)],axis=-1)
                local=np.stack([lo.min(0).sum(0),hi.max(0).sum(0)],axis=-1)
                np.testing.assert_array_equal(common,list(row[mode]["common"].values()))
                np.testing.assert_array_equal(local,list(row[mode]["request"].values()))

    def test_reference_directions(self):
        h=a.h
        extra=h.read(h.DATA/h.SUPPLEMENT)
        votes=h.read(h.DATA/a.v.FILE)
        for key,supp in extra.items():
            old=h.read(h.DATA/"grids"/(key+".json.gz"))["examples"]
            grades,flags,miss,counts=a.oriented(key,h.DATA,supp,votes.get(key))
            for i,r in enumerate(old):
                # Reflection in both axes, not a transpose or an independent choice.
                rev=bool(r["slot"])
                indices=[3*(2-x if rev else x)+(2-y if rev else y) for x,y in product(range(3),repeat=2)]
                self.assertEqual([r["score"][j] for j in indices],grades["default"][i,1].tolist())
                self.assertEqual([r["whole_prefix"][j] for j in indices],grades["default"][i,0].tolist())
                self.assertEqual([r["exact"][j] for j in indices],grades["literal"][i,1].tolist())
                self.assertEqual(r["slot"]!=r["annotated"],miss[i])
                if counts is not None:
                    v=votes[key]["examples"][i]
                    self.assertEqual([[v[k][j] for j in indices] for k in ("P","Q")],counts[i].tolist())
            self.assertEqual(flags.shape,grades["default"].shape)


if __name__=="__main__":unittest.main()

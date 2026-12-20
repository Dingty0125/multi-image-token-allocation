import unittest
from analysis import neighbor as a


def fake():
    out=dict(outcome_informed=True,side=0,target=1,ranks={},orders=[])
    def val(i):
        return [i,i,i,0,.75,.5,2]
    for p in a.POLS:
        z=[list(range(384)) for _ in (0,1)]
        for j,t in enumerate([144,36]):
            if p[j]=='1':z[0][t-1],z[0][t]=z[0][t],z[0][t-1]
        out['ranks'][p]=z
    for _ in (0,1):
        per={}
        for p in a.POLS:
            arms=[0,1-int(p[0]),1,int(p[1])]
            per[p]=dict(curves={b:[val(int(k>150)) for k in range(289)] for b in a.BACKENDS},
                        dense={b:val(0) for b in a.BACKENDS},
                        trials={s:dict(split=list(map(val,arms)),plain=[val(0),val(1)]) for s in a.SHAPES})
        out['orders'].append(dict(replay=per))
    return out

class NeighborTests(unittest.TestCase):
    def test_four_outcomes(self):
        self.assertTrue(a.report(fake())['robust_both'])

    def test_two_photos(self):
        d=fake()
        d['side']=[1,0]
        for p in ('10','11'):
            for s in d['ranks'][p]:
                s[143],s[144]=s[144],s[143]
        self.assertTrue(a.report(d)['robust_both'])
        d['side']=[0,1]
        with self.assertRaises(AssertionError):
            a.report(d)

    def test_bad_sort(self):
        d=fake()
        y=d['ranks']['11'][1]
        y[0],y[1]=y[1],y[0]
        with self.assertRaises(AssertionError):
            a.report(d)

    def test_tie(self):
        d=fake()
        d['orders'][0]['replay']['01']['trials']['joint']['split'][1][5]=0
        self.assertFalse(a.report(d)['robust_both'])

    def test_one_word_drift(self):
        d=fake()
        d['orders'][1]['replay']['10']['curves']['plain'][60][0]=2
        self.assertFalse(a.report(d)['robust_both'])

    def test_wrong_hybrid(self):
        d=fake()
        for z in d['orders'][0]['replay']['01']['trials'].values():
            z['split'][1]=[0,0,0,0,.5,.5,2]
        self.assertFalse(a.report(d)['orders'][0]['four_patterns'])

if __name__=='__main__':
    unittest.main()

import unittest
from io import StringIO
from itertools import product
from recovery_audit import read_csv,audit


class MatchedTable(unittest.TestCase):
    def test_example(self):
        rows=list(read_csv(StringIO('group,request,width,B,M,C,O\n'
            'x,k,96,0,0,1,1\ny,j,96,0,0,0,1\ny,w,96,0,1,1,1\n'
            'y,w,384,0,1,1,1\nx,k,384,0,1,0,1\ny,j,384,0,1,1,0\n')))
        out=audit(rows)
        self.assertEqual(out['levels']['96']['on_gains'],-.5)
        self.assertEqual(out['change']['common'],.75)
        self.assertEqual(out['change']['forward'],.5)
        self.assertEqual(out['change']['net'],1.)
        self.assertEqual(out,audit(reversed(rows)))

    def test_invalid(self):
        good=['x','q',1,0,1,0,1]
        for i,alt in [(0,' '),(1,''),(2,-1),(2,'1.5'),(3,True),(4,'NAN'),(5,1.01),
                      (6,float('inf')),(4,-.1)]:
            bad=list(good)
            bad[i]=alt
            with self.assertRaises(ValueError):audit([bad])
        for vals in [[],[good,good],[good,['b','q',2,*good[3:]]],[good,['x','p',2,*good[3:]]],
                     [['b','q',i,*good[3:]] for i in [1,2,3]]]:
            with self.assertRaises(ValueError):audit(vals)
        with self.assertRaises(ValueError):list(read_csv(StringIO('group,group,width,B,M,C,O\n')))
        with self.assertRaises(ValueError):list(read_csv(StringIO('group,request,width,B,M,C,O\nx,k,1,0,1\n')))

    def test_thresholds(self):
        # For half-integer scores the two right endpoints integrate exactly.
        states=list(product((0.,.5,1.),repeat=4))
        for i,a in enumerate(states):
            for j,b in enumerate(states):
                v=audit([('g','key',1,*a),('g','key',2,*b)])
                z=[v['levels'][k]['on_gains'] for k in ('1','2')]
                def scalar(t,y):
                    b,m,c,o=[int(x>=t) for x in y]
                    return (1-b)*o*(m-c)
                d,e=[[scalar(t,y) for t in (.5,1.)] for y in (a,b)]
                self.assertEqual(z,[sum(d)/2,sum(e)/2])
                self.assertEqual(v['change']['forward'],sum(s==-1 and u==1 for s,u in zip(d,e))/2)
                self.assertEqual(v['change']['backward'],sum(s==1 and u==-1 for s,u in zip(d,e))/2)
                self.assertEqual(v['change']['net'],z[1]-z[0])
                self.assertEqual(v['levels']['2']['thresholds']['gain']['threshold_one'],e[1])

    def test_formatted(self):
        v=audit([('a','z',12,.4,.9,.35,.65)])
        self.assertAlmostEqual(v['levels']['12']['on_gains'],.25)
        self.assertAlmostEqual(v['levels']['12']['overall'],.55)
        self.assertEqual(v['levels']['12']['thresholds']['gain']['signs'],[0,1])
        self.assertNotIn('change',v)

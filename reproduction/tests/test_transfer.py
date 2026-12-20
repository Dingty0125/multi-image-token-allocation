"""Source swaps, matched-command orientation and unequal baseline strata."""
import unittest
try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from analysis import transfer as t


@unittest.skipIf(np is None, 'install requirements-analysis.txt for statistical tests')
class TransferTests(unittest.TestCase):
    def test_swap(self):
        self.assertEqual([t.cell(k,0) for k in t.CELLS],list(range(11)))
        self.assertEqual([t.cell(k,1) for k in t.CELLS],list(range(8,-1,-1))+[10,9])
        with self.assertRaises(ValueError):
            t.cell('M',-1)

    def test_contradiction(self):
        # Under the first reader every unbalanced weight wins. The other follows the command.
        y = np.zeros((1,2,2,2,2,11,2))
        for m in (0,1):
            for h in (0,1):
                for j in range(11):
                    d = h
                    if m==0 and j in (3,5):
                        d = int(j==3)
                    y[:,:,m,:,h,j,d] = 1
        by_arm,cols = t.conflicting(y)
        panel,nums,den = t.strata(by_arm)
        self.assertEqual(cols['3.M-C'][0],2)
        self.assertEqual(cols['7.M-C'][0],0)
        self.assertEqual(cols['diff.M-B'][0],2)
        self.assertEqual(panel['both']['observations'],8)
        self.assertEqual(panel['both']['transitions']['3b.M'][0],[0,8,0])
        self.assertEqual(nums['both.M-C'][0],den['both.M-C'][0])
        y[:,0,0,0,0,t.cell('B',0),0] = 0
        p,_,_ = t.strata(t.conflicting(y)[0])
        self.assertEqual((p['same']['observations'],p['both']['observations']),(7,6))

    def test_routing(self):
        # If a reader obeys either command equally well, a bad detector still loses.
        y = np.zeros((2,2,2,2,2,11,2))
        route = np.zeros((2,2,2,4,4),int)
        for h in (0,1):
            y[:,:,:,:,h,:,h] = 1
        for f in (0,1):
            for j in range(4):
                route[:,f,:,j,0]=f^(j//2)^(j%2)
                route[:,f,:,j,1]=1-route[:,f,:,j,0]
        s = t.routed(y,route)
        for head in ('','router7.'):
            for name,rate in [('signed',1.),('clause',0.),('digit',.5)]:
                key = head+name+'.'
                self.assertTrue((s[key+'hit']==rate).all())
                for m in '37':
                    self.assertTrue((s[key+m+'.IO']==rate).all())
                    self.assertTrue((s[key+m+'.IM-I']==0).all())

    def test_agreement(self):
        for source,base,rival3,rival7 in [('photo',494,229,52),('cord',104,64,0)]:
            data = t.load(t.DATA/(source+'.json.gz'))
            y, _ = t.tables(data,'score')
            p, _, _ = t.strata(t.conflicting(y)[0])
            self.assertEqual(base,p['both']['observations'])
            table = p['both']['transitions']
            self.assertEqual((rival3,rival7),(table['3b.M'][0][1],table['7b.M'][0][1]))


if __name__=='__main__':
    unittest.main()

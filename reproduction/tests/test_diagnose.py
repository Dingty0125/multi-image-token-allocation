"""Four scores read from a stream. Test identifiers, clustering, estimates, and paired resampling."""
import io
import unittest

try:
    import numpy as np
    from example.diagnose import COLUMNS,table,analyze,export,paired
    from analysis import rates,panels,matched_effects
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


@unittest.skipIf(np is None,'numpy')
class TableTest(unittest.TestCase):
    def data(self,*lines):
        return io.StringIO(','.join(COLUMNS)+'\n'+'\n'.join(lines)+'\n')

    def test_groups(self):
        z=analyze(self.data('g,1,8,1,0,1,0','g,1,16,1,1,0,0',
                            'g,2,8,1,1,0,0','k,1,8,0,0,1,1',
                            'k,1,16,0,1,0,1','g,2,16,1,1,0,0'),draws=200)
        self.assertEqual(z['groups'],2)
        self.assertEqual(z['requests'],3)
        self.assertEqual(z['widths'],[8,16])
        self.assertEqual(z['cells']['8'],dict(B=.5,M=.25,C=.75,O=.5))
        self.assertEqual(z['joint']['scores']['change.M-C']['est'],1.5)

    def test_degenerate(self):
        z=analyze(self.data('g,1,8,1,0,1,0','k,1,8,1,0,1,0'))
        self.assertIsNone(z['joint']['critical'])
        self.assertNotIn('sim_lo',z['joint']['scores']['8.M-C'])
        self.assertEqual(len(z['joint']['scores']),9)

    def test_incomplete(self):
        a='g,1,8,1,0,1,0'
        b='k,1,8,0,0,1,1'
        for bad in ((a,),(a,b,a),(a,b,'g,1,16,1,0,1,0'),
                    (a,b,'g,1,16,1,0,1,0','k,2,16,0,0,1,1'),
                    (a,'k,1,8,0,1.1,0,1'),(a,'k,1,8,0,nan,0,1'),
                    (a,'k,1,0,0,1,0,1'),(a,'k,1,8,0,,0,1')):
            with self.assertRaises(ValueError):table(self.data(*bad))

    def test_bootstrap(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(31,5))
        x[:,0]=1.
        labels=list('abcde')
        ref=panels.intervals(x.mean(0),panels.resample(x,np.random.default_rng(4),1547),labels)
        test=paired(x,labels,4,1547)
        self.assertAlmostEqual(ref['critical'],test['critical'])
        for k in labels:
            for name,val in ref['scores'][k].items():
                self.assertAlmostEqual(val,test['scores'][k][name])

    def test_replay(self):
        for key in ['kheval3','kceval3','kdeval3']:
            src=rates.read(rates.DATA/(key+'.json.gz'))
            for score in ['score','exact']:
                expected=matched_effects.generate(src,score)
                for regime,index in [('native',[0,1,2,3]),('fixed',[4,5,6,3])]:
                    out=io.StringIO()
                    export(key,None,score,regime,out)
                    out.seek(0)
                    w,n,x=table(out)
                    self.assertEqual(n,len(src['examples']))
                    self.assertEqual(w[-1],768 if key=='kdeval3' else 384)
                    group_ids=sorted(range(src['groups']),key=str)
                    np.testing.assert_allclose(matched_effects.design(x),expected[group_ids][:,index],atol=1.e-12)


if __name__=='__main__':unittest.main()

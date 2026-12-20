"""A text-only lookup has one answer per input class, even after changing the order."""
import unittest
from analysis import advice as a


class AdviceTests(unittest.TestCase):
    def test_repeated_input(self):
        rows=[dict(text=t,label=y) for t,y in [(1,0),(1,1),(2,0),(2,0),(2,1),(3,3)]]
        self.assertEqual(a.ceiling(rows,'text->label'),
                         dict(correct=4,total=6,classes=3,unique_target=1,split_half=1))

    def test_units(self):
        data=[1,1,1,0,1,1,1,1]
        self.assertEqual(a.levels(data),
                         dict(req=data,pair=[1,0,1,1],both=[1,0],all=[0]))
        self.assertEqual(a.levels([1]*8)['all'],[1])

    def test_conflicting_command(self):
        row=dict(d=1,ordinals=[[0]*9,[0,0,0,1,0,0,0,0,0]],
                 rival=[0,0,0,0,1,0,0,0,0])
        self.assertEqual(a.transition(row),'other->target')
        row['d']=0
        self.assertEqual(a.transition(row),'other->neither')

    def test_observed(self):
        for path in sorted(a.DATA.glob('*.json.gz')):
            y=a.load(path)
            z=a.report(y,a.grid(a.GRID/path.name))
            n=len(y['rows'])
            info=z['language']['empirical']
            for key in ('text->slot','key+d->label','key+advice->label','key+slot->label'):
                self.assertEqual(2*info[key]['correct'],n)
            self.assertEqual(sum(z['patterns']['pair'].values()),n//2)
            trans=z['language']['transitions']
            for index,name in enumerate(('I','IM')):
                count=sum(v for k,v in trans.items() if k.split('->')[index]=='target')
                self.assertAlmostEqual(count/n,z['advice'][name])
            a0=z['advice']
            self.assertAlmostEqual(a0['IM']-a0['I'],a0['IM-I'])
            self.assertAlmostEqual(a0['IM-I']+a0['IO-IM'],a0['IO-I'])
            self.assertAlmostEqual(a0['M-opposed'],2*a0['V.M'])


if __name__=='__main__':
    unittest.main()

"""Design-level tests use original anonymous inputs and entirely invented grades."""
import unittest
import numpy as np
from analysis import fetch_application as app
from analysis import fetch_estimators as est


def fixture():
    obj=app.doc.read()
    table=dict(physical=app.checksum(obj),actions=list(est.ACTIONS),external=[],long=[])
    types=iter(['Int']*123+['Float']*92+['Str']*178+['List']*75+['NoneType']*7)
    rng=np.random.default_rng(48)
    for k in app.PANELS:
        for e in obj[k]:
            records=[]
            for i,(scores,groups) in enumerate(zip(e['scores'],e['targets'],strict=True)):
                top=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:2]
                pair=sorted(top)
                y=[]
                for j in range(21):
                    a=([0.,.5,.75,1.][r] for r in rng.integers(4,size=len(groups)))
                    y.append([[x,x,2,0,0,int(j==9),0,0] for x in a])
                records.append(dict(format='MP' if k=='long' else next(types),winner=pair.index(top[0]),
                                    ordered=pair,words=10+e['length'][i],answers=y))
            table[k].append(dict(file=e['file'],records=records))
    assert next(types,None) is None
    return obj,table


class Application(unittest.TestCase):
    def test_groups(self):
        diag=app.diagnostic
        self.assertEqual(diag('long',[1,1],[0,1],0,3),'runner')
        self.assertEqual(diag('long',[0,1],[0,1],0,3),'conflict')
        self.assertEqual(diag('external',[1],[0,1],0,4),'winner')
        self.assertEqual(diag('external',[0],[0,1],1,3),'invalid')
        self.assertEqual(diag('external',[3],[0,1],0,3),'miss')

    def test_full_scaffold(self):
        obj,t=fixture()
        out=app.examine(obj,t)
        self.assertEqual(out['primary']['active'],[341,119])
        self.assertEqual(out['wider']['groups'],[315,114])
        self.assertEqual(sum(z['counts']['calls'] for z in out['panels'].values()),50253)
        for k,p in out['panels'].items():
            self.assertEqual(p['counts']['inputs'],p['stress']['tie_or_cap']['calls'])
            self.assertEqual(p['stress']['first_or_cap']['calls'],0)
            for term,v in p['scores']['ANLS']['primary'].items():
                self.assertAlmostEqual(v,out['primary']['interval'][k+'.'+term]['value'])
                low,high=p['stress']['tie_or_cap']['limits'][term]
                self.assertLessEqual(low-1e-13,v)
                self.assertGreaterEqual(high+1e-13,v)
            self.assertEqual(p['cost']['extra_per_request']['O'],589824)
            self.assertEqual(p['cost']['bytes_per_page']['192'],786432)
        rec=t['long'][0]['records'][0]
        rec['winner']=1-rec['winner']
        with self.assertRaises(AssertionError):app.panel(obj,t,'long')


if __name__=='__main__':unittest.main()

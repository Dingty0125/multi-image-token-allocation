"""Text-only schedules, causal replay, complete-family decisions and cancellation."""
import unittest
from itertools import permutations,product
import numpy as np
from analysis import cue_reuse as r
from analysis import cue_inputs as a


def view(x=0,y=1,order=0,group=0):
    cues=[dict(long=([1.,0.] if b==0 else [0.,1.])[::1-2*order],short=[1.,1.],steps=3) for b in (x,y)]
    ids=[divmod(j,2) for j in range(4)]
    return dict(group=group,order=order,cues=cues,partners=a.matching(ids),
        rows=[dict(cue=c,negative=b,reader_text=50,outputs={m:dict(
            generated=[4]*8,text=[1,1],amount=[1,1],sequence=[1,1]) for m in a.READERS}) for c,b in ids])


def synthetic():
    grades={m:dict(name='ritrain'+m,examples=[]) for m in a.READERS}
    b=np.random.default_rng(4)
    displays=[]
    for group in range(186):
        for order in (0,1):
            v=view(int(group<4),1,order,group)
            displays.append(v)
            for j,row in enumerate(v['rows']):
                z=order^row['cue']^row['negative']
                d=a.direction(v['cues'][row['cue']]['long'],row['negative'])
                for m in grades:
                    p=b.integers(0,2,size=len(a.ri.COLS))
                    exact=p*b.integers(0,2,size=len(a.ri.COLS))
                    grades[m]['examples'].append(dict(
                        group=group,display=order,prompt=j,slot=d,annotated=z,score=p.tolist(),exact=exact.tolist(),
                        tie=(b.random(len(p))<.02).astype(int).tolist(),cap=[0]*len(p)))
    return dict(version=1,columns=list(a.ACT),displays=displays),grades


class CueTest(unittest.TestCase):
    def test_order_free(self):
        ids=[('word one',1),('other',0),('word one',0),('other',1)]
        for perm in permutations(ids):
            for law,order in a.matching(perm).items():
                for i,j in enumerate(order):
                    self.assertEqual(perm[i][0]==perm[j][0],law=='L')
                    self.assertEqual(perm[i][1]==perm[j][1],law=='T')
        with self.assertRaises(AssertionError):a.matching(ids[:-1]+ids[:1])

    def test_complete_selector_actions(self):
        for x,y,f in product(range(2),repeat=3):
            v=view(x,y,f)
            out=r.score_vectors(v)
            for j,row in enumerate(v['rows']):
                own=(x,y)[j//2]^(j%2)^f
                self.assertEqual(out['P'][j],own)
                self.assertEqual(out['Q'][j],1-own)
                self.assertEqual(out['Short'][j],0)
                for law,h in v['partners'].items():
                    other=(x,y)[h[j]//2]^(h[j]%2)^f
                    self.assertEqual(out[law][j],.5*(own+other))
                    self.assertEqual(out['apply.'+law][j],own if law=='L' else .5*(own+other))
                    self.assertEqual(out['flip.'+law][j],out['apply.'+law][j])

    def test_reuse_tie(self):
        self.assertEqual(a.second(('A',0),('A',1),[2,2],'apply'),0)
        self.assertEqual(a.second(('A',0),('A',1),[2,2],'flip'),1)
        self.assertEqual(a.second(('A',0),('B',1),[1,2],'apply'),1)

    def test_repeated_action(self):
        x=np.array([[1,0,0],[.5,.5,0]])-np.array([[1,0,0],[.5,0,.5]])
        y=np.array([[0,1,0],[0,1,0]])
        p,z=r.bounds(x,y,np.ones_like(y,bool))
        self.assertEqual(p.tolist(),[0,.5])
        self.assertEqual(z,dict(exposed=2,lower=-.25,upper=.25))
        self.assertEqual(r.bounds(x,y,~np.ones_like(y,bool))[1],dict(exposed=0,lower=.25,upper=.25))

    def test_conjunction(self):
        scores={r.name(*key):{} for key in r.family()}
        scores['3.C.SG-L.SG']=dict(sim_lo=.02)
        scores['3.C.SG-Short.SG']=dict(sim_lo=.01)
        scores['3.L.SG-Short.Hard']=dict(sim_hi=-.01)
        d=r.decisions(scores)['3.SG']
        self.assertFalse(d['short'])
        self.assertEqual(d['reversals'],[])
        scores['3.C.SG-Short.Hard']=dict(sim_lo=.01)
        d=r.decisions(scores)['3.SG']
        self.assertTrue(d['short'])
        self.assertFalse(d['all'])
        self.assertEqual(d['reversals'],['Short.Hard'])

    def test_analysis(self):
        obj,grades=synthetic()
        out=r.analyze(obj,grades)
        for panel in out['panels'].values():
            self.assertEqual(len(panel['scores']),64)
            self.assertEqual(panel['draws'],10000)
            self.assertEqual(len(panel['decisions']),4)
            for m in a.READERS:
                for menu in a.MENUS:
                    for k in ('flip','apply'):
                        self.assertEqual(panel['levels'][m]['P.'+menu],panel['levels'][m][k+'.L.'+menu])
        self.assertEqual(out['choices']['routing']['C']['away'],16)
        for m,z in out['readers'].items():
            c=z['cost']
            for k,charge in [('C.Hard',864),('Short.SG',864),('P.SG',960),('SS',768),('flip.L.SG',864)]:
                self.assertEqual(c[k]['per_pair'],charge)
            self.assertEqual(c['C.SG']['cue'],744*2*3)
            self.assertEqual(c['C.SG']['cue']*2,c['Short.SG']['cue'])
            self.assertEqual(c['C.SG']['generated'],1488*4)
        bad=obj['displays'][0]
        bad['partners']['C'][0]=0
        with self.assertRaises(AssertionError):a.check(obj,grades)

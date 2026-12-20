"""Exhaustive page assignment tests and independent statistical checks for the clean page bank."""
import itertools
import unittest
try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from analysis import bank_policy as p,bank_results as r,bank_inputs as b
    from analysis.orientation import near


def datum(v):
    return [v,v,4,0,0,0,0,0]


def gallery(routes,constructed,duplicate=False):
    q=[]
    rows=[]
    session=[] if constructed else None
    for i,a in enumerate(routes):
        s=[-1-a,-2+a]
        x=dict(selector_text=100,targets=[a],scores={'large':s,'small':s})
        q.append(x)
        calls={'first':[datum(float(1-a))],'second':[datum(float(a))]}
        if constructed:
            session.append(dict(calls={k:datum(float(k in ('one'+str(a),'sone'+str(a)))) for k in p.sp.NEW},
                                scores=s))
        else:calls['wide']=[datum(.5)]
        if duplicate and i==0:
            x['targets'].append(a)
            for v in calls.values():v.append(datum(0.))
        rows.append(dict(scores=s,full=s,calls=calls,text=40))
    return dict(questions=q),rows,session


@unittest.skipIf(np is None,'NumPy required')
class BankTests(unittest.TestCase):
    def test_constructed(self):
        for routes in itertools.product((0,1),repeat=4):
            g,rows,s=gallery(routes,True)
            t,_,scores,price=p.view('window',g,rows,s)
            near(t[:,:,0],t[:,:,2])
            near(t[:,:,0],t[:,:,1])
            self.assertEqual(t.shape,(10,4,5))
            same=sum(int(routes[i]==routes[i^1]) for i in range(4))/4
            diff=sum(int(routes[i]==routes[i^j]) for i in range(4) for j in (2,3))/8
            for k in ('A','Sc','D','F'):near(scores[k],1)
            near(scores['Hb']-scores['Mb'],(same-diff)/2)
            near(scores['Hc'],(same+1)/2)
            near(scores['Mc'],(diff+1)/2)
            for k,v in price.items():
                self.assertEqual(v['visual'],1536 if k=='D' else 768)
                near(v['incremental'],6.)
                near(v['reader'],44.)
            near(price['A']['scorer'],136.)
            near(price['Hb']['scorer'],68.)
            near(price['Sc']['scorer'],122.)
            near(price['W']['scorer'],0.)

    def test_switches(self):
        for n in (2,3,4,5,7,17):
            t,_,v,price=p.view('double',*gallery([i%2 for i in range(n)],False))
            self.assertEqual(t.shape,(8,4,5))
            count=sum((i%2)==(j%2) for i in range(n) for j in range(n) if j!=i)
            near(v['O'],count/(n*(n-1)))
            near(v['Ub'],(v['A']+v['O'])/2)
            near(v['W'],[.5,0,.5,0])
            near(price['A']['header']-price['W']['header'],14.)
            self.assertNotIn('Hb',v)

    def test_averaging(self):
        t,_,v,_=p.view('double',*gallery([0,1],False,True))
        near(v['A'],.75)
        near(v['ceiling'],.75)
        near(v['Z'],.375)
        near(v['W'],[.375,0,.375,0])
        near(t[1,:,0],.375)

    def test_terminal(self):
        g,u,s=gallery([0,0,1,1],True)
        u[0]['calls']['first'][0][2:4]=[32,1]
        u[1]['calls']['first'][0][5]=1
        t,_,v,_=p.view('window',g,u,s)
        near(t[0,0],[1,.75,1,.5,1])
        near(t[p.WINDOW.index('A-Hb')],0.)
        near(t[p.WINDOW.index('A-Mb')][0],[.5,.375,.5,.25,.5])

    def test_selector_ties(self):
        g,u,s=gallery([0,0,1,1],True)
        u[0]['scores']=[-1.,-1.]
        s[0]['scores']=[-1.,-1.]
        t,y,v,_=p.view('window',g,u,s)
        near(y[0,0],[.75,1])
        near(y[p.WINDOW.index('A-Sc')][0],[-.25,.25])
        near(t[0,0,0],1.)

    def test_resample(self):
        draws=r.samples()
        gen=np.random.Generator(np.random.PCG64(261321))
        for k,n in [('window',119),('double',173)]:
            m=gen.integers(n,size=(10000,n))
            np.testing.assert_array_equal(np.bincount(m[0],minlength=n),draws[k][0])
            np.testing.assert_array_equal(np.bincount(m[-1],minlength=n),draws[k][-1])
        point=np.ones(18)
        d=np.ones((10000,18))
        out=r.joint(point,d)
        self.assertIsNone(out['critical'])
        d[:,3]=np.arange(10000)+1
        out=r.joint(point,d)
        self.assertEqual(out['varied'],1)
        self.assertEqual(out['scores'][p.NAMES[0]]['direction'],'unresolved')
        near(out['critical'],9499/d[:,3].std(ddof=1))

    def test_scheduling(self):
        for i in range(21):
            seq=list(b.order(i))
            self.assertEqual(len(set(seq)),8)
            for k in ('A','W'):
                self.assertEqual(sum(p==k for _,_,p in seq[::2]),2)
                self.assertEqual(b.payload(k)['positions'],48 if k=='A' else 24)
                self.assertEqual(b.payload(k)['reader'],(800 if k=='A' else 786)*36864)
        self.assertEqual(b.profile([])['sessions'],0)


if __name__=='__main__':unittest.main()

"""Check session utility, cache charges, order identities and paired arithmetic without a model."""
import itertools,random,unittest
try:
    import numpy as np
except ImportError:
    np=None

if np is not None:
    from analysis import session_policy as p,session_results as result
    from analysis.orientation import near


@unittest.skipIf(np is None,'NumPy required for inference')
class TestSessions(unittest.TestCase):
    def test_policies(self):
        # Independent enumeration by recipient. Half the time the partner arrived first.
        bits=list(itertools.product(range(2),repeat=4))
        for l,s in itertools.product(bits,repeat=2):
            prior=s[1:]+s[:1]
            for menu in p.MENUS:
                weights,stats=p.matrix(menu,l,s,prior)
                for j in range(1,4):
                    tag=['H','M1','M2'][j-1]
                    for i in range(4):
                        other=i^j
                        slot=lambda t:menu+str(t)
                        ah=slot(s[i])
                        alternate='r'+ah if s[other]!=s[i] else ah
                        expected={tag+'c':(slot(l[i]),slot(l[other])),
                                  'A'+tag:(ah,alternate),'reuse'+tag:(ah,slot(s[other])),
                                  'Sc':('s'+ah,)*2,'Wc':('b768',)*2,
                                  'S_old':('s'+slot(prior[i]),)*2,
                                  'Short0':('o'+slot(prior[i]),)*2}
                        for key,pred in expected.items():
                            z=np.zeros(len(p.ACTIONS))
                            for name in pred:z[p.LOC[name]]+=.125
                            self.assertTrue(np.array_equal(z,weights[key][i]))
                    self.assertEqual(stats['A'][tag],sum(s[i]==s[i^j] for i in range(4))/4)
                net=p.differences(weights)
                self.assertEqual(tuple(net),p.TERMS)
                self.assertFalse(any(net['Sc-S_old'].flat) and s==prior)

    def test_ledger(self):
        for s in itertools.product(range(2),repeat=4):
            levels,stats=p.matrix('one',s,s,s[::-1])
            lens=np.arange(76).reshape(4,19)%32+1
            a=p.cost(levels,stats,[80,82,84,86],[30,40,50,60],lens)
            self.assertEqual(a['Sc']['selector_text'],88)
            self.assertEqual(a['Wc']['reader_text'],72)
            for k in ('H','M'):
                self.assertEqual(a[k+'0']['visual'],1152)
                self.assertEqual(a[k+'c']['visual'],768)
                self.assertEqual(a['A'+k]['reader_text'],90-18*stats['A'][k])
                self.assertEqual(a['A'+k]['visual'],768-192*stats['A'][k])
                self.assertEqual(a['reuse'+k]['visual'],576)

    def test_same_call(self):
        w,_=p.matrix('one',(0,0,0,0),(0,0,0,0),(0,0,0,0))
        net=np.array(list(p.differences(w).values())*2+[w['Wc']-w['W0']])
        boxes=np.array([[[[.6,0,1,0,1]]*4]*19]*4)
        out=p.bounds(net,boxes)
        near(out[0],0.)
        near(out[5],0.)
        near(out[8,:,1],-1.)
        near(out[8,:,2],1.)
        near(out[-1,:,4],1.)

    def test_all_endpoints(self):
        # Enumerate all grades on the same flagged emissions for both methods.
        rng=np.random.default_rng(12)
        levels,_=p.matrix('ratio',(0,0,1,0),(0,1,0,1),(0,0,1,1))
        delta=np.stack(list(p.differences(levels).values())*2+[levels['Wc']-levels['W0']])
        values=rng.choice([0.,.5,1.],size=(4,19))
        boxes=np.tile(values[:,:,None,None],(1,1,4,5))
        selected=[(0,0),(0,1),(2,0),(1,4),(3,5),(1,7),(2,16)]
        for i,j in selected:boxes[i,j]=[values[i,j],0,1,0,1]
        obs=p.bounds(delta,boxes)[:,0]
        ys=[]
        for choice in itertools.product((0,1),repeat=len(selected)):
            v=values.copy()
            for (i,j),b in zip(selected,choice):v[i,j]=b
            ys.append(np.sum(delta*v,axis=(1,2)))
        near(obs[:,1],np.min(ys,axis=0))
        near(obs[:,2],np.max(ys,axis=0))

    def test_fresh_bound(self):
        gap=result.bridge({'a':dict(est=.2,sim_lo=.15,sim_hi=.25),'b':dict(est=.4,sim_lo=.25,sim_hi=.5)},
                          (1,'a'),(-1,'b'))
        near([gap['est'],gap['sim_lo'],gap['sim_hi']],[-.2,-.35,0])
        self.assertEqual(result.bridge({'a':dict(est=.1)},(1,'a')),{'est':.1})

    def test_random_panel(self):
        rng=random.Random(246)
        def call():
            v=rng.choice((0.,0.,.5,.875,1.))
            g=int(rng.random()<.03)
            return [v,v,rng.randrange(1,33),0,g,g,0,0]
        display=[];original=[];new=[]
        for j in range(238):
            display.append(dict(questions=[dict(large=rng.randrange(2),small=rng.randrange(2),
                                                selector_text=94) for _ in range(4)]))
            original.append([dict(calls={k:[call()] for k in p.OLD}) for _ in range(4)])
            new.append([dict(calls={k:call() for k in p.NEW},scores=[-rng.random(),-2*rng.random()],
                             reader_text=60) for _ in range(4)])
        response=result.report(display,original,new,{})
        for panel in response['panels'].values():
            x=panel['inference']
            self.assertEqual((x['planned'],x['varied'],x['seed']),(35,35,261289))
            self.assertEqual(len(x['group_mass']),119)
            self.assertEqual(len(x['totals']),35)


if __name__=='__main__':unittest.main()


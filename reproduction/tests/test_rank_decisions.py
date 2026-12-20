"""Synthetic original families, strict signed intersections, and claims with more than one condition."""
from unittest import TestCase,skipIf
from itertools import product
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import rank_decisions as d,rank_sensitivity as x
    from analysis import ri,mixed,display


@skipIf(np is None,'NumPy needed for decision checks')
class Decision(TestCase):
    def test_signed(self):
        for a,b in product((-1,0,1),repeat=2):
            r=dict(est=a,sim_lo=a-0.2,sim_hi=a+0.2)
            self.assertEqual(d.intersection(d.direction(r),b),a if a==b else 0)
        self.assertEqual(d.direction(dict(est=3)),0)
        self.assertEqual(d.direction(dict(est=1,sim_lo=0,sim_hi=2)),0)

    def test_earlier_limit_must_pass(self):
        tag='3.W.96.P-U1'
        joined={tag:dict(direction=1,robust=1,observed=dict(est=.5,net=4),
                         lower=dict(net=3),upper=dict(net=5))}
        rec=dict(est=.5,net=4,worst=3,best=5,sim_lo=-.01,sim_hi=1.01)
        src=dict(simultaneous=[tag],scores={tag:rec})
        self.assertEqual(d.check(joined,src,'display')[1][tag],0)
        rec['sim_lo']=.01
        self.assertTrue(d.flags('display',d.check(joined,src,'display')[1])['3.W.96'])
        joined[tag]['robust']=0
        self.assertFalse(d.flags('display',d.check(joined,src,'display')[1])['3.W.96'])
        rec['worst']=0
        with self.assertRaises(AssertionError):d.check(joined,src,'display')

    def test_every_part(self):
        z={m+'.'+t:(-1 if t.endswith('.low') else 1) for t in mixed.contrast_table('source') for m in '37'}
        self.assertTrue(all(d.flags('source',z).values()))
        for part in ('low','high','change'):
            h=z.copy()
            h['7.GG.'+part]=0
            self.assertFalse(d.flags('source',h)['7.GG'])
            self.assertTrue(d.flags('source',h)['3.GG'])

    def test_group_assembly(self):
        rng=np.random.default_rng(42)
        def make(key,cols):
            rows=[]
            for i in range(1488):
                fields={f:rng.integers(2,size=len(cols)).tolist()
                        if f in ('score','exact') else [0]*len(cols) for f in mixed.FIELDS}
                rows.append(dict(group=i//8,display=i//4%2,prompt=i%4,slot=i%2,
                                 annotated=i//4%2^(i//2%2)^(i%2),same=i//8 in (126,178),**fields))
            return dict(name=key,examples=rows)
        data=[make(key,ri.COLS) for key in ri.KEYS]
        hist=[make(key,mixed.COLS) for key in mixed.KEYS]
        group=x.assemble(data,hist)
        z=x.combine(group,draws=10000)
        def ref(g,kind):
            if kind=='display':return display.evaluate(data,g,False)
            if kind in ('source','direct'):return mixed.assess(hist,kind,g,[mixed.select(h) for h in hist],False)
            frames={}
            for a,b in zip(data,hist,strict=True):
                tables,detail=ri.tables(a,b,g)
                frames.update(tables[kind])
                if kind=='word':
                    totals=display.collect(a,g)[0]
                    for k,v in detail.items():
                        cross=totals[f"{a['name'][-1]}.W.{k}"]
                        self.assertEqual(v['SG']['shared'],cross['cue_common'])
                        self.assertEqual(v['SG']['free'],cross['uniform'][4])
                        self.assertEqual(v['SG']['predicted'],cross['P'])
                        self.assertEqual(v['SG']['reversed'],cross['Q'])
            return ri.assess(frames,kind,False)
        u=d.attach(z,ref)['support']
        for k,b in u['both'].items():
            for label,t in b['retained'].items():
                a,c=[u[g][k]['retained'][label] for g in ('score','exact')]
                self.assertEqual(t,a if a==c else 0)

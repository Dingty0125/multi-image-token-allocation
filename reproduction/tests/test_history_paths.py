"""Constructed examples for the two decompositions and support of the witnesses."""
import unittest
from itertools import product
import numpy as np
from analysis import history_paths as h
from analysis import history_panel as p


class Paths(unittest.TestCase):
    def test_seven_terms(self):
        # Every assignment of the eight calls. Include the two copy terms as well.
        labels=('U1','hideU1','UU1','F1','F0','VV0','hideV0','V0','copyU1','copyV0')
        obs=np.array(list(product((0,1),repeat=10)),dtype=np.int64).T
        x={name:np.zeros(1024,dtype=np.int64) for name in p.TAGS}
        x.update(dict(zip(labels,obs,strict=True)))
        terms=h.decompose(x)
        observed=np.stack([terms[t] for t in h.STEPS])
        self.assertTrue(np.array_equal(observed,-4*np.diff(obs[:8],axis=0)))
        copied=np.stack([terms[t] for t in h.COPY])
        self.assertTrue(np.array_equal(copied,-4*np.diff(obs[[0,8,9,7]],axis=0)))
        self.assertTrue(np.array_equal(observed.sum(0),copied.sum(0)))

    def test_all_crossed_cells(self):
        labels=[q+w for w in '01' for q in ('UU','UV','VU','VV')]
        for v in product((0,1),repeat=8):
            x=dict.fromkeys(p.TAGS,0)
            x.update(dict(zip(labels,v,strict=True)))
            y=h.decompose(x)
            # Average the two possible orders of changing origins, separately at each weight.
            self.assertEqual(y['visual'],sum(x['U'+t+w]-x['V'+t+w] for t in 'UV' for w in '01'))
            self.assertEqual(y['nonvisual'],sum(x[t+'U'+w]-x[t+'V'+w] for t in 'UV' for w in '01'))
            self.assertEqual(y['weight'],2*sum(x[t+'1']-x[t+'0'] for t in ['UU','VV']))
            self.assertEqual(y['history']+y['weight'],4*(v[4]-v[3]))
            if v[:4]==(1,0,0,1):
                self.assertEqual(y['history0'],0)
                self.assertEqual(y['interaction0'],8)

    def test_reverse_and_union(self):
        x={(k,name):np.zeros(p.N,dtype=np.int64) for k in p.WIDTHS for name in p.TAGS}
        flags={a:np.zeros(p.N,dtype=bool) for a in x}
        x[96,'V1'][[0,1,9,16]]=1
        x[96,'rotateV1'][[0,1,9]]=1
        x[96,'F1'][1]=1
        flags[96,'copyV1'][9]=True
        x[384,'V0'][1]=x[384,'rotateV0'][1]=1
        x[96,'UU1'][4]=x[96,'hideU1'][4]=1
        x[96,'VV0'][12]=x[96,'hideV0'][12]=1
        for name in ('copyU0','hideU0','F0'):x[384,name][24]=1
        mask=np.ones(p.N,dtype=bool)
        excluded=~mask
        excluded[4]=True
        q=h.witnesses(x,flags,mask,excluded)
        self.assertEqual(q['predicted.forward.96.1']['observed'],dict(requests=2,pairs=2))
        self.assertEqual(q['predicted.forward.union.any']['observed'],dict(requests=3,pairs=2))
        self.assertEqual(q['predicted.forward.union.any']['clear'],dict(requests=2,pairs=1))
        self.assertEqual(q['other.reverse.union.any']['clear'],dict(requests=1,pairs=1))
        self.assertEqual(q['history.forward.96.1']['clear']['requests'],0)
        self.assertEqual(q['history.reverse.96.0']['clear']['requests'],1)
        self.assertEqual(q['any.either.union.any']['observed'],dict(requests=6,pairs=3))

    def test_full_table(self):
        # Inject a toy panel after the real loader. Current and prior gates differ.
        r=p.Panel.__new__(p.Panel)
        rng=np.random.default_rng(170)
        r.model='3'
        r.columns=p.layout()
        r.loc={k:i for i,k in enumerate(r.columns)}
        r.rows=np.arange(p.N)
        r.slot=rng.integers(0,2,p.N)
        r.memo={}
        random=rng.integers(0,2,size=(p.N,len(r.columns)))
        r.fields={t:random.copy() for t in p.FIELDS}
        r.fields['length']+=1
        for key in ('first','cap','tie'):r.fields[key][:]=0
        results=h.analyze(r)
        for side,flip in [('predicted',False),('reversed',True)]:
            q=results[side]['score']
            for src,ref in h.HISTORY.items():
                gains=r.membership('score',ref,flip)
                self.assertEqual(q['paths'][src]['both']['requests'],int(gains['both'].sum()))
                u=q['histories'][src]['anchors'][src]['both']
                self.assertEqual(u['only_measured']['requests'],0)
                v=q['paths'][src]['both']['current_effects']['delta']
                self.assertEqual(v['shape_C']['units']+v['access_C']['units']+
                     v['diagonal']['units']+v['access_M']['units']+v['shape_M']['units'],v['total']['units'])
            self.assertEqual(len(results[side]['levels']),84)

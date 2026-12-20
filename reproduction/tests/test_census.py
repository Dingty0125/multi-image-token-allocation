"""Structural and numerical checks for the all-page census. CPU, no model required."""
from copy import deepcopy
from itertools import product
from fractions import Fraction as F
import unittest
import numpy as np
from analysis import census as a
from rerun import census_records as c


class Inputs(unittest.TestCase):
    def test_schedule(self):
        n,m=4,3
        cells=[list(range(m)) for _ in range(n)]
        pages=[dict(slot=t,records=[dict(index=i,record=[t,i]) for i in range(n)]) for t in range(m)]
        good=dict(cells=cells,pages=pages)
        c.check_schedule(good,n,m)
        for path,replace in [(('pages',),pages[:-1]),(('pages',),pages[1:]+pages[:1]),
                    (('cells',),cells[:-1]),(('cells',1),[0,1]),(('cells',0),[0,1,1]),
                    (('cells',2),[1,0,2]),(('cells',2,0),False),(('pages',0,'slot'),True),
                    (('pages',1,'slot'),0),(('pages',1,'records'),pages[1]['records'][1:]),
                    (('pages',0,'records',1,'index'),0),(('pages',0,'records',0,'index'),False)]:
            z=deepcopy(good)
            u=z
            for j in path[:-1]:u=u[j]
            u[path[-1]]=replace
            with self.assertRaises(AssertionError):c.check_schedule(z,n,m)

    def test_old_cells(self):
        x=dict(panel='external',input=8,unit=0,id=0,inputs=['e'],parent='p',choices=[1],
               pages=[dict(slot=t,value=t+1) for t in range(4)])
        y=deepcopy(x);y['cells']=[[0,1,3]]
        y['pages'].pop(2)
        self.assertEqual(c.check_history(x,y),3)
        y['pages'][2]['value']=9
        with self.assertRaises(AssertionError):c.check_history(x,y)

    def test_same_call(self):
        seen={}
        self.assertEqual(c.check_repeat(seen,1,2,[1,3]),0)
        self.assertEqual(c.check_repeat(seen,1,2,[1,3]),1)
        self.assertEqual(c.check_repeat(seen,2,2,[1,3]),0)
        with self.assertRaises(AssertionError):c.check_repeat(seen,1,2,[1,4])

    def test_valid_grades(self):
        e=dict(file=1,pixel=[0,0,1],targets=[[1,2],[2],[0]],scores=[[-1,-1,-1],[-1,0,-1],[-1,-1,-1]])
        ans=[[[[.5,.5,7,0,0,0,0,0]]*len(t) for _ in range(3)] for t in e['targets']]
        row=dict(file=1,formats=['MP']*3,answers=ans,cells=[list(range(3)) for _ in range(3)],text=[37]*3)
        self.assertEqual(a.row_check(e,row),[0,1,0])
        for z,k in [(row['cells'],1),(ans[2],2),(ans[0][1],1),(row['text'],1)]:
            w=z.pop(k)
            with self.assertRaises(AssertionError):a.row_check(e,row)
            z.insert(k,w)


class Values(unittest.TestCase):
    def test_enumeration(self):
        for m,n in ((2,4),(3,3),(4,3)):
            for h in product(range(m),repeat=n):
                for i in range(n):
                    rows=a.coefficients(h,m,i)
                    for t,v in enumerate(rows):
                        own=float(h[i]==t)
                        b=sum(h[j]==t for j in range(n) if i!=j)/(n-1)
                        s=h.count(t)/n
                        r=float(t==0)
                        f=1/m
                        z=[own,b,f,r,s,own-f,2*b-own-f,b-f,own-b,own-r,b-r,2*b-own-r,s-r,s-f]
                        self.assertLess(max(abs(v-np.asarray(z))),1e-14)

    def test_no_duplicates_lost(self):
        bank=[[[1.,1.,2,0,0,0,0,0]],[[0.,0.,32,1,0,0,0,0]],[[.5,.5,32,0,1,1,0,0]]]
        y=a.per_request(bank,[2,1,1,0],0,'MP',F(1,4),{'main'},47)
        self.assertAlmostEqual(y['value'][0,1],1/3)
        self.assertAlmostEqual(y['value'][0,2],.5)
        self.assertEqual(y['physical']['last'],1)
        self.assertEqual(y['physical']['caps'],1)
        self.assertEqual(y['physical']['answer_text'],141)
        self.assertEqual(y['changes'],1)
        z=a.per_request(bank,[2,2,2,2],0,'MP',F(1,4),{'main'},47)
        p=a.summary([[z]],'main')
        self.assertIsNone(p['scores']['ANLS']['loss_given_change'])
        self.assertEqual(p['stability']['first_or_cap']['C-O'],[0.,0.])

    def test_single_emission(self):
        for h in ((0,1,1,0),(0,0,0),(1,1,2,2),(0,1,2)):
            m=3
            for i in range(len(h)):
                c0=a.coefficients(h,m,i)
                values=np.array([.5,1.,0.])
                for flags in product(range(2),repeat=3):
                    free=np.array(flags,dtype=bool)
                    choices=np.stack([np.where(free,v,values)@c0 for v in product(range(2),repeat=3)])
                    lo,hi=a.perturb(c0,values,free)
                    np.testing.assert_allclose(lo,choices.min(axis=0),atol=1e-13)
                    np.testing.assert_allclose(hi,choices.max(axis=0),atol=1e-13)

    def test_reserved_and_repeated(self):
        r=a.credits([[[.5,.5,1,0,0,0,0,0],[1.,1.,1,0,0,0,0,0]],[[0,1.,3,0,1,1,1,0]]])
        np.testing.assert_allclose(r,[[.75,.5,.75,.5],[0.,0.,1.,1.]])
        with self.assertRaises(AssertionError):a.credits([[[1,1,32,1,0,0,0,0],[0,0,31,0,0,0,0,0]]])


class Budget(unittest.TestCase):
    def test_log(self):
        import json
        z=dict(key='gcsm3',mode='dev',blocks=2,spec='spec',
               profiles=[dict(panel='external',pages=19,calls=19),dict(panel='long',pages=9,calls=9)],
               counts=dict(calls=28),seconds=9,setup=1,load=3)
        seq=['ACTIVE_START 1000000000','setup 2 dev spec']
        for j,p in enumerate(z['profiles']):
            seq.append(json.dumps({**p,'total':2,'peak_MB':8534,'block':1+j,'seconds':9+5*j,'accumulated':19+9*j}))
        seq+=['COMPLETE 14.02 28','ACTIVE_STOP 16000000000 0']
        body='\n'.join(seq)
        self.assertEqual(c.validate_elapsed(z,body)['wall'],15)
        for a0,b in [('28','29'),('14.02','9.02'),('spec','other'),('ACTIVE_STOP',''),
                    ('16000000000 0','16000000000 124'),('16000000000 0','16000000000'),
                    ('16000000000','243000000000'),('16000000000','1800000000'),
                    ('"block": 2','"block": 1'),('COMPLETE','Traceback COMPLETE')]:
            with self.assertRaises((AssertionError,ValueError)):c.validate_elapsed(z,body.replace(a0,b))

    def test_projection(self):
        p=a.doc.read()
        base=dict(key='lfeval3',load=4.,setup=7.,profiles=[],timing={},spec='b')
        for k in c.d.PANELS:
            for e in p[k]:
                base['profiles'].append(dict(panel=k,questions=len(e['targets']),pages=len(e['pixel']),stage=1.))
            base['timing'][k]=dict(stage=float(len(p[k])))
        def probe(k,a,b):
            return dict(key=k,probe={j:dict(times=[t]*5) for j,t in zip(c.d.PANELS,[a,b])},
                        setup=6.,load=5.,spec=k)
        old=probe('lasm3',.21,.10)
        fast=probe('gcsm3',.32,.15)
        self.assertFalse(c.projection(base,old,None)['eligible'])
        r=c.projection(base,old,fast)
        self.assertTrue(r['eligible'])
        self.assertAlmostEqual(r['base'],7.+5.+519+23459*.352+19213*.23)
        self.assertFalse(c.projection(base,old,probe('gcsm3',1.,1.))['eligible'])
        self.assertFalse(c.projection(base,probe('lasm3',1.,1.),fast)['eligible'])

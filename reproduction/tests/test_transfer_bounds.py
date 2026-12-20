"""Exercise page-only and response envelopes without the real displays."""
import unittest
from fractions import Fraction as F
from itertools import product,permutations
from analysis import transfer_data as d,transfer_bounds as s
from rerun import transfer_labels as src


class TestCertificate(unittest.TestCase):
    def test_prediction_failure(self):
        for case,lo in [('A',F(-7,110)),('B',F(9,550))]:
            views=d.synthetic(case)
            book={}
            obj=s.single(views,('J','J0'),book,labels=True)
            self.assertEqual(obj['p']['exact'],'9/11')
            self.assertEqual(obj['uniform']['exact'],'1/2')
            z=obj['bounds']['J']
            self.assertEqual(z['signs']['80']['cheap'],'both')
            for mode in ('exact','floor'):
                w=z['lower']['limits']['80'][mode]
                self.assertFalse(w['mixed'])
                self.assertEqual(F(w['value_exact']),lo)
                self.assertEqual(F(w['c_exact']),d.FLOOR)
                actions=book[w['record']]['witness']['slots']
                rows,_,_=d.table(views)
                values=d.evaluate(rows,actions)
                self.assertEqual(d.transform(values,'J'),lo)
            self.assertEqual(z['signs']['80']['floor'],'positive' if case=='B' else 'both')

    def test_conflict(self):
        views=[dict(group=0,pages=3,labels=[[0,1],[0,1],[1],[1,1]])]
        v,_,p=d.table(views)
        for r in product(range(3),repeat=4):
            c,o,z,_=d.evaluate(v,r)
            self.assertLessEqual(abs(o-p),1-c)
            self.assertEqual(z,F(1,3))
        study=s.single(views,('J','J0'),{},labels=True)
        self.assertEqual(study['bounds']['J']['signs']['80']['floor'],'infeasible')

    def test_hold_weights(self):
        views=[dict(group=0,pages=2,labels=[[0],[0]]),dict(group=0,pages=2,labels=[[1]]),
               dict(group=1,pages=2,labels=[[0],[1]])]
        self.assertEqual(d.table(views)[2],F(2,5))
        self.assertEqual(d.table(views,equal=True)[2],F(1,2))

    def test_partner_payoffs(self):
        raw=[[F(1),F(0)],[F(3,5),F(1,2)],[F(0),F(1)],[F(1),F(1)]]
        v=list(d.columns(raw,F(1,4),True))
        for acts in product(range(2),repeat=4):
            own,other,z,delta=d.evaluate(v,acts)
            self.assertEqual(own,d.mean(raw[i][acts[i]] for i in range(4)))
            self.assertEqual(other,d.mean(raw[i][acts[j]] for i,j in permutations(range(4),2)))
            def scenario(a):
                return d.mean((raw[i][acts[i]]+raw[i][acts[i^a]])/2 for i in range(4))
            self.assertEqual(scenario(1)-(scenario(2)+scenario(3))/2,delta)

    def test_external_filter(self):
        def pack(q,items):return dict(doc_id='p',question=q,evidence_pages=str(items))
        data,counts=src.external_views([pack('a',[0]),pack('b',[1]),pack('c',[1,1]),pack('d',[0]),
                                      pack('d',[]),pack('e',[1]),pack('e',[0]),pack('f',[1,2])])
        self.assertEqual(data['external'][0]['labels'],[[0],[1],[1]])
        self.assertEqual(data['external_fractional'][0]['labels'][-1],[1,0])
        self.assertEqual([counts[k] for k in ('mixed','discordant','multi_only','repeat_ids')],[1,1,1,1])
        with self.assertRaises(AssertionError):src.external_views([pack('a',[-1])])

    def test_null(self):
        ext=[dict(group=0,pages=1,labels=[[0],[0]])]
        study=s.labels('external',ext,{})
        t,u=[v['bounds']['J0'] for v in study['variants'].values()]
        self.assertEqual(t['signs']['80']['exact'],'infeasible')
        self.assertEqual(u['signs']['80']['floor'],'positive')
        self.assertEqual(u['lower']['limits']['80']['floor']['value_exact'],'4/5')
        self.assertTrue(u['lower']['limits']['80']['floor']['mixed'])

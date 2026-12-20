"""The all-recipient and two-request workloads use the same calls with different weights."""
from fractions import Fraction as F
from unittest import TestCase, mock
from analysis import order_inputs as order


class CensusPair(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = order.DATA/'transfer'
        cls.obj,cls.grades = order.census.read(cls.root)

    def test_modes_and_incomplete_pages(self):
        for alter in ('mode','physical','cells'):
            table = self.grades.copy()
            if alter=='cells':
                first = self.grades['long'][0]
                table['long'] = [dict(first,cells=[first['cells'][0][1:]]+first['cells'][1:])]+self.grades['long'][1:]
            else:
                table[alter] = 'incomplete'
            with self.subTest(change=alter), mock.patch.object(order.census,'read',return_value=(self.obj,table)):
                with self.assertRaises((AssertionError,ValueError)):
                    order.documents('answers-mp',order.DATA)

    def test_actual_suppliers(self):
        for name,key in (('mp','long'),('external','external')):
            cases=order.documents('answers-'+name,order.DATA)['answers']
            self.assertEqual(len(cases),order.census.SIZES[key][0])
            differences=0
            for x,e,t in zip(cases,self.obj[key],self.grades[key],strict=True):
                n=x.n
                self.assertEqual(x.mass,n*order.doc.weight(self.obj,key,e,False))
                self.assertIsNone(x.Z)
                own=other=everyone=F(0)
                for i,p in enumerate(map(order.doc.choice,e['scores'])):
                    for j,calls in enumerate(t['answers']):
                        value=sum((F(a[0]) for a in calls[p]),F(0))/len(calls[p])
                        self.assertEqual(x.table[i][j],value)
                        everyone+=value/(n*n)
                        if i==j:own+=value/n
                        else:other+=value/(n*(n-1))
                self.assertEqual(x.C,own)
                self.assertEqual(everyone,(own+(n-1)*other)/n)
                pair=(own+other)/2
                self.assertEqual(everyone-pair,(2-n)*(own-other)/(2*n))
                differences+=int(everyone!=pair)
            self.assertGreater(differences,0)

import itertools
import unittest
from analysis.wording import DATA,WORDS,DOSES,basic,choose,expand,index,load

def pair(correct):
    orders=[]
    for f,choices in enumerate(correct):
        reads=[]
        for j in range(9):
            y=[]
            for k in range(11):
                d=(k-1)%2 if k else j%2
                v=int(j<8 and j//2==0)
                which=d if v else 1-d
                y.append([int(t==which) for t in (0,1)])
            reads.append({'score':y})
        orders.append(dict(routes={'signed':choices},reads=reads))
    return dict(group=0,orders=orders)

class WordingTests(unittest.TestCase):
    def test_construction(self):
        ids=[index(k,dose) for dose in DOSES for k in range(2)]
        self.assertEqual(ids,[0]+list(range(11)))
        good=pair(([0,1,1,0],[1,0,0,1]))
        wrong=pair(([1,0,0,1],[0,1,1,0]))
        data={'split':'dev','pairs':[good,wrong]}
        chosen,x=choose(data)
        self.assertEqual(chosen,WORDS[0])
        self.assertEqual(list(x.values()),[1,0,0,0])
        self.assertEqual(basic(good,'score')['R7.original'],1)
        self.assertEqual(basic(good,'score')['N.original'],1)
        self.assertEqual(basic(wrong,'score')['N.original'],1)
        self.assertEqual(basic(wrong,'score')['base.original'],0)
        self.assertEqual(basic(good,'score')['base.original'],1)
        plain=expand(data,'original')[0]
        self.assertEqual(plain['P.D-original'],0)
        self.assertAlmostEqual(plain['G.bare'],.5-1)
        with self.assertRaises(ValueError):
            choose(dict(data,split='eval'))

    def test_measured_data(self):
        for path in DATA.glob('*.json.gz'):
            d=load(path)
            k=d['name']
            chosen,stats=choose(load(DATA/(k[:2]+'dev'+k[-1]+'.json.gz')))
            self.assertEqual(stats[chosen],max(stats.values()))
            for y in expand(d,chosen):
                for style in WORDS:
                    self.assertAlmostEqual(y['P.'+style],y['A7.'+style]-y['A1.'+style])
                    self.assertAlmostEqual(y['G.'+style],y['weight.'+style]-y['base.'+style])
                    for dose in DOSES:
                        end=str(dose)+'.'+style
                        self.assertAlmostEqual(y['R'+end]+y['Q'+end]+y['other_neither'+end],1)
                        self.assertAlmostEqual(y['A'+end]+y['F'+end]+y['self_neither'+end],1)

if __name__=='__main__':unittest.main()

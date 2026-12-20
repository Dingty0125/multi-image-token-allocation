"""Independent small-case text comparison and alias checks."""
import unittest
from itertools import product
import numpy as np
from analysis import question_groups as group, text_effect as e, text_transfer as xt


def tables(aligned=False, aliases=False):
    views,loc,joint,bank = [],{'3':[],'7':[]},[],[]
    for d in (0,1):
        q = []
        for i in range(4):
            slot = (i//2)^d
            q.append(dict(large=slot,small=slot,selector_text=100))
        views.append(dict(questions=q))
        def val(i,slot):
            v = float((i//2)^d == slot)
            return [v,v,3,0,1,1,0,0]
        joint.append([dict(reader_text=25,calls={k+str(t):val(i,t) for k in ('ratio','one')
                                               for t in (0,1)}) for i in range(4)])
        bank.append([dict(text=25,calls={k:[val(i,t)] for t,k in enumerate(['first','second'])},
                          scores=[0 if j == q[i]['large'] else -1 for j in range(2)])
                     for i in range(4)])
        for k in loc:
            masks = {}
            records = [dict(reader_text=25,calls={}) for i in range(4)]
            for b in range(4):
                for tag in ('b384','ratio0','ratio1'):
                    key = f'r{b}.'+tag
                    slot = int(tag[-1]) if tag != 'b384' else (0 if aliases else q[b]['large'])
                    masks[key] = tag if aliases else key
                    for i,r in enumerate(records):
                        r['calls'][key] = val(i,slot)
            loc[k].append(dict(records=records,masks=masks))
    return views,(loc,joint,bank)


class CheckTransfer(unittest.TestCase):
    def test_alias(self):
        p = group.plan(4,group.encode(['a','a','b','b']))
        for flag in (False,True):
            views,source = tables(aliases=flag)
            for name in e.MODELS:
                (lev,out,price),flags = xt.realization(name,views,source,0,p)
                z = lev[e.stats.METRICS[0]]
                expected = 1536 if name.endswith('.E') or name.startswith('joint') or name=='bank' else 2304
                self.assertTrue(all(t['visual']==expected for t in price.values()))
                if flag and name.endswith('.E'):
                    self.assertTrue(np.all(out == 0))
                    self.assertEqual(z['Near'],z['Far'])
                    continue
                self.assertAlmostEqual(z['Near'],1.)
                self.assertAlmostEqual(z['Uniform'],2/3)
                self.assertAlmostEqual(z['Far'],.5)
                self.assertAlmostEqual(out[0,0,0],.5)
                self.assertAlmostEqual(out[0,0,1],-.5)
                self.assertAlmostEqual(out[0,1,1],-1/3)

    def test_odd_uniform(self):
        for n in range(2,9):
            plan = group.plan(n,group.encode([str(k%3) for k in range(n)]))
            values = [[k%3 for k in range(n)]]
            small = [[0]*n]
            out,diag = e.events(plan,values,small,3,False)
            for law,prob in out.items():
                self.assertAlmostEqual(prob.sum(), n)
                self.assertAlmostEqual(prob[0,:,0].sum(), values[0].count(0)*(1-n%2/n)+n%2)
            self.assertEqual(diag['long_supplier'],(n-n%2)/(2*n))

    def test_exact_zero(self):
        for n in [2,3,4,8,17]:
            p = group.plan(n,group.encode(['!']*n))
            slots = [[i%2 for i in range(n)]]
            coeff,_ = e.events(p,slots,slots,2,False)
            scores = np.ones((4,1,n,2,5))
            scores[...,1::2] = 0
            _,y = e.evaluate(scores,coeff,p)
            self.assertTrue(np.all(y == 0))


if __name__ == '__main__':
    unittest.main()

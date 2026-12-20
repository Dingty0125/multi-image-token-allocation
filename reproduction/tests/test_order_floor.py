"""Small brute-force checks of the all-workload grade bounds."""
from fractions import Fraction as F
from itertools import permutations,product
from unittest import TestCase
from analysis import order_floor as w,order_scores as common


def construct(paths,targets,free):
    n=len(targets)
    rows=[[common.Call('p'+str(p),F(x),p,2,(i,p) in free,(i,p) in free)
           for p,x in enumerate(t)] for i,t in enumerate(targets)]
    table=[[q[p] for q in rows] for p in paths]
    view=common.Execution(n,table,{},dict(Shared=common.charge(384,768,0,110,88,0,0,2)),rows)
    return common.Case(0,[0],F(1),[view])


class Guarantees(TestCase):
    def test_column_capacity(self):
        for scores in ([1],[0,1],[0,2,1],[2,-1,0,4],[-5,2,1,1,7]):
            n=len(scores)
            values=[F(sum(v*c for v,c in zip(scores,p)),n) for p in product(range(3),repeat=n) if sum(p)==n]
            self.assertEqual(w.capped(scores),min(values))

    def test_all_certified_derangements(self):
        for order in ((0,1,0,1),(1,0,2),(0,0,0),(1,0)):
            n=len(order)
            m=max(2,max(order)+1)
            known=[[F((j+2*i)%4,3) for j in range(m)] for i in range(n)]
            free=[(0,0),(0,1),(1,m-1)]
            case=construct(order,known,free)
            r,ledger=w.display(case)
            allcols=[]
            for replace in product((0,1),repeat=len(free)):
                values=[row[:] for row in known]
                for (i,j),value in zip(free,replace):values[i][j]=F(value)
                table=construct(order,values,())
                own=table.C
                flat=table.Z
                info=w.checks.analyze(table.table,[own]*n)
                low=info['second']['Low']
                independent=w.mean(min(table.table[i][j] for i in range(n) if i!=j) for j in range(n))
                for seq in permutations(range(n)):
                    if any(i==j for i,j in enumerate(seq)):continue
                    other=w.mean(table.table[i][j] for i,j in enumerate(seq))
                    allcols.append((own-flat,2*low-own-flat,2*other-own-flat,other-flat,independent-flat))
            for key,values in zip(w.TERMS,zip(*allcols)):
                got=ledger['risk']['first']['lower'][key]
                if key=='J_L':self.assertLessEqual(got,min(values))
                else:self.assertEqual(got,min(values))
                self.assertLessEqual(got,r[key])

    def test_no_uncertain_grade(self):
        for seq in ((0,0,0),(0,1,0)):
            case=construct(seq,[(1,0),(0,1),(1,1)],())
            r,l=w.display(case)
            self.assertEqual(l['constant'],seq==(0,0,0))
            for k in w.TERMS:
                self.assertEqual(r[k],r['first.'+k])
                self.assertEqual(r[k],r['any_tie.'+k])

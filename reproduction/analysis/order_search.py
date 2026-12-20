"""Optional search. Every proposal is verified from the archived data without SciPy."""
from argparse import ArgumentParser
from fractions import Fraction as F
import json
from pathlib import Path
from . import order_types as t


def quantize(code,p,x,y):
    # At this grid spacing all bounds are integers in final coordinate units.
    scale = 10**10
    p = F(round(float(p)*scale),scale)
    x,y = F(float(x)),F(float(y))
    shrink = [F(1)]
    for a,b,c,d in t.inequalities(code):
        if a*x+b*y>0:shrink.append((c+d*p)/(a*x+b*y))
    grid = 4*scale
    x,y = (F(int(u*min(shrink)*grid),grid) for u in (x,y))
    assert t.feasible(code,p,x,y)
    return list(map(str,(p,x,y)))


def solve(book,common):
    import numpy as np
    from scipy.optimize import linprog
    n = len(book)
    width = 2*n+(1 if common else n)+1
    # (p, x, y) columns for each case, with a shared p column in the common-rate LP.
    def cols(i):
        return [2*n+(0 if common else i),2*i,2*i+1]
    obj = np.zeros(width)
    obj[-1] = -1
    a,b = [],[]
    for c,s in t.SIDES:
        row = np.zeros(width)
        rhs = F()
        for i,u in enumerate(book):
            mass = t.linform(u,c,s)
            row[cols(i)] -= np.array(mass[1:],float)/n
            rhs += mass[0]/n
        row[-1] = 1
        a.append(row)
        b.append(float(rhs))
    for i,u in enumerate(book):
        for x,y,z,v in t.inequalities(u.code):
            row = np.zeros(width)
            row[cols(i)] = -v,x,y
            a.append(row)
            b.append(float(z))
    limits = [(None,None)]*(2*n)+[(0,1)]*(1 if common else n)+[(None,None)]
    r = linprog(obj,A_ub=a,b_ub=b,bounds=limits,method='highs-ds',
                options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    assert r.success,r.message
    actions = [quantize(u.code,*r.x[cols(i)]) for i,u in enumerate(book)]
    prices = [max(0,round(-float(z)*10**12)) for z in r.ineqlin.marginals[:len(t.SIDES)]]
    labels = [list(v) for v in t.SIDES]
    prop = dict(kind='common' if common else 'case',order=labels,actions=actions,
                prices=[str(F(v,sum(prices))) for v in prices])
    verified = t.verify(book,prop,common)
    assert float(verified['lower'])-1e-8<=-r.fun<=float(verified['upper'])+1e-8
    print(prop['kind'],verified['verdict'],*[float(verified[k]) for k in ('lower','upper','gap')])
    return prop


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    book = t.read()
    proposals = {k:solve(book,k=='common') for k in ('common','case')}
    with args.output.open('x') as f:json.dump(proposals,f,indent=2)


if __name__=='__main__':main()

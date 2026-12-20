"""Exact sensitivity to unqueried reader actions. Python standard library only."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path

TERMS=('O','C-Z','O-Z','J')


def number(x):
    return dict(value=float(x),exact=str(x))


@dataclass(frozen=True)
class Cell:
    row:int
    slot:int
    selected:bool
    w:F
    r:F
    m:int
    grade:object

    def slope(self,term):
        assert term in TERMS
        c=int(self.selected)
        z=F(1,self.m)
        return {'O':self.r,'C-Z':c-z,'O-Z':self.r-z,'J':2*self.r-c-z}[term]


def value(x):
    if type(x) not in (int,float,str,F):raise ValueError('supply a grade as a scalar or a fraction')
    result=F(str(x)) if type(x) is float else F(x)
    if result<0 or result>1:raise ValueError('grades must be from zero to one')
    return result


def prepare(galleries):
    if type(galleries) is not list or not galleries:raise ValueError('no displays')
    sizes=Counter()
    den={}
    provided=set()
    for g in galleries:
        if type(g) is not dict or set(g)-{'group','pages','chosen','grades','denominator'}:
            raise ValueError('unrecognized display fields')
        k=g.get('group')
        if type(k) not in (int,str):raise ValueError('provide a group identity')
        m=g.get('pages')
        if type(m) is not int or m<2:raise ValueError('need two or more pages')
        a=g.get('chosen')
        if type(a) is not list or not a or any(type(i) is not int or not 0<=i<m for i in a):
            raise ValueError('provide selected indices in 0 through pages minus one')
        sizes[k]+=len(a)
        if 'denominator' in g:
            d=g['denominator']
            if type(d) is not int or den.setdefault(k,d)!=d:raise ValueError('inconsistent denominators')
        if 'grades' in g:
            if type(g['grades']) is not list or len(a)!=len(g['grades']):raise ValueError('grade count')
            for x in g['grades']:value(x)
        if len(a)>1:provided.add('grades' in g)
    for k,n in sizes.items():
        if den.setdefault(k,n)<n:raise ValueError('denominator smaller than the recorded component')
    if len(provided)!=1:raise ValueError('need repeated displays with all or no selected grades')
    norm=sum(F(len(g['chosen']),den[g['group']]) for g in galleries if len(g['chosen'])>1)
    cells=[]
    i=0
    for g in galleries:
        a=g['chosen']
        n=len(a)
        if n<2:continue
        freq=Counter(a)
        w=1/(norm*den[g['group']])
        for j,pos in enumerate(a):
            for t in range(g['pages']):
                v=value(g['grades'][j]) if 'grades' in g and t==pos else None
                r=F(freq[t]-int(t==pos),n-1)
                cells.append(Cell(i,t,t==pos,w,r,g['pages'],v))
            i+=1
    assert sum(c.w for c in cells if c.selected)==sum(c.w*c.r for c in cells)==1
    return cells


def optimum(items,mass,sign):
    """Optimize over a weighted box, possibly restricted to an exact total."""
    assert sign in (1,-1)
    if not items:
        if mass is not None and mass:raise ValueError('infeasible fixed mass')
        return F(0)
    rows=sorted((sign*q,w) for q,w in items)
    assert all(w>0 for q,w in rows)
    if mass is None:return sign*sum(min(F(0),q)*w for q,w in rows)
    if not 0<=mass<=sum(w for q,w in rows):raise ValueError('infeasible total credit')
    rest=mass
    result=F(0)
    for q,w in rows:
        take=min(w,rest)
        result+=take*q
        rest-=take
        if not rest:break
    assert rest==0
    price=q
    assert result==price*mass+sum(min(a-price,F(0))*b for a,b in rows)
    return sign*result


def bound(cells,own=None,uniform=None):
    if not __debug__:raise RuntimeError('enable assertions to check the reported endpoints')
    m={t.m for t in cells}
    first=[t for t in cells if t.selected]
    fixed=all(t.grade is not None for t in first)
    if fixed:
        total=sum(t.w*t.grade for t in first)
        if own is not None and value(own)!=total:raise ValueError('inconsistent own score')
        own=total
    elif own is None or any(t.grade is not None for t in first):
        raise ValueError('need the global own score or all selected grades')
    own=value(own)
    rest=None
    if uniform is not None:
        if len(m)!=1:raise ValueError('a global uniform score here requires common slot count')
        uniform=value(uniform)
        rest=next(iter(m))*uniform-own
    result={}
    for term in TERMS:
        base=F(0)
        other=[]
        given=[]
        for x in cells:
            v=x.slope(term)
            if not x.selected:other.append((v,x.w))
            elif fixed:base+=x.w*v*x.grade
            else:given.append((v,x.w))
        endpoints=[base+optimum(given,None if fixed else own,s)+optimum(other,rest,s) for s in (1,-1)]
        assert endpoints[0]<=endpoints[1]
        result[term]=dict(lower=number(endpoints[0]),upper=number(endpoints[1]))
    return dict(own=number(own),uniform=number(uniform) if uniform is not None else None,
                selected_scores=fixed,limits=result,**decision(result),
                positive=F(result['O-Z']['lower']['exact'])>0,
                majority=all(F(result[k]['lower']['exact'])>0 for k in ('C-Z','J')))


def sign(limit):
    """Return whether a quantity is strictly positive, or None if this is still open."""
    lo=F(limit['lower']['exact'])
    hi=F(limit['upper']['exact'])
    if lo>hi:raise ValueError('reversed interval')
    if lo>0:return True
    if hi<=0:return False
    return None


def decision(limits):
    v={key:sign(limits[key]) for key in ('J','C-Z')}
    return dict(positive_signs=v,complete=all(a is not None for a in v.values()))


def undecided(report):
    for k in ('J','C-Z'):
        if report['positive_signs'][k] is None:return k
    return None


def next_actions(cells,term='J'):
    if term not in TERMS:raise ValueError('unknown diagnostic')
    return sorted((x for x in cells if not x.selected),
                  key=lambda x:(-x.w*abs(x.slope(term)),x.row,x.slot))


def conditional(cells,available):
    """Bounds with selected grades and only the supplied additional off-diagonal calls."""
    if not __debug__:raise RuntimeError('enable assertions to check the reported endpoints')
    if type(available) is not dict or any(type(i) is not int or type(t) is not int for i,t in available):
        raise ValueError('use integer row and slot indices')
    unknown={(x.row,x.slot) for x in cells if not x.selected}
    if not set(available)<=unknown:raise ValueError('only distinct extra actions can be graded')
    if any(t.selected and t.grade is None for t in cells):raise ValueError('need all selected grades')
    limits={}
    for term in TERMS:
        lo=hi=F(0)
        for x in cells:
            k=(x.row,x.slot)
            a=x.w*x.slope(term)
            if x.selected or k in available:
                z=x.grade if x.selected else value(available[k])
                lo+=a*z
                hi+=a*z
            else:
                lo+=min(a,0)
                hi+=max(a,0)
        limits[term]=dict(lower=number(lo),upper=number(hi))
    return dict(limits=limits,**decision(limits),positive=F(limits['O-Z']['lower']['exact'])>0,
                majority=all(F(limits[k]['lower']['exact'])>0 for k in ('C-Z','J')))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='JSON list of group, pages, chosen and optional grades')
    p.add_argument('--own',type=F)
    p.add_argument('--uniform',type=F)
    p.add_argument('--extra',type=Path,help='JSON list of [eligible input, slot, credit]')
    p.add_argument('--next',type=int,default=0)
    p.add_argument('--goal',choices=(*TERMS,'switch'),default='J')
    a=p.parse_args()
    if a.next<0:raise ValueError('negative batch size')
    cells=prepare(json.loads(a.input.read_bytes(),parse_float=F))
    report=bound(cells,a.own,a.uniform)
    extra={}
    if a.extra:
        if a.uniform is not None:raise ValueError('additional reads use the unknown-uniform calculation')
        for i,t,z in json.loads(a.extra.read_bytes(),parse_float=F):
            if type(i) is not int or type(t) is not int or (i,t) in extra:raise ValueError('invalid extra row')
            extra[i,t]=value(z)
        report.update(conditional(cells,extra))
    if a.next:
        if a.uniform is not None or not report['selected_scores']:
            raise ValueError('the next-call rule requires selected grades and no global uniform value')
        target=undecided(report) if a.goal=='switch' else a.goal
        report['goal']=target
        report['next']=[] if target is None else [
            [t.row,t.slot] for t in next_actions(cells,target) if (t.row,t.slot) not in extra][:a.next]
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()

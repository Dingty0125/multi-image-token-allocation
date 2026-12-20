"""Finite sensitivity of the same improvement contrast to grading and averaging.

One common nondecreasing transform fixes zero and one. Flags can separately
free any marked grade. Earlier matched tests and empirical bands are unchanged.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import lcm
from pathlib import Path
import json

from . import site_credit as sc


def binary(bits):
    o,z,h=bits
    gain=(1-o)*h
    return gain,gain*z,gain*(2*z-1)


def alternatives(bits,free):
    """One bit for each of the three grades, reused throughout the contribution."""
    assert len(bits)==len(free)==3 and set(bits+free)<={0,1}
    choices=list(product(*((0,1) if f else (y,) for y,f in zip(bits,free,strict=True))))
    return tuple(min(choices,key=lambda x:(direction*binary(x)[2],-binary(x)[0],x))
                 for direction in (1,-1))


# Use only plain binary tuples as keys. Fractions remain in the grades.
BIN=list(product(range(2),repeat=3))
CUT={(b,f):binary(b)+binary(alternatives(b,f)[0])+binary(alternatives(b,f)[1]) for b in BIN for f in BIN}
FIELDS=("G","R","C","low_G","low_R","low","high_G","high_R","high")


def sums(triples):
    return tuple(map(sum,zip(*triples,strict=True)))


def pack(values):
    return dict(zip(FIELDS[:len(values)],map(str,values),strict=True))


def sensitivity(rows,unit,scale=100):
    """Each row is a group, (O,Z,Hard), flags and a preview error indicator."""
    assert rows and unit in ("components","records")
    n=len(rows)
    groups=Counter(group for group,*_ in rows)
    denom=lcm(*groups.values()) if unit=="components" else 1
    factors=[denom//groups[g] if unit=="components" else 1 for g,*_ in rows]
    total=sum(factors)
    assert total==denom*(len(groups) if unit=="components" else n)
    multiplier=F(scale,total)
    boundaries={F(1)}
    base=[]
    for weight,(_,y,f,_) in zip(factors,rows,strict=True):
        assert len(y)==len(f)==3 and set(f)<={0,1}
        assert all(isinstance(a,(F,int)) and 0<=a<=1 for a in y)
        boundaries.update(F(v) for v in y if v>0)
        o,z,h=y
        g=max(0,h-o)
        r=max(0,min(z,h)-o)
        base.append(tuple(weight*x for x in (g,r,2*r-g)))
    measured=tuple(multiplier*z for z in sums(base))
    table=[]
    for threshold in sorted(boundaries):
        values=[0]*9
        for weight,(_,y,free,_) in zip(factors,rows,strict=True):
            bits=tuple(int(v>=threshold) for v in y)
            for j,a in enumerate(CUT[bits,free]):
                values[j]+=weight*a
        entry=tuple(multiplier*v for v in values)
        for start in (0,3,6):
            g,r,c=entry[start:start+3]
            assert c==2*r-g and 0<=r<=g
        assert entry[5]<=entry[2]<=entry[8]
        table.append((threshold,entry))
    prior=F()
    integral=[]
    for t,row in table:
        integral.append(tuple((t-prior)*v for v in row[:3]))
        prior=t
    assert sums(integral)==measured and prior==1
    def witness(column,which):
        v=which(row[column] for _,row in table)
        gain=max(row[column-2] for t,row in table if row[column]==v)
        t=next(t for t,row in table if row[column]==v and row[column-2]==gain)
        # Replay the witness at the selected threshold, setting free grades to endpoints.
        outcome=[F(),F(),F()]
        for weight,(_,y,f,_) in zip(factors,rows,strict=True):
            bits=tuple(int(z>=t) for z in y)
            new=bits if column==2 else alternatives(bits,f)[int(column==8)]
            assert all(s==u or r for s,u,r in zip(bits,new,f,strict=True))
            for j,e in enumerate(binary(new)):
                outcome[j]+=weight*multiplier*e
        assert outcome[0]==gain and outcome[2]==v
        return dict(value=str(v),threshold=str(t),**pack(outcome))
    return dict(n=n,groups=len(groups),unit=unit,scale=scale,
                errors=sum(e for _,_,_,e in rows),marked=sum(any(f) for _,_,f,_ in rows),
                measured=pack(measured),exact=pack(table[-1][1]),
                minimum=witness(2,min),maximum=witness(2,max),
                free_minimum=witness(5,min),free_maximum=witness(8,max),
                steps=[dict(threshold=str(t),**pack(row)) for t,row in table])


def document_rows(root,name,slots):
    pages=sc.pages
    tags,raw,unique,_=pages.read(root,name,slots)
    assert (pages.O,pages.Z,pages.H)==(6,7,3)
    for i,(group,_,_,_,slot,correct) in enumerate(tags):
        ix=sc.subset(pages.INDEX[slot],(6,7,3))
        assert slot==slots[i] and ix==((8,5,16),(0,3,10))[slot]
        y=tuple(sc.exact(raw["score"][i,j]) for j in ix)
        flags=tuple(int(raw["tie"][i,j] or raw["cap"][i,j]) for j in ix)
        assert tuple(x==1 for x in y)==tuple(bool(raw["exact"][i,j]) for j in ix)
        yield (group,y,flags,int(slot!=correct)),bool(unique[i])


def photo_rows(root):
    photos=sc.photos
    assert (photos.O,photos.Z,photos.H)==(6,7,3)
    for row in photos.rows(photos.read(root)):
        if row.tag=="familiar":
            continue
        y,free=(tuple(int(v) for v in sc.subset(x,(6,7,3))) for x in (row.y,row.flags))
        assert set(y+free)<={0,1}
        yield ((row.tag,row.pair),y,free,int(row.error))


def analyze(root=sc.pages.DATA):
    if not __debug__:
        raise ValueError("enable assertions")
    root=Path(root)
    photos=list(photo_rows(root))
    photo=sensitivity(photos,"records",scale=len(photos))
    assert len(photo["steps"])==1 and photo["n"]==3132 and photo["groups"]==557
    slots=sc.pages.preview.replay(root/"preview.json.gz")
    result={"photos":photo}
    for key in sc.pages.KEYS:
        raw=list(document_rows(root,key,slots))
        assert len(raw)==834 and sum(u for _,u in raw)==828
        cases={}
        for sample,data in (("all",[row for row,_ in raw]),("single",[row for row,u in raw if u])):
            cases[sample]={u:sensitivity(data,u) for u in ("components","records")}
        result[key]=cases
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=sc.pages.DATA)
    print(json.dumps(analyze(parser.parse_args().data),sort_keys=True,indent=2))

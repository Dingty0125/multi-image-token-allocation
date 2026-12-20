"""Observed coverage of nested weight sets and necessary first-layer odds.

Only the eleven previously declared answers enter. Ratios are nominal.
Image-odds examples concern exact positive inputs, not measured logits.
"""
from fractions import Fraction as F
from itertools import chain, product
from pathlib import Path
import json
from . import mass11 as base

LADDER=((252,),(36,),(144,),(72,216),(18,270),(9,279),(0,288))
DIRECTION=(216,252,270,279)
assert sorted(chain.from_iterable(LADDER))==list(base.MASS)
assert tuple(m for m in base.MASS if 144<m<288)==DIRECTION


def odds(a,b,c,d):
    """Ratios of visual attention masses for the ordinary and balanced site sets."""
    if min(a,b,c,d)<=0:raise ValueError("strictly positive key sums required")
    ordinary=F(a+b,c)
    split=F(a,c+d)
    required=(1+F(b,a))*(1+F(d,c))
    assert ordinary==required*split and required>1
    return ordinary,split,required


def example():
    # The same site counts allow both an exact 7:1 match and an
    # arbitrary increase in mismatch with no changes to the counts.
    unit=odds(144,108,36,108)
    other=odds(144,144,36,108)
    assert unit==(7,1,7) and other==(8,1,8)
    for k in (1,7,31,729):
        assert odds(k,1,k,1)[2]==F((k+1)**2,k**2)
        assert odds(1,k,1,1)[2]==2*(1+k)
    return [[str(v) for v in x] for x in (unit,other)]


def inspect(r):
    a={v for v,h in zip(base.MASS,r.y[:11],strict=True) if h}
    g=r.gain
    assert g==int(r.y[base.B]<r.y[base.O])
    intersection=int(252 not in a)+2*int(36 not in a)
    cells=[g*int(i==intersection) for i in range(4)]
    rest=[]
    menu=set()
    for extra in LADDER:
        menu.update(extra)
        rest.append(g*int(not (a & menu)))
    assert rest[0]==cells[1]+cells[3] and rest[1]==rest[2]==cells[3]
    assert rest==sorted(rest,reverse=True)
    # Missing a gain under this smaller menu requires failure at
    # four distinct calls. None is B or O. The eligibility flags can
    # therefore be varied independently of these calls.
    action=[base.MASS.index(t) for t in DIRECTION]
    allowed=[{0,1} if f else {y} for y,f in zip(r.y,r.flags,strict=True)]
    eligible={int(b<o) for b,o in product(allowed[base.B],allowed[base.O])}
    miss={1-max(a) for a in product(*(allowed[j] for j in action))}
    fixed={g*h for h in miss}
    recount={h*m for h,m in product(eligible,miss)}
    observed=g*int(not a.intersection(DIRECTION))
    assert observed in fixed and fixed<=recount
    assert rest[0]>=observed>=rest[-1]
    return cells,rest,[observed,min(fixed),max(fixed),min(recount),max(recount)]


def panel(items):
    out=[inspect(r) for r in items]
    cells,miss,positive=[[sum(x) for x in zip(*part,strict=True)] for part in zip(*out,strict=True)]
    gains=sum(r.gain for r in items)
    assert sum(cells)==gains
    return dict(both=cells[0],reverse_only=cells[1],forward_only=cells[2],neither=cells[3],
                gains=gains,miss=miss,positive=positive)


def analyze(root=base.ROOT):
    parts={t:[] for t in base.TAGS}
    for r in base.rows(Path(root)):parts[r.tag].append(r)
    parts["evaluation"]=[r for k in base.TAGS[1:] for r in parts[k]]
    parts["pool"]=parts["familiar"]+parts["evaluation"]
    return dict(add=[list(t) for t in LADDER],direction=list(DIRECTION),examples=example(),
                panels={k:panel(items) for k,items in parts.items()})


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,indent=2))

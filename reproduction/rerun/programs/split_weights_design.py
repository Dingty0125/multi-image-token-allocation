"""Independent suffix multipliers at a common visual budget, all orientations fixed."""
from factor_design import digest, quota, DIAGONAL, N, WIDTH, LIMIT, stopped, panels as text_panels
from fill8_design import prompts, panels as fill_panels
from hint_design import panels as hint_panels

# First-image site count and prefix sum, then both nominal suffix sums.
ROWS=((36,36,36,252),(144,144,0,288),(36,144,0,288),(36,144,36,288),(144,144,144,144),
      (252,144,288,36),(252,144,288,0),(144,144,288,0),(252,252,252,36),
      (36,36,36,252),(0,0,0,288),(36,144,36,252),(36,144,0,252),(144,144,144,144),
      (252,144,252,0),(252,144,252,36),(288,288,288,0),(252,252,252,36))
PREFIX=tuple(r[:2] for r in ROWS)
TWINS=tuple((PREFIX.index(key),j) for j,key in enumerate(PREFIX) if j!=PREFIX.index(key))
assert len(TWINS)==11 and len(set(PREFIX))==7 and len(set(ROWS))==15
assert tuple(i for i in range(9) if ROWS[i]==ROWS[i+9])==DIAGONAL

# 000, Mask, Keep, Hard, 101, X, 111 and Boost, in selected-image coordinates.
PROFILES=((144,144,144,144),(252,144,252,0),(144,144,288,0),(288,288,288,0),
          (252,144,252,36),(252,144,288,0),(252,252,252,36),(252,144,288,36))
assert all((0<k<WIDTH and 0<h<WIDTH) or (k==h==s and t==WIDTH-k) for k,h,s,t in ROWS)
assert [j for j,(_,_,s,t) in enumerate(ROWS) if s+t!=WIDTH]==[3,5,12,14]


def selected(slot):
    assert type(slot) is int and slot in (0,1)
    def row(k,h,s,t):
        return (WIDTH-k,WIDTH-h,t,s) if slot else (k,h,s,t)
    return tuple(ROWS.index(row(*x)) for x in PROFILES)


assert selected(0)==(4,14,7,16,15,6,8,5)
assert selected(1)==(4,12,1,10,11,2,0,3)
assert {ROWS[j] for s in (0,1) for j in selected(s)}==set(ROWS)


def recipe(order,pre):
    assert sorted(order)==list(range(18)) and type(pre) is bool
    return [(i,h,WIDTH-h) if pre else (i,s,t)
            for i,(_,h,s,t) in enumerate(ROWS[j] for j in order)]


def layout(weights):
    plan=quota(weights)
    pos=[plan[k//36] for k,_,_,_ in ROWS]
    for (k,_,_,_),row in zip(ROWS,pos,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*N
        assert sum(x<N for x in row)==k
    return pos


def orders(groups,panel):
    assert len(groups)=={"dev":1,"menu":693}[panel]
    schedule=[r["swap"] for _,r in groups]
    assert all(type(x) is bool for x in schedule) and sum(schedule)==len(groups)//2
    return [(v,panel=="dev") for v in schedule]


def panels(base="."):
    a,x=fill_panels(base)
    b,y=text_panels(base)
    c,z=hint_panels(base)
    assert x["inputs"]==y["inputs"]==z["inputs"]
    groups=dict(dev=a["dev"],menu=a["fill"]+b["text"]+c["hint"])
    for name,blocks in groups.items():
        orders(blocks,name)
    all_pairs=groups["dev"]+groups["menu"]
    assert len({key for key,_ in all_pairs})==694
    for field in ("uid","digest"):
        assert len({p[field] for _,r in all_pairs for p in r["images"]})==1388
    assert sum(2*len(prompts(r)) for _,r in groups["menu"])==4220
    return groups,dict(inputs=x["inputs"],manifests=[r["manifest"] for r in (x,y,z)],
                       pairs={s:digest(b) for s,b in groups.items()})

"""Fixed suffix menu. No label, grade, eligibility mask or predicted slot is loaded."""
from factor_design import digest, quota, DIAGONAL, N, WIDTH, LIMIT, stopped, panels as text_panels
from fill8_design import prompts, panels as fill_panels
from hint_design import panels as hint_panels

# Physical first-image sites, prefix sum, suffix sum. The other side gets the complement.
MASS=(0,9,18,36,72,144,216,252,270,279,288)
ROWS=((36,36,36),(144,144,0),(144,144,9),(144,144,72),(144,144,144),
      (144,144,216),(144,144,279),(144,144,288),(252,252,252),
      (36,36,36),(144,144,18),(36,144,36),(144,144,36),(144,144,144),
      (144,144,252),(252,144,252),(144,144,270),(252,252,252))
PREFIX=tuple(r[:2] for r in ROWS)
TWINS=tuple((PREFIX.index(key),j) for j,key in enumerate(PREFIX) if j!=PREFIX.index(key))
assert len(TWINS)==13 and len(set(PREFIX))==5 and len(set(ROWS))==15
assert tuple(i for i in range(9) if ROWS[i]==ROWS[i+9])==DIAGONAL
assert tuple(sorted(set(t for n,h,t in ROWS if n==h==144)))==MASS
assert MASS==tuple(WIDTH-s for s in reversed(MASS))


def selected(slot):
    """Canonical rows in the order of increasing weight on a supplied direction."""
    assert type(slot) is int and slot in (0,1)
    return tuple(ROWS.index((144,144,WIDTH-s if slot else s)) for s in MASS)


assert selected(0)==(1,2,10,12,3,4,5,14,16,6,7)
assert selected(1)==selected(0)[::-1]


def recipe(order,pre):
    assert sorted(order)==list(range(18)) and type(pre) is bool
    return [(i,ROWS[j][1 if pre else 2],WIDTH-ROWS[j][1 if pre else 2]) for i,j in enumerate(order)]


def layout(weights):
    plan=quota(weights)
    pos=[plan[k//36] for k,_,_ in ROWS]
    for (k,_,_),row in zip(ROWS,pos,strict=True):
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

"""Four query treatments at a fixed count and weight grid. No grade selects a direction."""
from polar_design3 import code,quota
from photo_match_design import (N,WIDTH,LIMIT,SIZES,digest,panels,prompts,preview_masks,
                                stopped,target,inventory)

MODES="PVDQ"
SPLITS=((144,252),(252,144),(144,36),(36,144))
ROWS=tuple((x,k,s) for x in MODES for k,s in SPLITS)+tuple(
    (x,k,k) for x in "PQ" for k in (36,144,252))
COUNT=len(ROWS)
assert COUNT==22 and len(set(ROWS))==COUNT
DIAGONAL=(16,17,18)
COPIES=tuple((j,j+3) for j in DIAGONAL)
# In addition to identical anchor copies, each Q uses a neutral cache at its own count.
TWINS=COPIES+tuple((j,ROWS.index(("Q",k,k))) for j,(x,k,s) in enumerate(ROWS) if x=="Q" and k!=s)
LEFT=tuple((ROWS.index((x,k,s)),ROWS.index((y,k,s)),k)
           for x,y in ("PV","QD") for k,s in SPLITS)
assert len(LEFT)==8 and len(TWINS)==7


def orders(groups,panel):
    """Both displays share a hash rank. The second pass moves every treatment by two blocks."""
    assert panel in SIZES and len(groups)==SIZES[panel]
    hashes=[code("prefix-query-order",*(r["qid"] for r in items)) for _,items in groups]
    assert len(set(hashes))==len(hashes)
    result=[None]*len(groups)
    for rank,j in enumerate(sorted(range(len(groups)),key=hashes.__getitem__)):
        result[j]=(rank%4,True)
    return result


def permutation(index):
    """Indices 0..3 are primary. Indices 4..7 exchange mode and anchor positions."""
    if type(index) is not int or index not in range(8):raise ValueError("invalid block order")
    repeat,r=divmod(index,4)
    blocks=[4*((j+r+2*repeat)%4)+i for j in range(4) for i in range(4)]
    anchors=[16+3*((j+repeat)%2)+i for j in range(2) for i in range(3)]
    result=blocks+anchors
    assert sorted(result)==list(range(COUNT))
    return result


def layout(weights):
    plan=quota(weights)
    grid=[plan[k//36] for _,k,_ in ROWS]
    for (_,k,_),row in zip(ROWS,grid,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*N
        assert sum(x<N for x in row)==k
    return grid


def recipe(order):
    assert sorted(order)==list(range(COUNT))
    return [(i,ROWS[j][2],WIDTH-ROWS[j][2]) for i,j in enumerate(order)]


def selected(slot):
    if type(slot) is not int or slot not in (0,1):raise ValueError("invalid direction")
    return (17,18-2*slot)+tuple(4*b+2*slot+c for b in range(4) for c in (0,1))

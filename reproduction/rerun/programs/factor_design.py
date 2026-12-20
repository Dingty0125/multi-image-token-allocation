"""Three independent image splits. This module loads no reference grades."""
from pathlib import Path
from hashlib import sha256
import re
import json
from itertools import product
from photo_match_design import N, WIDTH, LIMIT, stopped, digest, preview_masks, quota, parse

MANIFEST="c7e5b4a2da7448c149cfe67901268bc1e8905f4cd126b4ee3def585b80de1493"
SIZES={"dev":1,"text":226}
DIAGONAL=(0,4,8)
BITS=tuple(product((0,1),repeat=3))


def row_for(slot,bits):
    """Left-image counts, prefix sums and language suffix sums."""
    if type(slot) is not int or slot not in (0,1) or bits not in BITS:
        raise ValueError("invalid direction or treatment")
    return tuple((36 if slot else 252) if entry else 144 for entry in bits)


def grid_rows():
    # Keep the 14 diagonal and same-direction positions from the older
    # experiment. Fill the four other positions with the remaining triples.
    levels=(36,144,252)
    rows=[(k,s if pre else k,s) for pre in (True,False) for k in levels for s in levels]
    for i,favored in enumerate((0,1)):
        rows[(2,6)[i]]=row_for(favored,(0,1,0))
        rows[(15,11)[i]]=row_for(favored,(1,0,1))
    assert len(rows)==18 and len(set(rows))==15
    assert all(rows[j]==rows[j+9] for j in DIAGONAL)
    assert set(rows)=={row_for(slot,bits) for slot in (0,1) for bits in BITS}
    return tuple(rows)


ROWS=grid_rows()
PREFIX=tuple(r[:2] for r in ROWS)
TWINS=tuple((PREFIX.index(key),j) for j,key in enumerate(PREFIX) if j!=PREFIX.index(key))
assert len(TWINS)==11 and len(set(PREFIX))==7


def selected(slot):
    return tuple(ROWS.index(row_for(slot,bits)) for bits in BITS)


assert selected(0)==(4,14,2,5,7,15,16,8)
assert selected(1)==(4,12,6,3,1,11,10,0)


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


def prompts(row):
    q=row["prompts"]
    assert len(q)==len(set(q))==4
    tags=[]
    for i in (0,2):
        kind,name,neg=parse(q[i])
        assert (kind,neg)==("photo",0) and parse(q[i+1])==(kind,name,1)
        tags.append(name)
    assert len(set(tags))==2
    return list(q)


def orders(groups,panel):
    assert len(groups)==SIZES[panel]
    schedule=[r["swap"] for _,r in groups]
    assert all(type(x) is bool for x in schedule) and sum(schedule)==len(groups)//2
    return [(v,True) for v in schedule]


def panels(base="."):
    raw=(Path(base)/"factor-requests.json").read_bytes()
    assert sha256(raw).hexdigest()==MANIFEST
    obj=json.loads(raw)
    assert set(obj)=={"groups","inputs"}
    assert set(obj["inputs"])=={"photo_data","photo_audit"}
    assert all(re.fullmatch("[0-9a-f]{64}",v) for v in obj["inputs"].values())
    groups=obj["groups"]
    assert set(groups)==set(SIZES)
    used=set();keys=set()
    for panel,blocks in groups.items():
        orders(blocks,panel)
        for k,r in blocks:
            assert k not in keys and set(r)=={"prompts","images","swap"}
            keys.add(k)
            assert len(r["images"])==2
            for a in r["images"]:
                assert set(a)=={"uid","file","digest"}
                assert a["uid"] not in used and a["uid"].isdigit()
                assert re.fullmatch(r"[0-9]{12}\.jpg",a["file"])
                assert int(a["file"][:-4])==int(a["uid"])
                assert re.fullmatch("[0-9a-f]{64}",a["digest"])
                used.add(a["uid"])
            prompts(r)
    return groups,dict(inputs=obj["inputs"],manifest=MANIFEST,
                       pairs={s:digest(b) for s,b in groups.items()})

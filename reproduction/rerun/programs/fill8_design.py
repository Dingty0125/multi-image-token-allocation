"""The original two panels. Only the instruction, images and swap are available."""
from pathlib import Path
from hashlib import sha256
import re
import json
from photo_match_design import parse, digest

MANIFEST="ca567261fa985772d44571ee034384a76d006dc487e93f2a9dd4111eb8f3eaed"
SIZES={"dev":1,"fill":293}


def prompts(row):
    q=row["prompts"]
    assert len(q)==len(set(q)) in (2,4)
    tags=[]
    for i in range(0,len(q),2):
        kind,name,neg=parse(q[i])
        assert (kind,neg)==("photo",0) and parse(q[i+1])==(kind,name,1)
        tags.append(name)
    assert len(set(tags))*2==len(q)
    return list(q)


def orders(groups,panel):
    assert len(groups)==SIZES[panel]
    schedule=[r["swap"] for _,r in groups]
    assert all(type(x) is bool for x in schedule) and sum(schedule)==len(groups)//2
    return [(v,True) for v in schedule]


def panels(base="."):
    raw=(Path(base)/"fill-requests.json").read_bytes()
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
        for i,(k,r) in enumerate(blocks):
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
            assert len(prompts(r)) == (4 if panel=='dev' or i<136 else 2)
    return groups,dict(inputs=obj["inputs"],manifest=MANIFEST,
                       pairs={s:digest(b) for s,b in groups.items()})

"""Single-cue paired display. Every ordinal is read, independent of selection."""
from pathlib import Path
from hashlib import sha256
import re
import json
from photo_match_design import digest,parse

MANIFEST="607dbdf2fbe7cb59c0ca72bc2d0d3014e402d74b74e8f9368ef6b9634a1453a2"
SIZES={"dev":1,"hint":174}
WORDS=("unknown","first","second")
FIELDS=("",)+tuple("Preview choice: "+s+".\n" for s in WORDS)


def prompts(row):
    q=row["prompts"]
    assert len(q)==len(set(q))==2
    kind,name,negative=parse(q[0])
    assert (kind,negative)==("photo",0) and parse(q[1])==("photo",name,1)
    assert not any("Preview choice:" in s for s in q)
    texts=[field+s for s in q for field in FIELDS]
    assert len(texts)==len(set(texts))==8
    return texts


def orders(groups,panel):
    assert len(groups)==SIZES[panel]
    schedule=[r["swap"] for _,r in groups]
    assert all(type(x) is bool for x in schedule) and sum(schedule)==len(groups)//2
    return [(v,True) for v in schedule]


def panels(base="."):
    raw=(Path(base)/"hint-requests.json").read_bytes()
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

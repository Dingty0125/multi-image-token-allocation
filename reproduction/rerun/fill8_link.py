"""Compare the fourteen common rows between the two historical and complete grids."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from . import photo_match_check as old
from . import factor_check as grid
from fill_inputs import build, encode
from fill8_design import panels
from factor_design import ROWS, selected
from photo_match_design import panels as earlier, prompts
from polar_design3 import clean

SHARED = [i for i,(p,k,s) in enumerate(old.ROWS)
          if (k,s if p=="P" else k,s)==ROWS[i]]
assert set(range(18))-set(SHARED)=={2,6,11,15}
assert len(SHARED)==14


def read(p):
    return json.loads(p.read_bytes())


def selected_transition(left, right, label, start, finish):
    """Return canonical linked grades and eligibility under each batch's own prediction."""
    a,b=[selected(slot) for slot in (start,finish)]
    codes=[i for i in range(8) if a[i] in SHARED]
    assert len(codes)==6 and codes==[0,1,3,4,6,7]
    assert all(b[i] in SHARED for i in codes)
    def bits(row,idx):
        return "".join(str(int(clean(row["answers"][idx[i]]["pred"])==label)) for i in codes)
    x,y=bits(left,a),bits(right,b)
    return str(start)+x+">"+str(finish)+y


def compare(root, original=None):
    """Only complete traces may enter. Return counts and differences without strings."""
    root=Path(root)
    original=Path(original) if original is not None else root
    past,proof=earlier(original)
    inputs,here=panels(root)
    assert proof["inputs"]==here["inputs"]
    request,ref=build(root)
    assert encode(request)==(root/"fill-requests.json").read_bytes()
    assert encode(ref)==(root/"fill-references.json").read_bytes()
    newroot=root/"fppair7"
    assert read(newroot/"spec.json")["blocks"]==293
    assert all((newroot/f"{i:04d}.json").is_file() for i in range(293))
    summary={}
    start=0
    for panel,tag in (("familiar","fmseen7"),("single","fmnew7")):
        work=past[panel]
        diff=Counter()
        links=[Counter(),Counter()]
        before=read(original/tag/"spec.json")
        after=read(newroot/"spec.json")
        for k in ("versions","revisions","eos","width","sites","model","blocks"):
            if k=="blocks":
                assert before[k]==len(work)
            else:
                assert before[k]==after[k]
        for i,(handle,pair) in enumerate(work):
            ix=i+start
            entry=ref["groups"]["fill"][ix]
            assert (entry["panel"],entry["index"])==(panel,i)
            key,data=inputs["fill"][ix]
            assert data["prompts"]==prompts(pair)
            assert data["images"]==[{u:r[u] for u in ("uid","file","digest")} for r in pair]
            a,b=read(original/tag/f"{i:04d}.json"),read(newroot/f"{ix:04d}.json")
            assert a["key"]==handle and b["key"]==key
            assert a["images"]==b["images"]
            diff["images"]+=2
            for f,(x,y) in enumerate(zip(a["displays"],b["displays"],strict=True)):
                assert x["flip"]==y["flip"]==f
                for oldsig,newsig in zip(x["signal"],y["signal"],strict=True):
                    assert all(oldsig[k]==newsig[k] for k in ("term","visual","extra_text"))
                    diff["preview_pairs"]+=1
                    diff["preview_record_drift"]+=int(oldsig!=newsig)
                    diff["score_drift"]+=int(oldsig["scores"]!=newsig["scores"])
                diff["displays"]+=1
                scores=a["images"]["weights"][::1-2*f]
                da,pa,posa,sa=old.expected(scores)
                db,pb,posb,(pre,sb)=grid.expected(scores)
                assert np.array_equal(posa[:,SHARED],posb[:,SHARED])
                assert np.array_equal(sa[SHARED],sb[SHARED])
                ba=sa.copy()
                ba[9:]=0
                assert np.array_equal(ba[SHARED],pre[SHARED])
                for direction,(u,v) in enumerate(zip(x["passes"],y["passes"],strict=True)):
                    assert u["swapped"]==v["swapped"]==(data["swap"]^bool(direction))
                    for p,q,hashes in [(u,pa,da),(v,pb,db)]:
                        assert p["plan"]==q and p["details"]==dict(hashes,cache_bytes=2*28*18*306*2*512)
                    diff["prefix_rows"]+=len(SHARED)
                    for j,(left,right) in enumerate(zip(u["rows"],v["rows"],strict=True)):
                        assert left["user"]==right["user"] and left["pack"]==right["pack"]
                        assert left["suffix"]==right["suffix"]
                        diff["requests_in_both_orders"]+=1
                        target=entry["slots"][f][j]^f
                        label=clean(entry["ref"][target]["label"])
                        x0,x1=x["signal"][j//2]["scores"]
                        pred=int(x1<x0 if j%2 else x1>x0)
                        y0,y1=y["signal"][j//2]["scores"]
                        current=int(y1<y0 if j%2 else y1>y0)
                        if not direction:diff["slot_drift"]+=int(current!=pred)
                        pair_key=selected_transition(left,right,label,pred,current)
                        links[direction][pair_key]+=1
                        diff["changed_selected_vectors"]+=int(pair_key[1:7]!=pair_key[9:])
                        keep=[k for k in selected(pred) if k in SHARED]
                        assert len(keep)==6
                        for k in SHARED:
                            r=left["answers"][k]
                            z=right["answers"][k]
                            changes={fld:int(r[fld]!=z[fld]) for fld in
                                     ("tokens","gaps","generated","pred","margin","capped")}
                            changes["first_logits"]=int(left["first"][k]!=right["first"][k])
                            changes["tie"]=int((0 in r["gaps"])!=(0 in z["gaps"]))
                            changes["grade"]=int((clean(r["pred"])==label)!=(clean(z["pred"])==label))
                            diff["rows"]+=1
                            diff.update(changes)
                            if k in keep:
                                diff["selected"]+=1
                                diff.update({"selected_"+key_:value for key_,value in changes.items()})
        start+=len(work)
        n=2*len(work)*(8 if panel=="familiar" else 4)
        assert diff["requests_in_both_orders"]==n
        assert diff["rows"]==14*n and diff["selected"]==6*n
        assert all(sum(tab.values())==n//2 for tab in links)
        summary[panel]=dict(counts=dict(diff),primary=dict(links[0]),exchange=dict(links[1]))
    return summary


if __name__=="__main__":
    import sys
    assert __debug__ and 2<=len(sys.argv)<=3
    print(json.dumps(compare(*sys.argv[1:]),sort_keys=True,indent=2))

"""Independently regenerate the input manifest, verify all layouts and attach the grades."""
from pathlib import Path
import json
import sys
from .factor_check import (ROWS, LIMIT, digest, read, file_digest, item, check_sha, check_log,
                          check_pass, check_signal, expected, direction, grades, changes,
                          parse, request)
from fill8_design import panels, prompts, orders
from fill_inputs import build, encode

NAMES=("fpsm7","fppair7")
PANELS=("dev","fill")


def cue_side(text,ref,j,flip):
    src,_,negative=parse(text)
    assert src=="photo" and j%2==negative
    owners=[k for k in (0,1) if "query" in ref["ref"][k]]
    sides=[k for k in owners if request("photo",ref["ref"],k,negative)==text]
    assert sides==[owners[j//2]]
    selected=sides[0]^flip^negative
    assert selected==ref["slots"][flip][j]
    return selected


def recover(root,name):
    assert __debug__ and name in NAMES
    panel=PANELS[NAMES.index(name)]
    dev=panel=="dev"
    groups,proof=panels(root)
    cohort=groups[panel]
    spec=read(root/name/"spec.json")
    base=read(root/"pheval7/spec.json")
    assert spec["inputs"]==proof and spec["model"]=="7b" and spec["panel"]==panel
    assert spec["blocks"]==len(cohort) and spec["smoke"] is dev and spec["exchange"]=="all"
    assert spec["treatment"]=="complete-eight" and spec["split"]==("dev" if dev else "eval")
    assert spec["requests"]==dict(dev=8,fill=1716)[panel]
    assert spec["cap"]==LIMIT and spec["sites"]==384 and spec["width"]==288
    assert not spec["reader_reduced"] and spec["initial"] and not spec["tf32"] and spec["backend"]=="math"
    assert spec["settings"]==[list(v) for v in ROWS] and spec["dataset"]=="photo"
    assert spec["revisions"]==base["revisions"] and base["sources"].items()<=spec["sources"].items()
    assert spec["origin"]==file_digest(root/"pheval7/spec.json") and spec["versions"]==base["versions"]
    eos=spec["eos"]
    assert eos and eos==sorted(set(eos))
    rule=orders(cohort,panel)
    assert digest(rule)==spec["orders"]
    # Predictions need neither previous readings nor grades. Join annotations
    # only in the scoring path, on a directory containing both complete passes.
    references=None
    if not dev:
        assert all(item(root,name,i).is_file() and item(root,name,i).with_suffix(".log").is_file()
                   for i in range(len(cohort)))
        inference,local=build(root)
        assert encode(inference)==(root/"fill-requests.json").read_bytes()
        assert encode(local)==(root/"fill-references.json").read_bytes()
        references=local["groups"][panel]
        assert len(references)==len(cohort)==293
    parsed=[]
    resources=[];drift=[];lengths=[]
    for i,((uid,items),(swap,subset)) in enumerate(zip(cohort,rule,strict=True)):
        exchange=subset
        assert exchange
        path=item(root,name,i)
        block=read(path)
        assert uid==block["key"] and len(block["displays"])==2 and block["encoded"]>0
        pics=[q["uid"] for q in items["images"]]
        images=block["images"]
        texts=prompts(items)
        if not dev:
            ref=references[i]
            assert (ref["panel"],ref["index"])==(("familiar",i) if i<136 else ("single",i-136))
            assert ref["key"]==uid and [r["uid"] for r in ref["ref"]]==pics
            assert min(ref["votes"])>=5
            assert sum(ref["votes"])<=20
            assert ref["ref"][0]["q"]==ref["ref"][1]["q"]
        assert len(images["vision"])==len(images["visual"])==2
        for h in images["visual"]:check_sha(h)
        check_log(path,block,texts,swap,exchange)
        for flip,display in enumerate(block["displays"]):
            assert display["flip"]==flip and display["preview"]>0
            expected_grid=expected(images["weights"][::1-2*flip])
            assert len(display["signal"])==len(texts)//2 and len(display["passes"])==1+int(exchange)
            for t,b in enumerate(display["passes"]):
                drift+=check_pass(b,eos,dev,t==0,bool(swap^t),expected_grid,len(texts))
                resources.append(dict(**b["memory"],calls=b["calls"],prepare=b["prepare"],
                    stress=b["full"],encoded=block["encoded"],preview=display["preview"]))
            first=display["passes"][0]["rows"]
            if dev:
                assert first==display["passes"][1]["rows"]
                assert display["passes"][0]["stress"]==display["passes"][1]["stress"]
                assert first[-1]["suffix"]==spec["suffix"]["auxiliary"]
            if not flip:lengths.extend([r["suffix"] for r in first[:len(texts)]])
            for j,text in enumerate(texts):
                current=first[j]
                src,term,negative=parse(text)
                assert src=="photo" and negative==j%2
                signal=display["signal"][j//2]
                assert digest(term)==signal["term"]
                fresh=check_signal(signal)
                slot=direction(fresh,negative)
                alternate=display["passes"][1]["rows"][j]
                assert current["pack"]==alternate["pack"] and current["user"]==alternate["user"]
                record=dict(group=i,display=flip,iteration=j,slot=slot,swapped=int(swap),preview=fresh)
                if not dev:
                    actual=cue_side(text,ref,j,flip)
                    label=ref["ref"][actual^flip]
                    record.update(annotated=actual,consensus=ref["votes"][actual^flip],
                                  minimum=min(ref["votes"]),primary=grades(current["answers"],label),
                                  exchange=grades(alternate["answers"],label),
                                  layout_diff=changes(current,alternate,label))
                parsed.append(record)
    assert spec["suffix"]["real"][panel]==[len(lengths),min(lengths),max(lengths),digest(lengths)]
    assert len(parsed)==spec["requests"] and all("exchange" in v for v in parsed)==(not dev)
    assert max(z[2] for z in spec["suffix"]["real"].values())<=spec["suffix"]["auxiliary"]<=112
    assert len(drift)==(180 if dev else 0)
    out=dict(name=name,panel=panel,blocks=len(cohort),exchange=spec["exchange"],examples=parsed)
    return out,resources,drift

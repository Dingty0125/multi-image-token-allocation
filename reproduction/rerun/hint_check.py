"""Verify both layouts and the fixed token difference. Grade complete runs only."""
from .factor_check import (read,file_digest,item,check_sha,expected,check_log,check_pass,
                            check_signal,direction,grades,changes)
from factor_design import ROWS,LIMIT,digest
from hint_design import panels,prompts,orders,FIELDS
from hint_inputs import build,encode
from polar_design3 import parse,request

NAMES=("htsm7","hteval7")
PANELS=("dev","hint")


def cue_side(text,ref,j,flip):
    src,_,negative=parse(text)
    assert src=="photo" and j==negative
    # Only one image has a named cue. Absence reverses the target.
    sides=[k for k in (0,1) if "query" in ref["ref"][k]]
    assert len(sides)==1
    k=sides[0]
    assert request("photo",ref["ref"],k,j)==text and ref["positions"][j]==2*k+j
    actual=ref["slots"][flip][j]
    assert actual==k^flip^j
    return actual


def siblings(rows,field):
    assert len(rows)==4
    plain=rows[0]["user"]
    assert plain
    a,b,c=rows[1:]
    trios=[v["user"] for v in (a,b,c)]
    plus=len(trios[0])-len(plain)
    diff=[i for i,v in enumerate(zip(*trios,strict=True)) if len(set(v))>1]
    assert len(diff)==1
    k=diff[0]
    assert 0<=k<plus
    ids=[v[k] for v in trios]
    assert len(set(ids))==3
    assert field==dict(user=k,full=k+786,retained=k+306,ids=ids,added=plus)
    for row in (a,b,c):
        assert row["suffix"]==rows[0]["suffix"]+plus
        assert row["user"][plus:]==plain
        for tag in ("pos_sha","full_len","start","end"):
            assert row["pack"][tag]==a["pack"][tag]
    return [seq[:plus] for seq in trios]


def vision_evidence(vision,development):
    assert len(vision)==2
    for v in vision:
        check_sha(v["order_sha"])
        assert v["layer"]==31 and abs(v["mean"]-1)<3e-5
        if development:
            assert v["merger"] is True and .999<v["out_cosine"]<=1.001
        else:
            assert not ({"merger","out_cosine"}&v.keys())


def forced_evidence(batch):
    assert len(batch["rows"])==9 and all(t["pack"]["ids"] is True for t in batch["rows"])
    answers=batch["stress"]["answers"]
    assert len(answers)==18
    for a in answers:
        assert a["capped"] is True and a["generated"]==len(a["tokens"])==len(a["gaps"])==24
        assert all(type(i) is int and 0<=i<151665 for i in a["tokens"])
        assert all(type(x) in (int,float) and 0<=x<float("inf") for x in a["gaps"])


def require_agreement(examples):
    # Keep every request, including all four texts, until the error tally.
    # All per-call evidence is in the immutable pair records.
    counts={}
    disagreements=[]
    for r in examples:
        for tag,diff in r["layout_diff"].items():
            counts[tag]=counts.get(tag,0)+sum(diff)
        for cell,flag in enumerate(r["layout_diff"]["score"]):
            if flag:
                disagreements.append([r["group"],r["display"],r["iteration"],r["word"],cell,
                                      r["primary"]["score"][cell],r["exchange"]["score"][cell]])
    if disagreements:raise AssertionError("layout grade discrepancy",counts,disagreements)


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
    assert spec["treatment"]=="hint-factor" and spec["split"]==("dev" if dev else "eval")
    assert spec["requests"]==dict(dev=16,hint=2784)[panel]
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
        assert encode(inference)==(root/"hint-requests.json").read_bytes()
        assert encode(local)==(root/"hint-references.json").read_bytes()
        references=local["groups"][panel]
        assert len(references)==len(cohort)
    assert spec["suffix"]["checked"]==350
    anchors=None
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
            assert ref["key"]==uid and [r["uid"] for r in ref["ref"]]==pics
            assert min(ref["votes"])>=5
            assert sum(ref["votes"])<=20
            assert ref["ref"][0]["q"]==ref["ref"][1]["q"]
        assert len(images["vision"])==len(images["visual"])==2
        for h in images["visual"]:check_sha(h)
        vision_evidence(images["vision"],dev)
        check_log(path,block,texts,swap,exchange)
        for flip,display in enumerate(block["displays"]):
            assert display["flip"]==flip and display["preview"]>0
            expected_grid=expected(images["weights"][::1-2*flip])
            assert len(display["signal"])==len(texts)//8==1 and len(display["passes"])==1+int(exchange)
            for t,b in enumerate(display["passes"]):
                if dev:forced_evidence(b)
                drift+=check_pass(b,eos,dev,t==0,bool(swap^t),expected_grid,len(texts))
                for start in (0,4):
                    observed=siblings(b["rows"][start:start+4],spec["suffix"]["field"])
                    if anchors is None:anchors=observed
                    assert observed==anchors
                resources.append(dict(**b["memory"],calls=b["calls"],prepare=b["prepare"],
                    stress=b["full"],encoded=block["encoded"],preview=display["preview"]))
            first=display["passes"][0]["rows"]
            if dev:
                assert first==display["passes"][1]["rows"]
                assert display["passes"][0]["stress"]==display["passes"][1]["stress"]
                assert first[-1]["suffix"]==spec["suffix"]["auxiliary"]
            if not flip:lengths.extend([r["suffix"] for r in first[:len(texts)]])
            for number,text in enumerate(texts):
                j,word=divmod(number,4)
                original=items["prompts"][j]
                assert text==FIELDS[word]+original
                current=first[number]
                src,term,negative=parse(original)
                assert src=="photo" and negative==j
                signal=display["signal"][0]
                assert digest(term)==signal["term"]
                fresh=check_signal(signal)
                slot=direction(fresh,negative)
                alternate=display["passes"][1]["rows"][number]
                assert current["pack"]==alternate["pack"] and current["user"]==alternate["user"]
                record=dict(group=i,display=flip,iteration=j,word=word,slot=slot,swapped=int(swap),preview=fresh)
                if not dev:
                    actual=cue_side(original,ref,j,flip)
                    label=ref["ref"][actual^flip]
                    record.update(annotated=actual,consensus=ref["votes"][actual^flip],
                                  minimum=min(ref["votes"]),primary=grades(current["answers"],label),
                                  exchange=grades(alternate["answers"],label),
                                  layout_diff=changes(current,alternate,label))
                parsed.append(record)
    assert spec["suffix"]["real"][panel]==[len(lengths),min(lengths),max(lengths),digest(lengths)]
    assert len(parsed)==spec["requests"] and all("exchange" in v for v in parsed)==(not dev)
    assert max(z[2] for z in spec["suffix"]["real"].values())<=spec["suffix"]["auxiliary"]<=112
    assert len(drift)==(324 if dev else 0)
    if not dev:require_agreement(parsed)
    out=dict(name=name,panel=panel,blocks=len(cohort),exchange=spec["exchange"],examples=parsed)
    return out,resources,drift

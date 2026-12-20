"""Rebuild the two photographed panels, paired controls and the display and batch orders."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
if (HERE/"programs").is_dir():sys.path.insert(0,str(HERE/"programs"))
else:sys.path.insert(0,str(HERE/"gpu"))
from photo_match_design import ROWS,LIMIT,stopped,digest,panels,prompts,orders,pair_indices,target
from polar_design3 import clean,parse

NAMES=("fmsm7","fmseen7","fmnew7")
PANELS=("dev","familiar","single")
DRIFT=("pred","generated","capped","margin","first","score")
NEW_FIELDS=DRIFT+("tokens","gaps","tie","first_logits")


def read(path):
    return json.loads(path.read_bytes())


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def item(root,name,i):
    return root/name/f"{i:04d}.json"


def sha(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def check_sha(s):
    assert type(s) is str and len(s)==64 and all(v in "0123456789abcdef" for v in s)


def positions(length):
    grid=np.arange(384,dtype="<i8")
    cells=np.stack((grid*0,grid//24,grid%24))
    text=lambda a,b:np.broadcast_to(np.arange(a,b,dtype="<i8"),(3,b-a))
    return np.concatenate((text(0,15),15+cells,text(39,41),41+cells,text(65,65+length-785)),axis=1)


def expected(scores):
    assert len(scores)==2 and all(len(x)==384 and all(math.isfinite(v) for v in x) for x in scores)
    ranks=[np.argsort(-np.array(x),kind="stable")+i*384 for i,x in enumerate(scores)]
    ids=np.r_[15:399,401:785]
    length=786
    n=384
    rest=np.setdiff1d(np.arange(length),ids)
    tag=np.full(length,-1,dtype="<i8")
    tag[ids]=np.arange(2*n)
    template=positions(length)
    index=[];tags=[];before=[];after=[];order=[]
    for j in range(18):
        k=(36,144,252)[(j//3)%3]
        v=(36,144,252)[j%3]
        row=np.sort(np.r_[ranks[0][:k],ranks[1][:288-k]]).tolist()
        a=np.sort(np.r_[ids[row],rest])
        z=tag[a]
        assert np.array_equal(z[z>=0],row)
        assert int(((z>=0)&(z<n)).sum())==k and int((z>=n).sum())==288-k
        bias=np.where(z<0,0.,np.where(z<n,math.log(v/k),math.log((288-v)/(288-k))))
        index.append(a)
        tags.append(z)
        order.append(row)
        before.append(bias if j<9 else np.zeros_like(bias))
        after.append(bias)
    p=template[:,np.asarray(index)]
    u=np.asarray(before,dtype="<f4")
    t=np.asarray(after,dtype="<f4")
    description=dict(twins=9,layers=28,cut=u.shape[1],tags=sha(np.asarray(tags)),
                     position=sha(p),prefix=sha(u),suffix=sha(t))
    return description,digest(order),p,t


def verify_paths(r,eos,stress=False):
    q=r["pack"]
    p=positions(q["full_len"])
    assert sha(p)==q["pos_sha"] and int(p[0,-1])==q["end"]
    assert q["start"]==15 and len(r["user"])+5==r["suffix"]
    assert p.shape[-1]==r["suffix"]+786
    check_sha(q["text_sha"]);assert all(type(y) is int and y>=0 for y in r["user"])
    cut,layers=306,28
    return paths(r,eos,cut,layers,stress,r["suffix"])


def paths(r,eos,cut,layers,stress,suffix):
    ans=r["answers"]
    assert len(ans)==18
    steps=max(v["generated"] for v in ans)
    assert r["check"]==dict(cut=cut,layers=layers,seq=cut+suffix,verified=layers*2,
        hooks=steps*layers,steps=steps,active=[[k,288-k] for _,k,_ in ROWS])
    for v in ans:
        assert set(v)=={"generated","tokens","gaps","margin","pred","capped"}
        assert type(v["pred"]) is str and v["pred"].strip()==v["pred"]
        assert type(v["capped"]) is bool and type(v["generated"]) is int
        assert len(v["tokens"])==len(v["gaps"])==v["generated"] and v["margin"]==v["gaps"][0]
        if stress:
            assert v["capped"] and v["generated"]==LIMIT
            assert all(math.isfinite(t) and t>=0 for t in v["gaps"])
        else:
            cap,_,_=stopped(v["tokens"],v["gaps"],eos)
            assert cap==int(v["capped"])
    assert len(r["anchors"])==3
    for i,j in enumerate((0,4,8)):
        assert ans[j]==ans[j+9]
        check_sha(r["anchors"][i])
    assert len(r["first"])==18 and r["anchors"]==r["first"][:9:4]==r["first"][9::4]
    for h in r["first"]:check_sha(h)
    return steps


def verify_replay(r,dev,p,bias):
    a=r["answers"];n=r["check"]["layers"]
    assert dev["checked"]==n*2
    for k in ("tokens","gaps"):assert [v[k] for v in a]==dev[k]
    for k in ("direct","split"):check_sha(dev[k])
    for k in ("fresh","reversed"):
        assert dev[k]["checked"]==n*2 and dev[k]["rows"]==18
        check_sha(dev[k]["first"])
    assert dev["fresh"]["first"]==dev["split"]
    assert dev["fresh"]["matched"]==dev["reversed"]["matched"]==dev["matched"]==dev["calls"][1:]
    assert dev["matched"]==r["trail"]
    assert len(dev["drift"])==18
    for v in dev["drift"]:
        assert all(math.isfinite(y) for y in v.values()) and v["cos"]>.99 and v["top"] in (0.,1.)
    count=r["check"]["steps"]
    length=r["check"]["seq"]
    cut=r["check"]["cut"]
    assert p.shape==(3,18,cut) and bias.shape==(18,cut)
    pos=positions(r["pack"]["full_len"])[:,-r["suffix"]:]
    tail=np.broadcast_to(pos[:,None,:],(3,18,r["suffix"]))
    states=[(0,np.concatenate((p,tail),axis=2)),(0,p),(cut,tail)]
    states.extend((length+j-1,tail[:,:,-1:]+j) for j in range(1,count))
    for record,(start,positions_) in zip(dev["calls"],states,strict=True):
        width=positions_.shape[-1]
        assert record["position"]==sha(positions_) and record["before"]==start and record["width"]==width
        total=start+width
        where=np.arange(start,total)
        base=np.pad(bias,((0,0),(0,total-cut)))
        # Inactive queries use positive zero, including columns with a negative final bias.
        eligible=where[None,:]>=np.repeat([0,cut],9)[:,None]
        z=np.where(eligible[:,:,None],base[:,None,:],np.float32(0.))
        z[:,np.arange(total)[None,:]>where[:,None]]=-np.inf
        assert record["mask"]==sha(z)
    return len(states)+2*(1+count)


def check_signal(r):
    assert len(r["yes_no"])==len(r["scores"])==2 and r["extra_text"]>0 and r["visual"]==96
    scores=[y-n for y,n in r["yes_no"]]
    assert all(math.isfinite(x) for x in scores) and scores==r["scores"]
    assert r["rank"]==sorted([0,1],key=lambda j:-scores[j])
    return scores


def direction(scores,negative):
    x,y=scores
    return int(y<x if negative else y>x)


def grades(ans,reference):
    label=clean(reference["label"])
    bag=Counter(filter(None,(clean(u) for u in reference["answers"])))
    assert label and bag[label]>=5 and len(reference["answers"])==10
    return dict(votes=[bag[clean(a["pred"])] for a in ans],score=[int(clean(a["pred"])==label) for a in ans],
                length=[a["generated"] for a in ans],cap=[int(a["capped"]) for a in ans],
                first=[int(a["margin"]==0) for a in ans],tie=[int(0 in a["gaps"]) for a in ans])


def changes(base,other,reference):
    rows=[]
    old=isinstance(other,list)
    latter=other if old else other["answers"]
    assert len(latter)==18
    for j,(a,b) in enumerate(zip(base["answers"],latter,strict=True)):
        def done(v):return clean(v["pred"])==clean(reference["label"])
        diff={k:int(a[k]!=b[k]) for k in ("pred","generated","capped","margin")}
        diff.update(first=int((a["margin"]==0)!=(b["margin"]==0)),score=int(done(a)!=done(b)))
        if not old:
            diff.update(tokens=int(a["tokens"]!=b["tokens"]),gaps=int(a["gaps"]!=b["gaps"]),
                tie=int((0 in a["gaps"])!=(0 in b["gaps"])),first_logits=int(base["first"][j]!=other["first"][j]))
        rows.append(diff)
    return {k:[z[k] for z in rows] for k in (DRIFT if old else NEW_FIELDS)}


def check_pass(record,eos,development,first,swapped,expected_grid,width):
    details,plan,p,bias=expected_grid
    assert record["swapped"] is swapped and record["plan"]==plan
    assert record["details"]==dict(details,cache_bytes=2*28*18*306*2*512)
    rows=record["rows"]
    assert len(rows)==width+int(development)
    count=sum(verify_paths(r,eos) for r in rows)
    replay=record["replays"]
    assert len(replay)==(len(rows) if development and first else 0)
    evaluations=0
    quality=[]
    if development:
        if first:
            for q,proof in zip(rows,replay,strict=True):
                evaluations+=verify_replay(q,proof,p,bias)
                quality+=proof["drift"]
        count+=paths(record["stress"],eos,306,28,True,rows[-1]["suffix"])
        assert 0<record["full"]<record["elapsed"] and count>=LIMIT+len(rows)
    else:
        assert record["full"]==0 and record["stress"] is None
        assert all("trail" not in x for x in rows)
    assert record["reader"]==1+count and record["calls"]==1+count+evaluations
    assert 0<record["prepare"]<record["elapsed"]
    m=record["memory"]
    assert 0<m["allocated"]<=m["reserved"]<.9*m["total"] and m["free"]>=.1*m["total"]
    return quality


def check_log(path,g,texts,swapped,exchange):
    log=path.with_suffix(".log")
    assert g["log"]==file_digest(log)
    expected=[]
    def event(phase,**fields):expected.append(dict(phase=phase,**fields))
    event("start",primary=swapped,exchange=exchange,questions=digest(texts))
    event("encoded",source=digest(g["images"]))
    for f,t in enumerate(g["displays"]):
        event("display",flip=f)
        event("preview",signature=digest(t["signal"]))
        for b in t["passes"]:
            event("prefix",swapped=b["swapped"],signature=digest(b["details"]))
            for j,r in enumerate(b["rows"]):
                event("prompt",number=j)
                event("verified",number=j,signature=digest(r))
        event("checked",signature=digest(t))
    event("end",guard=True)
    assert [json.loads(v) for v in log.read_text().splitlines()]==expected


def recover(root,name):
    assert __debug__ and name in NAMES
    panel=PANELS[NAMES.index(name)]
    dev=panel=="dev"
    familiar=panel=="familiar"
    groups,proof=panels(root)
    cohort=groups[panel]
    spec=read(root/name/"spec.json")
    base=read(root/"pheval7/spec.json")
    assert spec["inputs"]==proof and spec["model"]=="7b" and spec["panel"]==panel
    assert spec["blocks"]==len(cohort) and spec["smoke"] is dev and spec["exchange"] in ("all","subset")
    assert not dev or spec["exchange"]=="all"
    assert spec["requests"]==dict(dev=8,familiar=1088,single=628)[panel]
    assert spec["cap"]==LIMIT and spec["sites"]==384 and spec["width"]==288
    assert not spec["reader_reduced"] and spec["initial"] and not spec["tf32"] and spec["backend"]=="math"
    assert spec["settings"]==[list(v) for v in ROWS] and spec["dataset"]=="photo"
    assert spec["revisions"]==base["revisions"] and base["sources"].items()<=spec["sources"].items()
    assert spec["origin"]==file_digest(root/"pheval7/spec.json") and spec["versions"]==base["versions"]
    eos=spec["eos"]
    assert eos and eos==sorted(set(eos))
    rule=orders(cohort,panel)
    assert digest(rule)==spec["orders"]
    old_base=read(root/"photo_data/index.json")
    from photo_match_design import photo_groups
    all_old,_=photo_groups(old_base,read(root/"photo_audit/index.json"))
    repeated=Counter(z[0]["q"] for _,z in all_old)
    parsed=[]
    resources=[];drift=[];lengths=[]
    for i,((uid,items),(swap,subset)) in enumerate(zip(cohort,rule,strict=True)):
        exchange=subset or spec["exchange"]=="all"
        path=item(root,name,i)
        block=read(path)
        assert uid==block["key"] and len(block["displays"])==2 and block["encoded"]>0
        pics=[q["uid"] for q in items]
        images=block["images"]
        texts=prompts(items)
        if panel!="single":
            source=read(item(root,"phdev7" if dev else "pheval7",i))
            assert source["key"]==uid and source["uids"]==pics
            assert source["value"]==images["visual"] and source["weights"]==images["weights"]
            if familiar:
                history=read(item(root,"mheval7",i))
                assert history["key"]==uid and history["uids"]==pics and history["visual"]==images["visual"]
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
                if panel!="single":
                    ref_order=source["orders"][flip]
                    prompt=ref_order["prompts"][j]
                    assert ref_order["flip"]==flip and prompt["name"]==term and prompt["neg"]==negative
                    assert current["user"]==prompt["user"] and prompt["pack"].items()<=current["pack"].items()
                    prior=check_signal(ref_order["signals"][term]["yn"])
                else:prior=fresh
                actual=target(items,j,flip)
                label=items[actual^flip]
                slot=direction(prior,negative)
                record=dict(group=i,display=flip,iteration=j,slot=slot,annotated=actual,
                            repeated=int(repeated[items[0]["q"]]>1),swapped=int(swap),
                            preview=prior,fresh=fresh,primary=grades(current["answers"],label))
                if exchange:
                    alternate=display["passes"][1]["rows"][j]
                    assert current["pack"]==alternate["pack"] and current["user"]==alternate["user"]
                    record.update(exchange=grades(alternate["answers"],label),
                                  layout_diff=changes(current,alternate,label))
                if familiar:
                    claimed=history["orders"][flip]
                    assert claimed["flip"]==flip and claimed["masks"]==_layout(images["weights"][::1-2*flip])
                    original=claimed["cases"][j]
                    assert original["user"]==current["user"] and original["pack"]==current["pack"]
                    axes=original["answers"]
                    previous=axes["all"]+axes["text"]
                    assert previous[:9:4]==previous[9::4]
                    record.update(history_diff=changes(current,previous,label),
                                  previous=[int(clean(x["pred"])==clean(label["label"])) for x in previous])
                parsed.append(record)
    assert spec["suffix"]["real"][panel]==[len(lengths),min(lengths),max(lengths),digest(lengths)]
    assert len(parsed)==spec["requests"] and spec["suffix"]["auxiliary"]>=max(lengths)
    assert sum("exchange" in v for v in parsed)==(len(parsed) if spec["exchange"]=="all" else 16*len(texts)*2)
    assert len(drift)==(180 if dev else 0)
    assert not dev or all(r["fresh"]==r["preview"] for r in parsed)
    out=dict(name=name,panel=panel,blocks=len(cohort),exchange=spec["exchange"],examples=parsed)
    return out,resources,drift


def _layout(weights):
    from polar_design3 import quota
    q=quota(weights)
    return [q[k//36] for _,k,s in ROWS[:9]]

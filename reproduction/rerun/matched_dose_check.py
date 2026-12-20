"""Reconstruct the matched treatment masks and references without the GPU measurement code."""
from pathlib import Path
import sys, math
import numpy as np
HERE=Path(__file__).resolve().parent
if (HERE/"programs").is_dir():sys.path.insert(0,str(HERE/"programs"))
else:sys.path.insert(0,str(HERE/"gpu"))
from .factor_check import (read, file_digest, item, check_sha, check_log, check_signal, direction,
                          verify_replay, sha, positions, grades, parse, request, cue_side as text_side)
from matched_dose_design import ROWS, LIMIT, digest, panels, prompts, orders, stopped
from fill_inputs import build as fill, encode
from text_factor_inputs import build as text_pairs
from hint_inputs import build as hint

NAMES=("dsdev7","dseval7")
PANELS=("dev","menu")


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
    tables=[None]*18
    for left,right,k,h,v,w in ((8,0,252,252,252,36),(17,9,252,252,252,36),
                               (13,4,252,252,252,1),(14,12,252,252,252,0),
                               (7,1,252,252,288,36),(16,10,288,288,288,0),
                               (15,11,252,252,9072,36),(6,2,252,252,1008,36),
                               (5,3,252,252,252,9)):
        tables[left]=(k,h,v,w)
        tables[right]=(288-k,288-h,w,v)
    assert tuple(tables)==ROWS
    for k,h,v,w in tables:
        row=np.sort(np.r_[ranks[0][:k],ranks[1][:288-k]]).tolist()
        a=np.sort(np.r_[ids[row],rest])
        z=tag[a]
        assert np.array_equal(z[z>=0],row)
        assert int(((z>=0)&(z<n)).sum())==k and int((z>=n).sum())==288-k
        bias=np.where(z<0,0.,np.where(z<n,math.log(v/k) if v else -math.inf,
                                     math.log(w/(288-k)) if w else -math.inf))
        index.append(a)
        tags.append(z)
        order.append(row)
        before.append(np.where(z<0,0.,np.where(z<n,math.log(h/k) if h else -math.inf,math.log((288-h)/(288-k)) if h<288 else -math.inf)))
        after.append(bias)
        if k in (0,288):assert h==v==k and w==288-k and not np.any(before[-1]) and not bias.any()
    p=template[:,np.asarray(index)]
    u=np.asarray(before,dtype="<f4")
    t=np.asarray(after,dtype="<f4")
    description=dict(twins=14,layers=28,cut=u.shape[1],tags=sha(np.asarray(tags)),
                     position=sha(p),prefix=sha(u),suffix=sha(t))
    return description,digest(order),p,(u,t)


def verify_paths(r,eos,stress=False):
    q=r["pack"]
    p=positions(q["full_len"])
    assert sha(p)==q["pos_sha"] and int(p[0,-1])==q["end"]
    assert q["start"]==15 and len(r["user"])+5==r["suffix"]
    assert p.shape[-1]==r["suffix"]+786
    check_sha(q["text_sha"]);assert all(type(y) is int and y>=0 for y in r["user"])
    cut,layers=306,28
    return paths(r,eos,cut,layers,stress,r["suffix"])


def shifts(info,suffix):
    """Serialized logs are arranged by orientation, head, query and group."""
    import base64, hashlib
    assert set(info)=={"format","body","shape","logcheck","masscheck","tvcheck","legacy","identity"}
    assert info["format"]=="logsum-f64le-v2" and info["shape"]==[2,28,suffix,3]
    n=2*28*suffix
    for name,limit,m in (("legacy",math.inf,3),("identity",5.e-5,6),("logcheck",1.e-4,3),("masscheck",5.e-5,3),("tvcheck",5.e-5,6)):
        value,index=info[name]
        assert type(index) is int and 0<=index<m*n and type(value) is float and 0<=value<limit
    raw=base64.b64decode(info["body"],validate=True)
    assert len(raw)==n*24 and base64.b64encode(raw).decode()==info["body"]
    data=np.frombuffer(raw,dtype="<f8").astype(np.float64).reshape(info["shape"])
    assert np.isfinite(data).all()
    g=np.exp(data-data.max(-1,keepdims=True))
    assert (g>=0).all() and (g.max(-1)==1.).all()
    mass=g/g.sum(-1,keepdims=True)
    p,q,t=mass.transpose(3,0,1,2)
    tv=[]
    for r in (0.,8/7,-4.,4.,-36.,36.):
        factor=r if r>0 else -1/r if r<0 else 0.
        x,y=(p,q+t) if r>0 else (q,p+t)
        change=abs(factor-1)*x*y/(y+factor*x) if factor else x
        if factor:
            after=g.copy()
            after[...,0 if r>0 else 1]*=factor
        else:
            # Center after masking. The two retained terms can both have
            # rounded to zero before removal of the dominant group.
            remain=data.copy()
            remain[...,1]=-np.inf
            after=np.exp(remain-remain.max(-1,keepdims=True))
        alt=.5*np.abs(after/after.sum(-1,keepdims=True)-mass).sum(-1)
        assert np.isfinite(alt).all() and float(np.max(np.abs(alt-change)))<2e-13
        # Round the accurately accumulated mean, not each separate contribution.
        tv.append([round(1.e12*(math.fsum(a.flat)/a.size)) for a in change])
    doses=[list(v) for v in zip(*tv,strict=True)]
    assert all(0<=u<=v<=w<=10**12 and 0<=a<=b<=d<=10**12 for d,u,a,v,b,w in doses)
    return dict(rounded_zeros=int((mass==0).sum()),queries=suffix,patch=hashlib.sha256(raw).hexdigest(),dose=doses,
                verify=[info[k] for k in ("logcheck","masscheck","tvcheck")])


def paths(r,eos,cut,layers,stress,suffix):
    assert 0<suffix<=112
    zeros=shifts(r["probe"],suffix)["rounded_zeros"]
    ans=r["answers"]
    assert len(ans)==18
    steps=max(v["generated"] for v in ans)
    assert r["check"]==dict(cut=cut,layers=layers,seq=cut+suffix,verified=layers*2,
        hooks=steps*layers,steps=steps,active=[[k,288-k] for k,_,_,_ in ROWS])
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
    assert len(r["anchors"])==2
    for i,j in enumerate((0,8)):
        assert ans[j]==ans[j+9]
        check_sha(r["anchors"][i])
    assert len(r["first"])==18 and r["anchors"]==r["first"][:9:8]==r["first"][9::8]
    for h in r["first"]:check_sha(h)
    return steps,zeros


def check_pass(record,eos,development,first,swapped,expected_grid,width):
    details,plan,p,bias=expected_grid
    assert record["swapped"] is swapped and record["plan"]==plan
    assert record["details"]==dict(details,cache_bytes=2*28*18*306*2*512)
    rows=record["rows"]
    times=record["observer_times"]
    assert len(times)==len(rows)+int(development) and all(type(x) is float and x>0 and math.isfinite(x) for x in times)
    assert math.fsum(times)<record["elapsed"]
    assert len(rows)==width+int(development)
    observations=[verify_paths(r,eos) for r in rows]
    count=sum(v[0] for v in observations)
    replay=record["replays"]
    assert len(replay)==(len(rows) if development and first else 0)
    evaluations=0
    quality=[]
    if development:
        if first:
            for q,proof in zip(rows,replay,strict=True):
                evaluations+=verify_replay(q,proof,p,bias)
                quality+=proof["drift"]
        observations.append(paths(record["stress"],eos,306,28,True,rows[-1]["suffix"]))
        count+=observations[-1][0]
        assert 0<record["full"]<record["elapsed"] and count>=LIMIT+len(rows)
    else:
        assert record["full"]==0 and record["stress"] is None
        assert all("trail" not in x for x in rows)
    assert record["reader"]==1+count and record["calls"]==1+count+evaluations
    assert 0<record["prepare"]<record["elapsed"]
    m=record["memory"]
    assert 0<m["allocated"]<=m["reserved"]<.9*m["total"] and m["free"]>.1*m["total"]
    return quality,sum(v[1] for v in observations)


def cue_side(text,ref,j,flip):
    src,_,negative=parse(text)
    assert src=="photo" and j%2==negative
    owners=[k for k in (0,1) if "query" in ref["ref"][k]]
    sides=[k for k in owners if request("photo",ref["ref"],k,negative)==text]
    assert sides==[owners[j//2]]
    if "positions" in ref:assert ref["positions"][j]==2*sides[0]+negative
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
    assert spec["blocks"]==len(cohort) and spec["smoke"] is dev and spec["exchange"]==("all" if dev else "dev")
    assert spec["treatment"]=="matched-dose" and spec["split"]==("dev" if dev else "eval")
    assert spec["requests"]==dict(dev=8,menu=4220)[panel]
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
    # only in the scoring path, on a directory containing all 693 complete blocks.
    references=None
    if not dev:
        assert all(item(root,name,i).is_file() and item(root,name,i).with_suffix(".log").is_file()
                   for i in range(len(cohort)))
        references=[]
        for creator,stem,subset in ((fill,"fill","fill"),(text_pairs,"factor","text"),(hint,"hint","hint")):
            inference,local=creator(root)
            assert encode(inference)==(root/(stem+"-requests.json")).read_bytes()
            assert encode(local)==(root/(stem+"-references.json")).read_bytes()
            references.extend(local["groups"][subset])
        assert len(references)==len(cohort)==693
    parsed=[]
    resources=[];drift=[];lengths=[]
    for i,((uid,items),(swap,subset)) in enumerate(zip(cohort,rule,strict=True)):
        exchange=subset
        assert exchange is dev
        path=item(root,name,i)
        block=read(path)
        assert uid==block["key"] and len(block["displays"])==2 and block["encoded"]>0
        pics=[q["uid"] for q in items["images"]]
        images=block["images"]
        texts=prompts(items)
        if not dev:
            ref=references[i]
            if i<293:assert (ref["panel"],ref["index"])==(("familiar",i) if i<136 else ("single",i-136))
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
                quality,zeros=check_pass(b,eos,dev,t==0,bool(swap^t),expected_grid,len(texts))
                drift+=quality
                resources.append(dict(**b["memory"],zeros=zeros,calls=b["calls"],prepare=b["prepare"],
                    stress=b["full"],encoded=block["encoded"],preview=display["preview"],
                    timers=b["observer_times"],errors=[tuple(r["probe"][k] for k in ("logcheck","masscheck","tvcheck","legacy","identity")) for r in b["rows"]+([b["stress"]] if dev else [])]))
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
                record=dict(group=i,display=flip,iteration=j,slot=slot,swapped=int(swap),preview=fresh)
                if not dev:
                    actual=(text_side if 293<=i<519 else cue_side)(text,ref,j,flip)
                    label=ref["ref"][actual^flip]
                    record.update(annotated=actual,consensus=ref["votes"][actual^flip],
                                  minimum=min(ref["votes"]),primary=grades(current["answers"],label))
                measurement=shifts(current["probe"],current["suffix"])
                measurement.pop("rounded_zeros")
                record.update(measurement)
                parsed.append(record)
    assert spec["suffix"]["real"][panel]==[len(lengths),min(lengths),max(lengths),digest(lengths)]
    assert len(parsed)==spec["requests"] and all("primary" in v for v in parsed)==(not dev)
    assert max(z[2] for z in spec["suffix"]["real"].values())<=spec["suffix"]["auxiliary"]<=112
    assert len(drift)==(180 if dev else 0)
    out=dict(name=name,panel=panel,blocks=len(cohort),exchange=spec["exchange"],examples=parsed)
    return out,resources,drift

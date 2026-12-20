"""Reconstruct every two-page reading and the development checks on CPU."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import math
import sys
import numpy as np

from analysis import preview
from rerun.jobs import checked,registry
from rerun.score import doc_choice,read,item,digest as file_digest,store_grade
from rerun.inputs import HERE
sys.path.insert(0,str(HERE/"programs"))
from mp_design import grade
from native_pairs_design import selection,masks
from spatial_priority import order as spatial_order
from decomposed_page_design import GRID,ROWS,LIMIT,stopped,digest,DIAGONAL

NAMES=("dcsm7","dceval7")
EXPORT=HERE.parent/"data"/"decomposed_page"
FIELDS=("group","display","iteration","input_group","slot","annotated")
EXTRA=("cap","first","tie","length","score","exact")


def sha(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def check_sha(s):
    assert type(s) is str and len(s)==64 and all(v in "0123456789abcdef" for v in s)


def positions(smol,length):
    if smol:return np.broadcast_to(np.arange(length,dtype="<i8"),(3,length))
    grid=np.arange(768,dtype="<i8")
    cells=np.stack((grid*0,grid//24,grid%24))
    text=lambda a,b:np.broadcast_to(np.arange(a,b,dtype="<i8"),(3,b-a))
    # 15 text keys, two 32-by-24 visual grids with two separators, then the closer.
    return np.concatenate((text(0,15),15+cells,text(47,49),49+cells,
                           text(81,81+length-1553)),axis=1)


# Absolute site counts and sums reconstructed without the worker's recipe function.
COUNTS=(48,48,48,48,48,336,336,336,336,48,0,48,48,336,336,336,384,336)
LEFT=(48,288,48,0,0,384,96,384,336,48,0,24,12,336,360,372,384,336)
RIGHT=(336,96,384,384,336,0,288,48,48,336,384,360,372,0,24,12,0,48)
PHYSICAL=tuple(zip(COUNTS,COUNTS,LEFT,RIGHT,strict=True))
assert ROWS==PHYSICAL and DIAGONAL==(0,8)


def columns(tags,n,k,total,partner):
    """Check multipliers by the actual retained keys. Empty sides have no columns."""
    out=np.zeros(len(tags),dtype="<f4")
    left=(tags>=0)&(tags<n)
    right=tags>=n
    for where,count,amount in ((left,k,total),(right,384-k,partner)):
        assert where.sum()==count
        if count==0:
            assert amount==0
            continue
        out[where]=-np.inf if amount==0 else math.log(amount/count)
        assert abs(np.exp(out[where].astype(np.float64)).sum()-amount)<0.0005
    assert not np.any(out[tags<0]) and not np.isnan(out).any()
    if k in (0,384):assert k==total and not out.any()
    elif total==0 or partner==0:
        chosen,other=(left,right) if total else (right,left)
        assert chosen.sum() in (48,336)
        multiplier=(total+partner)/chosen.sum()
        assert multiplier in (1,8/7)
        assert np.all(out[chosen]==np.float32(math.log(multiplier))) and np.isneginf(out[other]).all()
    return out


def expected(g,smol):
    meta=g["metadata"]
    plan=masks(meta.get("weights"))
    assert plan==g["plan"]
    if smol:
        ranks=[list(spatial_order(9,9,5)),[405+i for i in spatial_order(9,9,5)]]
    else:
        ranks=[[i+u*768 for i in sorted(range(768),key=lambda j:(-w[j],j))]
               for u,w in enumerate(meta["weights"])]
    if smol:
        prefix=meta["vision"]["prefix"]
        assert len(prefix)==839
        ids=np.flatnonzero(np.array(prefix)==49190)
        assert len(ids)==810 and ids[0]==5
        assert np.all(np.diff(ids.reshape(10,81),axis=1)==1)
        n=405
    else:
        ids=np.r_[15:783,785:1553]
        n=768
    length=839 if smol else 1554
    rest=np.setdiff1d(np.arange(length),ids)
    tag=np.full(length,-1,dtype="<i8")
    tag[ids]=np.arange(2*n)
    template=positions(smol,length)
    index=[];tags=[];before=[];after=[];order=[]
    for k,h,v,rhs in PHYSICAL:
        row=sorted(ranks[0][:k]+ranks[1][:384-k])
        assert row==plan["rows"][(48,192,336,384,0).index(k)]
        a=np.sort(np.r_[ids[row],rest])
        z=tag[a]
        assert np.array_equal(z[z>=0],row) and np.array_equal(a[z<0],rest)
        assert len(rest)==(29 if smol else 18)
        index.append(a)
        tags.append(z)
        order.append(row)
        before.append(columns(z,n,k,h,384-h))
        after.append(columns(z,n,k,v,rhs))
    p=template[:,np.asarray(index)]
    u=np.asarray(before,dtype="<f4")
    t=np.asarray(after,dtype="<f4")
    hidden=[(n if x==0 else 0)+(384-n if y==0 else 0) for n,h,x,y in PHYSICAL]
    assert [i for i,c in enumerate(hidden) if c]==[3,4,5,13] and max(hidden)==48
    assert np.isfinite(u).all() and np.isneginf(t).sum(axis=1).tolist()==hidden
    assert np.count_nonzero(u)==0
    for i in DIAGONAL:
        assert np.array_equal(p[:,i],p[:,i+9]) and np.array_equal(tags[i],tags[i+9])
        assert np.array_equal(u[i],u[i+9]) and np.array_equal(t[i],t[i+9])
    description=dict(twins=14,layers=24 if smol else 28,cut=u.shape[1],tags=sha(np.asarray(tags)),
                     position=sha(p),prefix=sha(u),suffix=sha(t))
    return description,digest(order),p,(u,t)


def verify_paths(r,eos,smol,stress=False):
    q=r["pack"]
    p=positions(smol,q["full_len"])
    assert sha(p)==q["pos_sha"] and int(p[0,-1])==q["end"]
    assert q["start"]==(5 if smol else 15) and r["words"]+5==r["suffix"]
    assert p.shape[-1]==r["suffix"]+(839 if smol else 1554)
    check_sha(q["text_sha"]);check_sha(r["user_sha"])
    cut,layers=(413,24) if smol else (402,28)
    ans=r["answers"]
    assert len(ans)==18
    steps=max(v["generated"] for v in ans)
    assert r["check"]==dict(cut=cut,layers=layers,seq=cut+r["suffix"],verified=layers*2,
        hooks=steps*layers,steps=steps,active=[[k,384-k] for k,_,_,_ in ROWS])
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
    assert set(r)=={"answers","check","pack","user_sha","words","suffix","anchors","initial"}
    assert len(r["initial"])==18
    for fp in r["initial"]:check_sha(fp)
    assert r["anchors"]==[r["initial"][j] for j in DIAGONAL]==[r["initial"][9+j] for j in DIAGONAL]
    assert all(ans[j]==ans[j+9] for j in DIAGONAL)
    return steps


def verify_replay(r,dev,smol,p,bias):
    a=r["answers"];n=r["check"]["layers"]
    assert dev["checked"]==n*2
    for k in ("tokens","gaps"):assert [v[k] for v in a]==dev[k]
    for k in ("direct","split"):check_sha(dev[k])
    for k in ("fresh","reversed"):
        assert dev[k]["checked"]==n*2 and dev[k]["rows"]==18
        check_sha(dev[k]["first"])
    assert dev["fresh"]["first"]==dev["split"]
    assert dev["fresh"]["matched"]==dev["reversed"]["matched"]==dev["matched"]==dev["calls"][1:]
    assert len(dev["drift"])==18
    for v in dev["drift"]:
        assert all(math.isfinite(y) for y in v.values()) and v["cos"]>.99 and v["top"] in (0.,1.)
    count=r["check"]["steps"]
    length=r["check"]["seq"]
    cut=r["check"]["cut"]
    assert p.shape==(3,18,cut) and len(bias)==2 and all(v.shape==(18,cut) for v in bias)
    pos=positions(smol,r["pack"]["full_len"])[:,-r["suffix"]:]
    tail=np.broadcast_to(pos[:,None,:],(3,18,r["suffix"]))
    states=[(0,np.concatenate((p,tail),axis=2)),(0,p),(cut,tail)]
    states.extend((length+j-1,tail[:,:,-1:]+j) for j in range(1,count))
    for record,(start,positions_) in zip(dev["calls"],states,strict=True):
        width=positions_.shape[-1]
        assert record["position"]==sha(positions_) and record["before"]==start and record["width"]==width
        total=start+width
        where=np.arange(start,total)
        pre,post=(np.pad(q,((0,0),(0,total-cut))) for q in bias)
        z=np.where((where<cut)[None,:,None],pre[:,None,:],post[:,None,:])
        z[:,np.arange(total)[None,:]>where[:,None]]=-np.inf
        assert record["mask"]==sha(z)
    return len(states)+2*(1+count)

def group_check(g,old,refs,spec,dev):
    smol=spec["model"]=="smol2"
    assert g["pages"]==old["pages"]==refs["pages"]
    tasks=refs["items"]
    assert g["entries"]==[r["qid"] for r in tasks]==[p["qid"] for p in old["questions"]]
    assert g["keys"]==[z["qsha"] for z in tasks]==[p["question_sha"] for p in old["questions"]]
    for k,v in g["metadata"].items():assert v==old["metadata"][k]
    assert set(g["metadata"])==({"vision"} if smol else {"vision","weights","visual"})
    details,plan,p,bias=expected(old,smol)
    assert g["plan"]==plan and g["bank"]["cache_bytes"]==2*details["layers"]*18*details["cut"]*(
        2*512 if not smol else 2*2048)
    assert g["bank"]==dict(details,cache_bytes=g["bank"]["cache_bytes"])
    unique={}
    codes={}
    for j,oid in enumerate(old["questions"]):
        assert g["refs"][j]==unique.setdefault(oid["question_sha"],len(unique))
        assert g["refs"][j]==codes.setdefault(oid["user_sha"],len(codes))
        r=g["prompts"][g["refs"][j]]
        assert all(r[k]==oid[k] for k in ("user_sha","words","pack"))
        assert r["suffix"]<=48
    assert len(g["refs"])==len(tasks)
    assert g["first"]==[g["refs"].index(i) for i in range(len(unique))]
    assert len(g["first"])==len(g["prompts"])-int(dev)
    calls=1+sum(verify_paths(x,spec["eos"],smol) for x in g["prompts"])
    drift=[]
    if dev:
        assert len(g["replays"])==len(g["prompts"])==2 and len(g["refs"])==1
        extra=g["stress"]
        assert g["stress_time"]>0 and extra["user_sha"]!=g["prompts"][0]["user_sha"]
        assert all(extra[k]==g["prompts"][1][k] for k in ("user_sha","pack","suffix","words"))
        assert extra["suffix"]>=48 and verify_paths(extra,spec["eos"],smol,True)==LIMIT
        calls+=LIMIT
        assert g["main_calls"]==calls
        for f,z in zip(g["replays"],g["prompts"],strict=True):
            calls+=verify_replay(z,f,smol,p,bias)
            drift.extend(f["drift"])
    else:
        assert g["stress"] is None and g["stress_time"]==0 and not g["replays"]
        assert g["main_calls"]==calls
    assert g["calls"]==calls and g["prepared"]>0
    u=g["resources"]
    assert 0<u["allocated"]<=u["reserved"]<.9*u["total"] and u["free"]*10>=u["total"]
    return drift


def verify_log(f,data):
    assert file_digest(f)==data["log"]
    events=iter(map(json.loads,f.read_text().splitlines()))
    assert next(events)==dict(phase="start",size=len(data["galleries"]))
    for i,g in enumerate(data["galleries"]):
        assert next(events)==dict(phase="display",seq=i)
        assert next(events)==dict(phase="encoded",layout=g["plan"],images=digest(g["metadata"]))
        assert next(events)==dict(phase="prefix",details=g["bank"])
        for j,z in enumerate(g["prompts"]):
            assert next(events)==dict(phase="prompt",j=j,user=z["user_sha"])
            assert next(events)==dict(phase="completed",j=j,result=digest(z))
            if g["replays"]:
                assert next(events)==dict(phase="verified",j=j,evidence=digest(g["replays"][j]))
        r={k:v for k,v in g.items() if k not in ("entries","pages")}
        assert next(events)==dict(phase="done",signature=digest(r))
    assert next(events)==dict(phase="end",guard=True) and next(events,None) is None


def marks(outputs,ref):
    result={k:[] for k in EXTRA}
    for z in outputs:
        m=grade(z["pred"],ref["labels"])
        values=(int(z["capped"]),int(z["margin"]==0),int(0 in z["gaps"]) if "gaps" in z else None,
                z["generated"],m["anls"],m["correct"])
        for name,v in zip(EXTRA,values,strict=True):result[name].append(v)
    return result


def one(ref,now,old,prior):
    answers=now["answers"]
    assert len(answers)==18 and len(old["main"])==13
    out=marks(answers,ref)
    before=marks(old["main"][:9],ref)
    assert all(before[k]==prior[k][:9] for k in ("score","exact","cap"))
    assert all(out[k][j]==out[k][9+j] for k in EXTRA for j in DIAGONAL)
    return dict(**{k:prior[k] for k in FIELDS},**out)


def recover(root,name):
    if name not in NAMES:raise ValueError("unknown experiment")
    from rerun.inputs import check_modules
    check_modules()
    dev=name.endswith("sm7")
    spec=read(root/name/"spec.json")
    old=spec["source"]
    assert old=="mpp"+name[2:] and spec["smoke"] is dev
    assert name[1]==GRID and spec["treatment"]=="decomposed-page-"+GRID and spec["model"]=="7b" and spec["origin"]==file_digest(root/old/"spec.json")
    checked(registry()[old],root)
    module_root=HERE/"programs"
    for code in ("decomposed_page_design","decomposed_page_grid","decomposed_page_replay","decomposed_page_run",
                 "balanced_design","neighbor_reader","operand_diagnostic"):
        assert file_digest(module_root/(code+".py"))==spec["sources"][code+".py"]
    history=read(root/old/"spec.json")
    assert all(spec[k]==history[k] for k in ("versions","model","index","split","smoke",
                "galleries","questions","blocks","revisions","mirror","dataset","limit","offset"))
    assert history["sources"].items()<=spec["sources"].items()
    assert [list(r) for r in ROWS]==spec["settings"] and spec["cap"]==32
    assert 1<=len(spec["eos"])<=8 and len(set(spec["eos"]))==len(spec["eos"])
    idx=root/"mp_data/index.json"
    assert file_digest(idx)==spec["index"]
    components=selection(read(idx)["rows"],dev,0,int(dev))
    groups={x:j for j,x in enumerate(sorted(z["key"] for z in components))}
    assert len(components)==len(groups)==spec["blocks"]
    if not dev:
        checked(registry()["mppeval3"],root)
        slots=preview.replay()
        all_rows=preview.load(preview.FILE.parent/"grids"/(old+".json.gz"))["examples"]
        assert [r["slot"] for r in all_rows]==slots
        assert sum(z["annotated"]!=z["slot"] for z in all_rows)==126
        ordered={(r["group"],r["display"],r["iteration"]):r for r in all_rows}
        assert len(ordered)==834
    data=[];report=[];proofs=[]
    display=physical=0
    for i,c in enumerate(components):
        path=item(root,name,i)
        result=read(path)
        source=read(item(root,old,i))
        assert c["key"]==result["key"]==source["key"]
        verify_log(path.with_suffix(".log"),result)
        if not dev:
            pred=read(item(root,"mppeval3",i))
            assert pred["key"]==c["key"]
        for j,(g,h,r) in enumerate(zip(result["galleries"],source["galleries"],c["galleries"],strict=True)):
            proofs.extend(group_check(g,h,r,spec,dev))
            if not dev:
                z=pred["galleries"][j]
                assert z["pages"]==g["pages"]
                for k,(ref,old_read,decision) in enumerate(zip(r["items"],h["questions"],z["questions"],strict=True)):
                    tag=(groups[c["key"]],display,k)
                    entry=ordered[tag]
                    assert decision["qid"]==ref["qid"] and ref["qsha"]==decision["question_sha"]
                    assert doc_choice(decision)==entry["slot"] and entry["annotated"]==ref["page"]
                    assert entry["input_group"]==physical+g["refs"][k]
                    data.append(one(ref,g["prompts"][g["refs"][k]],old_read,entry))
            report.append(dict(prepared=g["prepared"],stress=g["stress_time"],
                 distinct=len(g["first"]),calls=g["calls"],**g["resources"]))
            display+=1
            physical+=len(g["first"])
    assert spec["galleries"]==display and physical==spec["distinct"]
    assert len(proofs)==(36 if dev else 0) and len(data)==(0 if dev else 834)
    if dev:return None,report,proofs
    data.sort(key=lambda z:tuple(z[k] for k in FIELDS[:3]))
    assert all(all(x[k]==y[k] for k in FIELDS) for x,y in zip(data,all_rows,strict=True))
    assert len({x["input_group"] for x in data})==831
    assert len({(x["input_group"],x["slot"]) for x in data})==831
    return dict(name=name,groups=173,examples=data),report,proofs


def export_records(name, records, target=None, require_identical=False):
    """Validate against an independent reference before writing any new output."""
    if not __debug__:raise RuntimeError("enable assertions")
    if not records or name!="dceval7":
        raise ValueError("the development run has no reference grades")
    reference=EXPORT/(name+".json.gz")
    if target is not None:
        dst=target.resolve()
        if (dst.is_relative_to((HERE.parent/"data").resolve()) or
            dst.is_relative_to(EXPORT.resolve()) or dst==reference.resolve()):
            raise ValueError("write comparison grades outside the reference tree")
    if require_identical:
        import gzip
        expected=json.loads(gzip.decompress(reference.read_bytes()))
        if records!=expected:
            raise ValueError("grades differ from the included evaluation")
    if target is not None:
        store_grade(records,target)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("name",choices=NAMES)
    a.add_argument("--work",type=Path,required=True)
    a.add_argument("--save",type=Path)
    a.add_argument("--require-identical",action="store_true")
    b=a.parse_args()
    records,info,proof=recover(b.work,b.name)
    if b.save or b.require_identical:
        export_records(b.name,records,b.save,b.require_identical)
    print(b.name,len(info),"ordered displays",sum(r["distinct"] for r in info),"distinct inputs",
          len(proof),"one-pass comparisons")

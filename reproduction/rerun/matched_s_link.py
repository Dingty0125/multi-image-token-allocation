"""Match both new site schedules to the earlier menus, including unselected orientations."""
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
from . import matched_s_check as new
from . import mass11_check as eleven
from . import factor_check as eight
from matched_s_design import panels, prompts, ROWS, selected
from polar_design3 import clean


def input_ids(root,original):
    pairs,proof=panels(root)
    for f in ("fill-requests","factor-requests","hint-requests"):
        assert (root/(f+".json")).read_bytes()==(original/(f+".json")).read_bytes()
    labels=[]
    for stem,panel in (("fill","fill"),("factor","text"),("hint","hint")):
        labels+=new.read(root/(stem+"-references.json"))["groups"][panel]
    assert len(labels)==len(pairs["menu"])==693
    return pairs["menu"],labels


def compare(work,original=None,prior='menu'):
    """Count discrepancies by physical action, including duplicate anchors separately."""
    assert prior in ("menu","eight")
    if prior=="menu":
        old=eleven
        left_indices=right_indices=[0,1,4,7,8,9,11,12,13,14,15,17]
        chosen=(0,1,2,4,6)  # B, 001, Keep, 101, O
    else:
        old=eight
        left_indices=[0,4,8,9,1,11,12,13,14,15,7,17]
        right_indices=[0,4,8,9,10,11,12,13,14,15,16,17]
        chosen=(0,1,3,4,6)  # B, 001, 100, 101, O
    assert [old.ROWS[j] for j in left_indices]==[ROWS[k] for k in right_indices]
    assert set(ROWS)&set(old.ROWS)=={ROWS[k] for k in right_indices}

    def targets(slot,indices):
        return tuple(indices[right_indices.index(selected(slot)[j])] for j in chosen)

    work=Path(work)
    original=Path(original) if original is not None else work
    current=work/"mseval7"
    after=new.read(current/"spec.json")
    assert after["blocks"]==693 and all((current/f"{i:04d}.json").is_file() for i in range(693))
    cohort,answers=input_ids(work,original)
    summary={}
    for tag,job,base,start,n in (("familiar","fppair7",0,0,136),("single","fppair7",0,136,157),
                                 ("two","fxtext7",293,293,226),("U","hteval7",519,519,174)):
        if prior=="menu":job,base="sweval7",0
        before=new.read(original/job/"spec.json")
        for k in ("model","versions","revisions","eos","backend","origin","sites","width","cap",
                  "initial","reader_reduced","tf32","dataset","smoke","split"):
            assert before[k]==after[k]
        assert before["settings"]==[list(s) for s in old.ROWS] and after["settings"]==[list(s) for s in ROWS]
        diff=Counter()
        for g in range(start,start+n):
            handle,inputs=cohort[g]
            a=new.read(original/job/f"{g-base:04d}.json")
            b=new.read(current/f"{g:04d}.json")
            refs=answers[g]
            assert handle==a["key"]==b["key"]==refs["key"]
            assert a["images"]==b["images"]
            diff["images"]+=2
            for flip,(x,y) in enumerate(zip(a["displays"],b["displays"],strict=True)):
                assert x["flip"]==y["flip"]==flip and len(x["passes"])==(1 if prior=="menu" else 2) and len(y["passes"])==1
                assert len(x["signal"])==len(y["signal"])==len(prompts(inputs))//2
                diff["displays"]+=1
                for p,q in zip(x["signal"],y["signal"],strict=True):
                    assert p["term"]==q["term"] and p["extra_text"]==q["extra_text"] and p["visual"]==q["visual"]==96
                    diff["previews"]+=1
                    diff["changed_signal"]+=int(p!=q)
                    diff["changed_scores"]+=int(p["scores"]!=q["scores"])
                scored=a["images"]["weights"][::1-2*flip]
                ba,bb=x["passes"][0],y["passes"][0]
                assert ba["swapped"]==bb["swapped"]==inputs["swap"]
                da,pa,oa,(fa,sa)=old.expected(scored)
                db,pb,ob,(fb,sb)=new.expected(scored)
                for record,d,plan in ((ba,da,pa),(bb,db,pb)):
                    assert record["plan"]==plan
                    assert record["details"]==dict(d,cache_bytes=2*28*18*306*2*512)
                for aa,zz in ((oa[:,left_indices],ob[:,right_indices]),(fa[left_indices],fb[right_indices]),(sa[left_indices],sb[right_indices])):
                    assert np.array_equal(aa,zz)
                diff["layout_rows"]+=len(right_indices)
                plain=ba["rows"][::4] if tag=="U" and prior!="menu" else ba["rows"]
                for j,(left,right) in enumerate(zip(plain,bb["rows"],strict=True)):
                    for k in ("pack","suffix","user"):assert left[k]==right[k]
                    diff["requests"]+=1
                    aa,zz=[old.direction(o["signal"][j//2]["scores"],j%2) for o in (x,y)]
                    diff["changed_slot"]+=int(aa!=zz)
                    ref=refs["ref"][refs["slots"][flip][j]^flip]
                    label=clean(ref["label"])
                    y0,y1=[[int(clean(row["answers"][index]["pred"])==label) for index in targets(slot,indices)]
                           for row,slot,indices in ((left,aa,left_indices),(right,zz,right_indices))]
                    diff["changed_selected"]+=int(y0!=y1)
                    diff["changed_eligibility"]+=int((y0[0]<y0[-1])!=(y1[0]<y1[-1]))
                    for i,k in zip(left_indices,right_indices,strict=True):
                        p=left["answers"][i]
                        q=right["answers"][k]
                        v={key:int(p[key]!=q[key]) for key in ("pred","tokens","gaps","margin","generated","capped")}
                        v.update(first_logits=int(left["first"][i]!=right["first"][k]),
                                 tie=int((0 in p["gaps"])!=(0 in q["gaps"])),
                                 grade=int((clean(p["pred"])==label)!=(clean(q["pred"])==label)))
                        diff.update(v)
                        diff["rows"]+=1
                        if k in targets(aa,right_indices):
                            diff["selected_rows"]+=1
                            diff.update({"selected_"+key:value for key,value in v.items()})
        assert diff["rows"]==len(right_indices)*diff["requests"] and diff["selected_rows"]==len(chosen)*diff["requests"]
        assert diff["requests"]==n*(8 if tag in ("familiar","two") else 4)
        summary[tag]=dict(diff)
    return summary


if __name__=="__main__":
    assert __debug__ and 2<=len(sys.argv)<=3
    print(json.dumps({k:compare(*sys.argv[1:],prior=k) for k in ("menu","eight")},sort_keys=True,indent=2))

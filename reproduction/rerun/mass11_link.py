"""Match the primary 11-weight reading to all previous unaugmented photo requests."""
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
from . import mass11_check as new
from . import factor_check as old
from factor_design import selected
from mass11_design import panels, prompts, ROWS
from polar_design3 import clean

SAME=[i for i,(a,b) in enumerate(zip(ROWS,old.ROWS,strict=True)) if a==b]
assert SAME==[0,4,8,9,11,12,13,14,15,17]
assert len({ROWS[i] for i in SAME})==7


def input_ids(root,original):
    pairs,proof=panels(root)
    for f in ("fill-requests","factor-requests","hint-requests"):
        assert (root/(f+".json")).read_bytes()==(original/(f+".json")).read_bytes()
    labels=[]
    for stem,panel in (("fill","fill"),("factor","text"),("hint","hint")):
        labels+=new.read(root/(stem+"-references.json"))["groups"][panel]
    assert len(labels)==len(pairs["menu"])==693
    return pairs["menu"],labels


def compare(work,original=None):
    """Count discrepancies by physical action, including duplicate anchors separately."""
    work=Path(work)
    original=Path(original) if original is not None else work
    current=work/"sweval7"
    after=new.read(current/"spec.json")
    assert after["blocks"]==693 and all((current/f"{i:04d}.json").is_file() for i in range(693))
    cohort,answers=input_ids(work,original)
    summary={}
    for tag,job,base,start,n in (("familiar","fppair7",0,0,136),("single","fppair7",0,136,157),
                                 ("two","fxtext7",293,293,226),("U","hteval7",519,519,174)):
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
                assert x["flip"]==y["flip"]==flip and len(x["passes"])==2 and len(y["passes"])==1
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
                for aa,zz in ((oa[:,SAME],ob[:,SAME]),(fa[SAME],fb[SAME]),(sa[SAME],sb[SAME])):
                    assert np.array_equal(aa,zz)
                diff["layout_rows"]+=len(SAME)
                plain=ba["rows"][::4] if tag=="U" else ba["rows"]
                for j,(left,right) in enumerate(zip(plain,bb["rows"],strict=True)):
                    for k in ("pack","suffix","user"):assert left[k]==right[k]
                    diff["requests"]+=1
                    aa,zz=[old.direction(o["signal"][j//2]["scores"],j%2) for o in (x,y)]
                    diff["changed_slot"]+=int(aa!=zz)
                    ref=refs["ref"][refs["slots"][flip][j]^flip]
                    label=clean(ref["label"])
                    y0,y1=[[int(clean(row["answers"][selected(slot)[u]]["pred"])==label) for u in (0,1,5,7)]
                           for row,slot in ((left,aa),(right,zz))]
                    diff["changed_selected"]+=int(y0!=y1)
                    diff["changed_eligibility"]+=int((y0[0]<y0[-1])!=(y1[0]<y1[-1]))
                    for k in SAME:
                        p=left["answers"][k]
                        q=right["answers"][k]
                        v={key:int(p[key]!=q[key]) for key in ("pred","tokens","gaps","margin","generated","capped")}
                        v.update(first_logits=int(left["first"][k]!=right["first"][k]),
                                 tie=int((0 in p["gaps"])!=(0 in q["gaps"])),
                                 grade=int((clean(p["pred"])==label)!=(clean(q["pred"])==label)))
                        diff.update(v)
                        diff["rows"]+=1
                        if k in selected(aa):
                            diff["selected_rows"]+=1
                            diff.update({"selected_"+key:value for key,value in v.items()})
        assert diff["rows"]==10*diff["requests"] and diff["selected_rows"]==4*diff["requests"]
        assert diff["requests"]==n*(8 if tag in ("familiar","two") else 4)
        summary[tag]=dict(diff)
    return summary


if __name__=="__main__":
    assert __debug__ and 2<=len(sys.argv)<=3
    print(json.dumps(compare(*sys.argv[1:]),sort_keys=True,indent=2))

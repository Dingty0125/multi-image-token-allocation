"""Export only Yes and No logits in the order of the matched photo panels."""
import argparse
import gzip
import json
from pathlib import Path

from .photo_match_check import read,item,panels,prompts,check_signal,digest
from .jobs import checked,registry
from .score import store_grade
from polar_design3 import parse

DATA=Path(__file__).resolve().parents[1]/"data"/"photo_match"/"preview.json.gz"


def project(root):
    cohorts,_=panels(root)
    result={}
    jobs=registry()
    for name in ("pheval7","fmseen7","fmnew7"):checked(jobs[name],root)
    for key,tag in (("fmseen7","familiar"),("fmnew7","single")):
        prior=[];fresh=[]
        for i,(uid,pics) in enumerate(cohorts[tag]):
            cur=read(item(root,key,i))
            assert cur["key"]==uid
            if tag=="familiar":
                old=read(item(root,"pheval7",i))
                assert old["key"]==uid
            txt=prompts(pics)
            for flip,q in enumerate(cur["displays"]):
                assert q["flip"]==flip
                for j,r in enumerate(q["signal"]):
                    pos,neg=txt[2*j:2*j+2]
                    source,term,bit=parse(pos)
                    assert (source,bit)==("photo",0) and parse(neg)==(source,term,1)
                    assert r["term"]==digest(term)
                    check_signal(r)
                    fresh.append(r["yes_no"])
                    if tag=="familiar":
                        t=old["orders"][flip]
                        assert t["flip"]==flip and t["prompts"][2*j]["name"]==term
                        p=t["signals"][term]["yn"]
                        check_signal(p)
                        prior.append(p["yes_no"])
        if tag=="familiar":
            assert len(prior)==len(fresh)==544
            result["prior"]=prior
        else:assert len(fresh)==314
        result[tag]=fresh
    return result


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--require-identical",action="store_true")
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    table=project(a.work)
    if a.save:store_grade(table,a.save)
    if a.require_identical:assert table==json.loads(gzip.decompress(DATA.read_bytes()))
    print({k:len(v) for k,v in table.items()})

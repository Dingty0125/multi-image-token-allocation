"""Cross-check the frozen two-page preview against a complete 3B likelihood run."""
import argparse
import gzip
import json
import math
from pathlib import Path
from analysis import preview
from .page_onset_check import FIELDS,checked,registry,read,item,selection,doc_choice,file_digest


def compare(q, archived):
    slot=doc_choice(q)
    ll=q["signals"]["ll"]
    assert len(ll["logp"])==len(archived)==len(ll["scores"])==2 and ll["steps"]>0
    means=[math.fsum(values)/ll["steps"] for values in ll["logp"]]
    precise=preview.choose(means)
    drift=max(abs(a-b) for a,b in zip(means,ll["scores"],strict=True))
    return (int(means!=archived),int(precise!=preview.choose(archived)),int(precise!=slot),drift)


def verify(root,strict=False):
    checked(registry()["mppeval3"],root)
    index=root/"mp_data/index.json"
    spec=read(root/"mppeval3/spec.json")
    assert file_digest(index)==spec["index"]
    panels=selection(read(index)["rows"],False,0,0)
    groups={s:i for i,s in enumerate(sorted(b["key"] for b in panels))}
    assert len(groups)==len(panels)==173
    fixed=json.loads(gzip.decompress(preview.FILE.read_bytes()))
    rows=preview.load(preview.FILE.parent/"grids/mppeval7.json.gz")["examples"]
    saved={tuple(row[k] for k in FIELDS[:3]):(row,p) for row,p in zip(rows,fixed,strict=True)}
    assert len(saved)==834
    d=0
    checks=[]
    for i,ref in enumerate(panels):
        actual=read(item(root,"mppeval3",i))
        assert ref["key"]==actual["key"]
        for g,c in zip(actual["galleries"],ref["galleries"],strict=True):
            assert g["pages"]==c["pages"]
            for j,(q,l) in enumerate(zip(g["questions"],c["items"],strict=True)):
                assert q["qid"]==l["qid"] and q["question_sha"]==l["qsha"]
                r,p=saved.pop((groups[ref["key"]],d,j))
                assert preview.choose(p)==r["slot"]
                checks.append(compare(q,p))
            d+=1
    assert d==184 and not saved and len(checks)==834
    changed,slots,rank,drift=zip(*checks)
    report=dict(records=len(checks),different_pairs=sum(changed),different_decisions=sum(slots),
                different_from_worker_rank=sum(rank),maximum_worker_rounding=max(drift))
    if strict and (sum(changed)+sum(slots)+sum(rank)):
        raise ValueError("preview differs from the frozen scores or decisions")
    return report


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--require-identical",action="store_true")
    a=parser.parse_args()
    print(json.dumps(verify(a.work,a.require_identical),sort_keys=True,indent=2))

"""Rebuild the three answer-set sizes per pair using indexed VQA annotations.

These diagnostics are for scoring sensitivity. They are never preview inputs.
"""
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
TARGET=HERE.parent/"data"/"photo_match"/"answer_sizes.json"


def compute(work):
    from .inputs import check_modules
    check_modules()
    from .photo_match_check import panels,clean
    groups,_=panels(work)
    out={}
    for name in ("familiar","single"):
        sizes=[]
        for _,pair in groups[name]:
            x,y=({v for answer in r["answers"] if (v:=clean(answer))} for r in pair)
            assert 0<len(x)<=10 and 0<len(y)<=10
            assert all(r["disjoint"]==x.isdisjoint(y) for r in pair)
            sizes.append([len(x),len(y),len(x|y)])
        out[name]=sizes
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--save",type=Path)
    opts=parser.parse_args()
    result=compute(opts.work)
    if opts.save:
        with opts.save.open("x") as out:
            json.dump(result,out,separators=(",",":"))
            out.write("\n")
    else:
        assert result==json.loads(TARGET.read_text())
    print({n:sum(x+y>u for x,y,u in block) for n,block in result.items()})

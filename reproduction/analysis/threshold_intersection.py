"""Counting improvements with disjoint score intervals in the original page panels."""
from fractions import Fraction as F
import gzip
import json
from pathlib import Path


def evaluate(folder=None):
    directory=Path(__file__).resolve().parents[1]/"data" if folder is None else Path(folder)
    out={}
    for r in ("3","7"):
        name="kdeval"+r
        x=json.loads(gzip.decompress((directory/"rates"/(name+".json.gz")).read_bytes()),parse_float=F)
        assert x["name"]==name and len(x["examples"])==834 and x["groups"]==173
        assert x["columns"]==["B","M0","M1","C0","C1","O0","O1"]
        assert x["rates"]==["n1","n2","n3","n4","f1","f2","f3"]
        for path,offset in (("fixed",28),("native",0)):
            counts={}
            for field in ("score","exact"):
                n=intersect=touch=apart=0
                for z in x["examples"]:
                    t=z[field]
                    i=z["slot"]
                    assert len(t)==49 and i in (0,1)
                    l,b=t[offset],t[offset+5+i]
                    h,d=t[21],t[26+i]
                    if l<b and h<d:
                        n+=1
                        length=min(b,d)-max(l,h)
                        intersect+=length>0
                        touch+=length==0
                        apart+=length<0
                assert n==intersect+touch+apart
                if field=="exact":assert n==intersect
                counts[field]=dict(improved=n,intersection=intersect,no_overlap=touch+apart,
                                   touching=touch,separate=apart)
            out[name+"."+path]=counts
    return out


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path)
    y=p.parse_args()
    print(json.dumps(evaluate(y.data),indent=2))

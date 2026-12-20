"""Recreate directions in isolation and export complete reading grids by wording."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from factor_choices import ROOT,isolated
from factor_example import ORDER,FULL

TEXTS=("U","N","A","X")


def preview(root):
    packet=json.loads(gzip.decompress((root/"hint"/"hteval7.json.gz").read_bytes()))
    assert (packet["name"],packet["panel"],packet["blocks"],packet["exchange"])==("hteval7","hint",174,"all")
    data=packet["examples"]
    assert len(data)==2784
    values=[]
    for i,r in enumerate(data):
        assert (r["group"],r["display"],r["iteration"],r["word"])==(i//16,i//8%2,i//4%2,i%4)
        v=r["preview"]
        assert type(v)==list and len(v)==2 and all(type(x) in (float,int) and math.isfinite(x) for x in v)
        if i%8:assert v==values[-1]
        else:values.append(v)
    assert len(values)==348
    choices=isolated(values)
    assert len(choices)==696
    return data,values,choices


def check(root=ROOT,only=False):
    data,scores,choices=preview(root)
    if only:return choices
    assert [r["slot"] for r in data]==[v for v in choices for _ in range(4)]
    ref=[r["annotated"] for r in data[::4]]
    assert all(type(t) is int and t in (0,1) for t in ref)
    assert [r["annotated"] for r in data]==[v for v in ref for _ in range(4)]
    return dict(checked=len(choices),previews=len(scores),continuations=len(data),
                misses=sum(a!=b for a,b in zip(choices,ref,strict=True)),ties=2*sum(x==y for x,y in scores),
                slots_sha256=sha256(bytes(choices)).hexdigest())


def readings(root,word,exchange=False):
    if word not in TEXTS:raise ValueError("unknown wording")
    data,_,choices=preview(root)
    label="exchange" if exchange else "primary"
    for j,slot in enumerate(choices):
        off={"U":0,"N":1,"A":2+slot,"X":3-slot}[word]
        item=data[4*j+off]
        assert item["slot"]==slot and item["word"]==off
        raw=item[label]["score"]
        assert len(raw)==18 and raw[:9:4]==raw[9::4] and all(type(v)==int and v in (0,1) for v in raw)
        g,d,p=item["group"],item["display"],item["iteration"]
        # The word changes, the allocation stays at the original prediction.
        yield (str(g),f"hint-{label}-{g}-{d}-{p}",288,*(raw[k] for k in ORDER[slot]))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--choices-only",action="store_true")
    g.add_argument("--export",choices=TEXTS)
    p.add_argument("--exchange",action="store_true")
    a=p.parse_args()
    if a.export:
        writer=csv.writer(sys.stdout,lineterminator="\n")
        writer.writerow(FULL)
        writer.writerows(readings(a.data,a.export,a.exchange))
    else:
        if a.exchange:p.error("use --exchange with --export")
        print(json.dumps(check(a.data,a.choices_only),sort_keys=True))

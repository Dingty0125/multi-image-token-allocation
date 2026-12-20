"""Replay the separate text-matched study from Yes-minus-No differences only."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent/"data"
PROGRAM="""import json,math,sys
out=[]
scores=json.load(sys.stdin)
for pair in scores:
    assert type(pair)==list and len(pair)==2
    assert all(type(x) in (float,int) and math.isfinite(x) for x in pair)
    out.extend([max(range(2),key=pair.__getitem__),min(range(2),key=pair.__getitem__)])
print(json.dumps(out))
"""


def isolated(scores):
    blob=json.dumps(scores,allow_nan=False,separators=(",",":")).encode()
    with TemporaryDirectory() as tmp:
        raw=subprocess.check_output([sys.executable,"-IBS","-c",PROGRAM],
                                    input=blob,cwd=tmp,env={},timeout=60)
        assert not list(Path(tmp).iterdir())
    return json.loads(raw)


def check(root=ROOT,only=False):
    packet=json.loads(gzip.decompress((root/"factor"/"fxtext7.json.gz").read_bytes()))
    assert (packet["name"],packet["panel"],packet["blocks"],packet["exchange"])==("fxtext7","text",226,"all")
    data=packet["examples"]
    assert len(data)==1808
    scores=[]
    for i,r in enumerate(data):
        assert (r["group"],r["display"],r["iteration"])==(i//8,i//4%2,i%4)
        v=r["preview"]
        assert type(v)==list and len(v)==2 and all(type(x) in (float,int) and math.isfinite(x) for x in v)
        if i%2:assert v==scores[-1]
        else:scores.append(v)
    assert len(scores)==904
    result=isolated(scores)
    assert len(result)==len(data)
    if only:return result
    assert result==[r["slot"] for r in data]
    assert all(r["annotated"] in (0,1) for r in data)
    ties=2*sum(x==y for x,y in scores)
    errors=sum(int(r["annotated"]!=s) for r,s in zip(data,result,strict=True))
    return dict(checked=len(result),previews=len(scores),misses=errors,ties=ties,
                slots_sha256=sha256(bytes(result)).hexdigest())


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    p.add_argument("--choices-only",action="store_true")
    args=p.parse_args()
    print(json.dumps(check(args.data,args.choices_only),sort_keys=True))

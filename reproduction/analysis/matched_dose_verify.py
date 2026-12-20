"""Recheck descriptive first-query signs using high-precision grouped exponentials."""
from decimal import Decimal, localcontext
from pathlib import Path
import argparse
import base64
import gzip
import json
import struct

from . import matched_dose as model


def verify(data):
    from .matched_dose_first import collect
    values=model.read(data)
    r=list(model.rows(values))
    a=json.loads(gzip.decompress((data/"matched_dose/first.json.gz").read_bytes()),
                 object_pairs_hook=model.unique)
    summary=collect(values,r,a)
    action={"U":1,"U4":21,"U36":245}
    result={k:{sub:{name:[0,0,0] for name in action} for sub in panel}
            for k,panel in summary.items()}
    nearest={k:Decimal(1) for k in action}
    with localcontext() as ctx:
        ctx.prec=160
        ctx.Emax=999999999
        ctx.Emin=-ctx.Emax
        for row,(_,b) in zip(r,a["records"],strict=True):
            selected=[row.panel]+(["evaluation"] if row.panel!="familiar" else [])
            for triple in struct.iter_unpack("<3d",base64.b64decode(b,validate=True)):
                logs=list(map(Decimal.from_float,triple))
                p,q,t=[(x-max(logs)).exp() for x in logs]
                assert min(p,q,t)>0
                right=7*q*(p+q+t)
                for name,n in action.items():
                    left=n*p*t
                    s=int(left>right)-int(left<right)
                    if s:
                        gap=abs(left-right)/max(left,right)
                        # Do not settle the sign of a tiny residual by rounding.
                        assert gap>Decimal("1e-110")
                        nearest[name]=min(nearest[name],gap)
                    else:
                        assert n==21 and logs[0]==logs[1]==logs[2]
                    for panel in selected:
                        result[panel]["all"][name][s+1]+=1
                        if row.error_fixed:
                            result[panel]["E"][name][s+1]+=1
    for k,panel in result.items():
        for sub,counts in panel.items():
            for name,abc in counts.items():
                group=summary[k][sub]
                if group is None:
                    assert not any(abc)
                    continue
                entry=group["first_head"]["D-"+name]
                assert abc==[entry[v] for v in ("D_larger","equal","boost_larger")]
    return dict(digits=160,comparisons=len(r)*28*3,
                minimum_relative_residual={k:str(v) for k,v in nearest.items()},counts=result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    print(json.dumps(verify(parser.parse_args().data),sort_keys=True,indent=2))

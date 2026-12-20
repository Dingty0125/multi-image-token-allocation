"""Verify completed photo readers, optionally compare to the archived numerical export."""
from pathlib import Path
import argparse
import gzip
import json
from . import ordinary_suffix_check as raw
from .jobs import checked,registry
from .score import store_grade
from .inputs import check_modules

DATA=Path(__file__).resolve().parents[1]/"data"/"ordinary_suffix"


def verify(root,name):
    checked(registry()[name],root)
    if name=="oseval7":
        from .ordinary_suffix_prepare import attach_grades
        attach_grades(root)
    obj,stats,proofs=raw.recover(root,name)
    if name=="ossm7":
        assert len(proofs)==180 and min(v["cos"] for v in proofs)>.99
    assert len(stats)==(4 if name=="ossm7" else 2)*obj["blocks"]
    return obj,dict(name=name,pairs=obj["blocks"],requests=len(obj["examples"]),
                    passes=len(stats),one_pass_checks=len(proofs),
                    first_token_changes=sum(not v["top"] for v in proofs))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=raw.NAMES)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--require-identical",action="store_true")
    args=parser.parse_args()
    check_modules()
    data,report=verify(args.work,args.name)
    if args.save or args.require_identical:
        if args.name=="ossm7":raise ValueError("no development export")
        if args.save:store_grade(data,args.save)
        if args.require_identical:
            assert data==json.loads(gzip.decompress((DATA/(args.name+".json.gz")).read_bytes()))
    print(json.dumps(report,sort_keys=True))

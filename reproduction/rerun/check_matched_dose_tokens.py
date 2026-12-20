"""Decode the active trajectories with the original offline tokenizer, without a GPU."""
from pathlib import Path
import argparse,json,os
from .inputs import check_modules,check_inputs,MODULES
from .matched_dose_check import NAMES,file_digest
from .matched_dose_decode import confirm


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("names",choices=NAMES,nargs="+")
    a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    check_modules()
    check_inputs(a.work,["photos","7b"])
    for program in ("matched_dose_design.py","hint_design.py","fill8_design.py","factor_design.py","photo_match_design.py","polar_design3.py"):
        assert file_digest(a.work/program)==MODULES["programs/"+program]
    from .matched_dose_evidence import require,seal_tokens
    for k in a.names:
        require(a.work,k,tokens=False)
        result=confirm(a.work,k)
        seal_tokens(a.work,k,result)
        print(json.dumps(result,sort_keys=True))

"""Find compatible query masks in one head's causal attention biases. Python 3.11+."""
from fractions import Fraction
import argparse
import json
import math
from pathlib import Path
import re
import sys


def number(x):
    if type(x) not in (float,int):
        raise ValueError("expected a number")
    try:
        value=float(x)
    except OverflowError as e:
        raise ValueError("number outside float range") from e
    if type(x) is int and x!=value:
        raise ValueError("integer not represented exactly as a float")
    if not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def inspect_mask(tokens,weights,mask,*,tol=1e-6):
    """Test relative biases. The tolerance is per visible key pair in one row."""
    if type(tokens) is not str or not re.fullmatch("[LRN]+S+",tokens) or not {"L","R"}<=set(tokens):
        raise ValueError("need prefix L and R, optional N, then at least one S")
    if type(weights) not in (list,tuple) or len(weights)!=2:
        raise ValueError("supply the two assigned sums")
    tol=number(tol)
    if tol<0:
        raise ValueError("negative tolerance")
    columns={"N":0.0,"S":0.0}
    for label,weight in zip("LR",weights):
        s=number(weight)
        if s<=0:
            raise ValueError("expected positive weight sums")
        k=tokens.count(label)
        ratio=s/k
        columns[label]=math.log(ratio) if ratio>=sys.float_info.min else math.log(s)-math.log(k)
    offset={c:Fraction(v) for c,v in columns.items()}
    limit=Fraction(tol)
    if not hasattr(mask,"__iter__") or isinstance(mask,(str,bytes,dict)):
        raise ValueError("supply one bias row per query")
    # Positions whose direct attention receives the final coefficients.
    active={"P":"LRNS","V":"LRS","D":"NS","Q":"S"}
    worst=dict.fromkeys(active,Fraction(0))
    first=dict.fromkeys(active)
    n=0
    for i,row in enumerate(mask):
        n+=1
        if i>=len(tokens) or type(row) not in (list,tuple) or not i+1<=len(row)<=len(tokens):
            raise ValueError(f"invalid causal row width at {i}")
        for x in row[i+1:]:
            if x is not None and not (type(x) is float and x==-math.inf):
                raise ValueError(f"future key visible at row {i}")
        # Within a key type all predicted offsets are equal. Only the extrema
        # matter. Subtract them exactly, even at the inclusive tolerance limit.
        low,high={},{}
        for label,z in zip(tokens,row[:i+1]):
            x=number(z)
            if label not in low or x<low[label]:low[label]=x
            if label not in high or x>high[label]:high[label]=x
        off=Fraction(max(high.values()))-Fraction(min(low.values()))
        lower=min(Fraction(x)-offset[c] for c,x in low.items())
        upper=max(Fraction(x)-offset[c] for c,x in high.items())
        error=(off,upper-lower)
        for key,roles in active.items():
            gap=error[tokens[i] in roles]
            worst[key]=max(worst[key],gap)
            if gap>limit and first[key] is None:
                first[key]=i
    if n!=len(tokens):
        raise ValueError("missing query rows")
    # A difference of finite inputs can overflow a display float. Keep the
    # exact decision and use null only for a maximum that cannot be printed.
    display={}
    for key,gap in worst.items():
        try:
            display[key]=float(gap)
        except OverflowError:
            display[key]=None
    return dict(compatible=[key for key,v in first.items() if v is None],
                max_pair_error=display,
                first_mismatch=first,tolerance=tol,queries=n)


def example():
    a,b=math.log(1.5),math.log(0.5)
    return dict(tokens="NLNNRNS",weights=[1.5,0.5],
                mask=[[0],[0,a],[0,0,0],[0,0,0,0],[0,a,0,0,b],
                      [0,0,0,0,0,0],[0,a,0,0,b,0,0]])


def unique(pairs):
    fields=dict(pairs)
    if len(fields)!=len(pairs):
        raise ValueError("duplicate field")
    return fields


def finite_float(text):
    value=number(float(text))
    if not value and re.search("[1-9]",text.lower().split("e")[0]):
        raise ValueError("nonzero number too small for a float")
    return value


def tolerance(text):
    if not re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?",text):
        raise ValueError("expected an ASCII decimal tolerance")
    if re.fullmatch(r"[-+]?[0-9]+",text):
        return number(int(text))
    return finite_float(text)


def invalid(value):
    raise ValueError("invalid JSON constant "+value)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--example",action="store_true",help="inspect the seven-query visual-only example")
    choice.add_argument("--input",type=Path,help="JSON object containing tokens, weights and mask")
    parser.add_argument("--tol",type=tolerance,default=1e-6)
    args=parser.parse_args()
    try:
        if args.example:
            case=example()
        else:
            case=json.loads(args.input.read_bytes(),object_pairs_hook=unique,
                            parse_float=finite_float,parse_constant=invalid)
        if type(case) is not dict or set(case)!={"tokens","weights","mask"}:
            raise ValueError("expected exactly tokens, weights, mask")
        result=inspect_mask(**case,tol=args.tol)
    except (OSError,ValueError,RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result["compatible"] else 1)

"""Which M and C records can be omitted from a gain-only evaluation?

The decision receives no annotator choices, labels or control values. The
separate labelled version receives *only* the B and O grades. The raw-string
case assumes the same deterministic, text-only scorer and references for B,O.
This module is not a predictor. It makes no claims about changing GPU batches.
"""
from pathlib import Path
import sys
from functools import lru_cache

FIELDS=("score","exact")
RULES=FIELDS+("union",)
TASKS=("photo","cord","mp")
STAGES=("full","raw","form","safe","graded")


@lru_cache(maxsize=1)
def cleaners():
    # Import the same normalizers as the original evaluator. Neither needs a label.
    root=Path(__file__).resolve().parents[1]/"rerun"/"programs"
    sys.path.insert(0,str(root))
    try:
        import polar_design3,cord_design
    finally:
        sys.path.pop(0)
    for module in (polar_design3,cord_design):
        if Path(module.__file__).resolve().parent!=root:
            raise RuntimeError("unexpected evaluator location")
    return polar_design3.clean,cord_design.amount


def form(task,field,s):
    """Return the score comparison key and whether this prediction must fail."""
    if type(s) is not str:
        raise TypeError("expected a prediction string, including a possible empty string")
    if task not in TASKS or field not in FIELDS:
        raise ValueError("unknown score contract")
    if task=="mp":
        v=s.lower().strip()
        return v,v in ("","none")
    if field=="exact":
        v=s.strip().casefold()
        return v,not v
    norm,parse=cleaners()
    if task=="photo":
        v=norm(s)
        return v,not v
    v=parse(s)
    return v,v is None


def evidence(task,baseline,joint):
    """Five omission bits: raw match, task match/reject, literal match/reject."""
    if type(baseline) is not str or type(joint) is not str:
        raise TypeError("missing B or O")
    if task not in TASKS:
        raise ValueError("unsupported task")
    result=int(baseline==joint)
    for i,f in enumerate(FIELDS):
        b,_=form(task,f,baseline)
        o,rejected=form(task,f,joint)
        result|=int(b==o)<<(1+2*i)
        result|=int(rejected)<<(2+2*i)
    return result


def text_query(bits,rule="score",stage="safe"):
    if type(bits) is not int or not 0<=bits<32:
        raise ValueError("invalid predicates")
    if bits&1 and (bits&10)!=10:
        raise ValueError("identical text with unequal forms")
    if rule not in RULES or stage not in STAGES[:-1]:
        raise ValueError("unknown query")
    if stage=="full":return True
    if stage=="raw":return not bool(bits&1)
    if rule=="union":
        return any(text_query(bits,f,stage) for f in FIELDS)
    mask=1 if stage=="form" else 3
    return not bool((bits>>(1+2*FIELDS.index(rule)))&mask)


def request_controls(task,baseline,joint,rule="score",stage="safe"):
    """If no matching score contract is known, always acquire both controls."""
    if type(baseline) is not str or type(joint) is not str:
        raise TypeError("missing B or O")
    if stage not in STAGES[:-1]:raise ValueError("expected a text-based stage")
    if task not in TASKS or rule not in RULES:return True
    return text_query(evidence(task,baseline,joint),rule,stage)


def valid_grade(x):
    return type(x) in (int,float) and 0<=x<=1


def grade_query(b,o):
    if not all(map(valid_grade,(b,o))):
        raise ValueError("invalid B or O grade")
    return bool(o>b)

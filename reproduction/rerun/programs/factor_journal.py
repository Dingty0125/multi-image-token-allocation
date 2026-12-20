"""Failure evidence lives outside complete outputs and can never enter the grader."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import os
import traceback


_CURRENT=ContextVar("factor_diagnostics",default=None)


def encode(fields):
    return json.dumps(fields,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def serial(fields):
    try:return json.loads(encode(fields))
    except (ValueError,TypeError):return {"unserializable":repr(fields)}


def remember(phase,**fields):
    """Keep a bounded, per-block history of completed CPU-side observations."""
    state=_CURRENT.get()
    if state is not None:
        state["history"].append(dict(phase=phase,**serial(fields)))


def _persist(issue):
    state=_CURRENT.get()
    if state is None or state["saved"]:return
    record=dict(status="incomplete",eligible=False,history=state["history"],failure=serial(issue))
    # A failed comparison is durable before raising. Neither the success glob
    # nor the scorer admits this extension, even if the process later dies.
    with state["path"].open("x",encoding="utf-8") as out:
        out.write(encode(record)+"\n")
        out.flush()
        os.fsync(out.fileno())
    state["saved"]=True


def snapshot(value):
    """Only called after failure. Never pickle a module, cache, input image or frame."""
    import math
    if isinstance(value,float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("+Inf" if value>0 else "-Inf")
    if value is None or isinstance(value,(float,int,bool,str)):return value
    if isinstance(value,dict):
        return {str(k):snapshot(x) for k,x in value.items() if isinstance(k,(str,int))}
    if isinstance(value,(list,tuple)):
        return [snapshot(x) for x in value]
    if type(value).__module__=="torch" and hasattr(value,"detach"):
        import torch
        from cord_pack import bits
        x=value.detach()
        result=dict(shape=list(x.shape),dtype=str(x.dtype),digest=bits(x.reshape(-1)))
        if x.numel()<=4096:result["values"]=snapshot(x.tolist())
        if x.is_floating_point():
            bad=~torch.isfinite(x)
            n=int(bad.sum().item())
            if n:
                i=int(bad.flatten().int().argmax().item())
                index=[int(v) for v in torch.unravel_index(torch.tensor(i),x.shape)] if x.ndim else []
                result.update(nonfinite=n,index=index,first=snapshot(float(x.flatten()[i])))
                if x.numel()<=4096:result.update(indices=bad.nonzero().tolist())
        return result
    return dict(kind=type(value).__name__)


def difference(left,right):
    import torch
    if left.shape!=right.shape:return dict(shape=[list(left.shape),list(right.shape)])
    changes=left!=right
    count=int(changes.sum().item())
    if not count:return dict(count=0)
    i=int(changes.flatten().int().argmax().item())
    index=[int(v) for v in torch.unravel_index(torch.tensor(i),changes.shape)]
    return dict(count=count,index=index,values=snapshot([float(x.flatten()[i]) for x in (left,right)]),
                max_abs=snapshot(float((left.float()-right.float()).abs().max())))


# These helpers are pinned to their historical versions. Inspect their live
# operands only on a rejected block. No second execution of any forward pass.
def observed(exc):
    tb=exc.__traceback__
    records=[]
    while tb is not None:
        code=tb.tb_frame.f_code
        name=Path(code.co_filename).name
        fn=code.co_name
        scope=tb.tb_frame.f_locals
        tb=tb.tb_next
        keys={
            "chart_vision.py":"checks win inv res v cu h R H W",
            "query_page.py":"pair scores yes no masks h w",
            "neighbor_reader.py":"answers check states tokens gaps decoded row z ids marks m",
            "one_gallery.py":"choices ids pos x xx po g vi non keep flags",
            "retained_bank.py":"orig choices tags cut recipe ix bias counts total expected t n p x access",
            "factor_grid.py":"ans margin check hits limit j seq length row stress tokens actual mask p step",
            "factor_replay.py":"steps prior width seen pos actual records cut gaps paths score changes",
            "factor_run.py":"i side j primary swapped limit flip development display number subset result",
            "cord_pack.py":"ids x masks p vi keep g prefix end start",
            "operand_diagnostic.py":"a b",
        }.get(name)
        if not keys:continue
        details=dict(file=name,function=fn)
        records.append(details)
        try:
            for key in keys.split():
                if key in scope:details[key]=snapshot(scope[key])
            bank=scope.get("self")
            if name=="factor_grid.py" and hasattr(bank,"trace_detail"):
                details["reader"]=snapshot(bank.trace_detail())
            if name=="chart_vision.py":
                res=scope.get("res",{})
                if "saliency" in res:details["saliency_mean"]=snapshot(float(res["saliency"].mean()))
                if "merged" in res and "v" in scope:
                    details["merge_difference"]=difference(scope["v"],res["merged"][scope["inv"]])
                if "calculated" in res and "reference" in res:
                    details["projection_difference"]=difference(res["reference"],res["calculated"])
            if name=="neighbor_reader.py" and "row" in scope:
                i=next(j for j,row in enumerate(scope["answers"]) if row is scope["row"])
                details["physical_row"]=i
                if "margin" in scope["row"] and "marks" in scope:
                    details["step"]=0
                    details["margins"]=snapshot([scope["row"]["margin"],scope["marks"][0]])
                for record in reversed(records[:-1]):
                    if "reader" in record:
                        details["canonical_row"]=record["reader"]["order"][i]
                        break
            if name=="one_gallery.py" and bank is not None:
                for key in ("values","pos","x","ids","vi","non","checks"):
                    if hasattr(bank,key):details["base_"+key]=snapshot(getattr(bank,key))
                if "stock" in scope:
                    for key in ("input_ids","image_grid_thw"):details["stock_"+key]=snapshot(getattr(scope["stock"],key))
        except Exception as problem:
            details["diagnostic_error"]=repr(problem)
    return records


@contextmanager
def capture(path):
    file=Path(path).with_suffix(".incomplete")
    if file.exists():raise FileExistsError(file)
    token=_CURRENT.set(dict(path=file,saved=False,history=[]))
    try:yield
    except BaseException as exc:
        if not _CURRENT.get()["saved"]:
            _persist(dict(where="uncaught",error=repr(exc),operands=observed(exc),
                          frames=[(Path(fr.filename).name,fr.lineno,fr.name) for fr in traceback.extract_tb(exc.__traceback__)]))
        raise
    finally:_CURRENT.reset(token)


def reject(where,**fields):
    _persist(dict(where=where,**fields))
    raise AssertionError(where)


def mismatch(a,b,path=()):
    if type(a) is not type(b):return path
    if isinstance(a,dict):
        if set(a)!=set(b):return path
        for k in a:
            if a[k]!=b[k]:return mismatch(a[k],b[k],path+(k,))
    if isinstance(a,(list,tuple)):
        if len(a)!=len(b):return path
        for i,(x,y) in enumerate(zip(a,b)):
            if x!=y:return mismatch(x,y,path+(i,))
    return path


def same(where,a,b,**fields):
    if a!=b:
        reject(where,path=mismatch(a,b),first=a,second=b,**fields)


def exchange(passes,development):
    first,second=passes
    # A single record includes both complete passes, all replay comparisons
    # and both forced paths, even when the first ordinary row disagrees.
    fields=("plan","details","rows","stress") if development else ("plan","details")
    differing=[k for k in fields if first[k]!=second[k]]
    if differing:
        reject("exchange",fields=differing,
               paths={k:mismatch(first[k],second[k]) for k in differing},passes=passes)

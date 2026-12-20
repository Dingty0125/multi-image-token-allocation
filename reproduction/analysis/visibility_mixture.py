"""A retrospective guarantee over mixtures of eight photo panel and polarity cells.

All signs here are candidate minus 001. Each display contributes at
most one unit of lead on the corrections of 111 over 000. A cue can
only be reintroduced with both displays and polarities. One-cell
extrema may have different attaining assignments.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
from .eight_choices import inputs, sample, TAGS, SIZES, ROOT

CANDIDATES=(4,5)
ZERO=(0,0,0)


def margins(b,o,m,c):
    g=(1-b)*o
    h=c-m
    return g,h,h*g


def values(y,flags,candidate):
    """Attainable (gain count, net overall, net on gains) for a request."""
    assert candidate in CANDIDATES
    idx=(0,7,1,candidate)
    return {margins(*t) for t in product(*[(0,1) if flags[i] else (y[i],) for i in idx])}


def plus(u,v):
    return tuple(a+b for a,b in zip(u,v,strict=True))


def couple(rows,mandatory):
    """One decision governs both display orders."""
    assert len(rows)==2
    combined={plus(x,y) for x,y in product(*rows)}
    if not mandatory:combined.add(ZERO)
    return combined


def envelope(choices):
    """For each attainable net k on gains, keep three separate extrema.

    Minimum h, minimum g and maximum g need not share a realization.
    Each can extend by the same set of next-cue possibilities.
    """
    state={0:(0,0,0)}
    for menu in choices:
        assert menu
        new={}
        for k,(h,gmin,gmax) in state.items():
            for dg,dh,dk in menu:
                u=k+dk
                a,b,c=h+dh,gmin+dg,gmax+dg
                if u in new:
                    x,y,z=new[u]
                    a,b,c=min(a,x),min(b,y),max(c,z)
                new[u]=(a,b,c)
        state=new
    return state


def prices(lines):
    """All real a >= 1 with h+(a-1)k >= 0 on every supplied line."""
    lower=F(1)
    upper=None
    flat=False
    for k,h in lines:
        if k>0:
            lower=max(lower,1-F(h,k))
        elif k<0:
            candidate=1-F(h,k)
            upper=candidate if upper is None else min(upper,candidate)
        elif h<0:
            return None
        elif h==0:
            flat=True
    if upper is not None and upper<lower:return None
    return dict(lower=str(lower),upper=str(upper) if upper is not None else None,flat_tie=flat)


def report(state):
    assert state
    gain=min(x[1] for x in state.values())
    if gain<=0:raise ValueError("the fraction requires positive gain counts throughout")
    share=min(F(k,gl if k<0 else gh) for k,(_,gl,gh) in state.items())
    total=min(x[0] for x in state.values())
    triple=min(h+2*k for k,(h,_,_) in state.items())
    return dict(least_g=gain,least_k=min(state),least_h=total,least_triple=triple,
                fraction=str(share),prices=prices((k,v[0]) for k,v in state.items()),
                frontier=[[k,*state[k]] for k in sorted(state)])


def grid(tag,rows,items):
    """Pair the two displays, retaining both polarities under the same cue ID."""
    n,m=SIZES[tag]
    assert len(items)==n and all(len(x)==m//4 for x in items)
    by_cue=defaultdict(dict)
    for r,(i,miss,y,flags) in zip(rows,sample(rows,tag,136 if tag=="single" else 0),strict=True):
        j,pol=divmod(r["iteration"],2)
        display=r["display"]
        side,labels=items[i][j]
        assert len(labels)==2 and all(len(s)==2 and set(s)<=set("YNU") for s in labels)
        assert r["annotated"]==(side^pol^display)
        assert (pol,display) not in by_cue[i,j]
        by_cue[i,j][pol,display]=(y,flags)
    cells={}
    for pol,name in enumerate(("with","without")):
        results={}
        for arm in CANDIDATES:
            options=[]
            observed=ZERO
            required=0
            for (i,j),group in sorted(by_cue.items()):
                assert len(group)==4
                mandatory=items[i][j][1]==["YN","YN"]
                pair=[group[pol,d] for d in range(2)]
                menu=couple([values(y,f,arm) for y,f in pair],mandatory)
                fixed=ZERO
                if mandatory:
                    required+=1
                    for y,_ in pair:fixed=plus(fixed,margins(y[0],y[7],y[1],y[arm]))
                assert fixed in menu
                observed=plus(observed,fixed)
                options.append(menu)
            assert len(options)==n*m//4
            out=report(envelope(options))
            g,h,k=observed
            assert g>=out["least_g"] and h>=out["least_h"] and k>=out["least_k"]
            assert F(k,g)>=F(out["fraction"]) and h+2*k>=out["least_triple"]
            results[format(arm,"03b")]=dict(aligned=list(observed),retained_cues=required,
                                          total_cues=len(options),**out)
        cells[name]=results
    return cells


def combined(cells,arm):
    rows=[(t+"_"+p,b[arm]) for t,x in cells.items() for p,b in x.items()]
    assert len(rows)==8
    lo=min(F(z["fraction"]) for _,z in rows)
    binding=[tag for tag,z in rows if F(z["fraction"])==lo]
    lines=[(k,h) for _,z in rows for k,h,_,_ in z["frontier"]]
    band=prices(lines)
    equal=[]
    if band is not None:
        q=F(band["lower"])-1
        equal=[tag for tag,z in rows if any(h+q*k==0 for k,h,_,_ in z["frontier"])]
    return dict(fraction=str(lo),attains=binding,prices=band,tie_at_lower=equal)


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    src=inputs()
    obs=json.loads((ROOT/"visibility"/"observations.json").read_bytes())["panels"]
    cells={tag:grid(tag,src[tag],obs[tag]) for tag in TAGS}
    return dict(cells=cells,mixtures={a:combined(cells,a) for a in ("100","101")})


if __name__=="__main__":
    print(json.dumps(main(),indent=2,sort_keys=True))

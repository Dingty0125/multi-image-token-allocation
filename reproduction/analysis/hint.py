"""Analyze the shared preview word on the one-cue photograph panel."""
import argparse
from fractions import Fraction
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path

import numpy as np

from analysis import factor, photo_match as paired

ROOT=Path(__file__).resolve().parents[1]/"data"
N=174
R=4*N
SEED,DRAWS,RANK=261456,100000,95000
TEXTS=("U","N","A","X")
LAYOUTS=("primary","exchange")
FAMILY=("B_A-B_N","OB_A-OB_N","P_N","Q_N","D_N","P_A","Q_A","D_A","I","I_absence-I_presence")
ANCHORS=("00","01","10","11")
LABELS=factor.LABELS
COMPARISONS={**factor.PROFILES,**{factor.pairname(i,j):(i,j) for i,j in (*factor.COMP,(5,7))}}


def routes(slot):
    """Rows in generation order are U, unknown, first, second. Keep the same allocation for X."""
    base=4*np.arange(len(slot))
    return dict(U=base,N=base+1,A=base+2+slot,X=base+3-slot)


def differences(rows,runs,slot,ids):
    a,b=(runs[k] for k in LAYOUTS)
    checks=paired.compare(rows,"layout_diff",a,b,slot)
    changed={k:np.array([r["layout_diff"][k] for r in rows]) for k in paired.LAYOUT}
    # Active gap vectors have the recorded lengths and start with the recorded margins.
    assert np.all(changed["generated"]<=changed["gaps"])
    assert np.all(changed["margin"]<=changed["gaps"])
    assert not np.any(a["first"]&b["first"]&changed["margin"])
    one=(a["length"]==1)&(b["length"]==1)
    assert np.array_equal(changed["margin"][one],changed["gaps"][one])
    changed["votes"]=a["votes"]!=b["votes"]
    changed["marked"]=(a["tie"]|a["cap"])!=(b["tie"]|b["cap"])
    diff={}
    for key,x in changed.items():
        pick,other=factor.orient(x,slot)
        if key in paired.LAYOUT:assert checks["flags"][key]==x.sum()
        diff[key]=dict(all=int(x.sum()),continuations=int(x.any(axis=1).sum()),
                       requests=int(x.reshape(R,-1).any(axis=1).sum()),
                       selected=int(pick.sum()),selected_continuations=int(pick.any(axis=1).sum()),
                       selected_requests=int(pick.reshape(R,-1).any(axis=1).sum()),
                       other_direction_O=int(other.sum()),by_row=x.sum(axis=0).tolist(),
                       by_cell=dict(zip(LABELS,pick.sum(axis=0).tolist())),
                       by_text={k:dict(all=int(x[v].sum()),selected=int(pick[v].sum())) for k,v in ids.items()})
    # All physical grades count for validation, including unused directions and copies.
    # Membership is defined once for each of the two distinct B-to-O comparisons.
    def gain_change(direction):
        g,h=(factor.gains(factor.orient(z["score"],direction)[0]) for z in (a,b))
        return g!=h
    chosen,other=gain_change(slot),gain_change(1-slot)
    diff["membership"]=dict(all=int(chosen.sum()+other.sum()),selected=int(chosen.sum()),
                            by_text={k:int(chosen[v].sum()) for k,v in ids.items()})
    return diff


def build(rows):
    """Check the anonymized export before collapsing four texts to one request."""
    assert isinstance(rows,list) and len(rows)==4*R
    keys={"group","display","iteration","word","slot","swapped","annotated","minimum","consensus"}
    fields=keys|{"preview","primary","exchange","layout_diff"}
    for row in rows:
        assert isinstance(row,dict) and set(row)==fields
        assert all(type(row[k]) is int for k in keys)
        p=row["preview"]
        assert isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) for v in p)
        for k in (*LAYOUTS,"layout_diff"):
            assert isinstance(row[k],dict)
            assert all(isinstance(x,list) and len(x)==18 and all(type(i) is int for i in x)
                       for x in row[k].values())
    def col(k):return np.asarray([r[k] for r in rows])
    g,d,j,w=map(col,("group","display","iteration","word"))
    assert np.array_equal(g,np.repeat(np.arange(N),16))
    assert np.array_equal(d,np.tile(np.repeat([0,1],8),N))
    assert np.array_equal(j,np.tile(np.repeat([0,1],4),2*N))
    assert np.array_equal(w,np.tile(np.arange(4),R))
    slot,truth,swap=map(col,("slot","annotated","swapped"))
    assert all(paired.binary(x) for x in (slot,truth,swap))
    assert swap[::16].sum()==87 and np.array_equal(swap,swap[::16][g])
    owner=truth^d^j
    assert np.array_equal(owner,owner[::16][g])
    preview=col("preview")
    assert preview.dtype.kind in "fiu" and np.isfinite(preview).all()
    assert np.array_equal(preview,np.repeat(preview[::8],8,axis=0))
    assert np.array_equal(slot,paired.choice(preview,j))
    votes,least=map(col,("consensus","minimum"))
    assert all(x.dtype.kind in "iu" and np.isin(x,np.arange(5,11)).all() for x in (votes,least))
    assert np.array_equal(votes,votes[16*g+4*j])
    assert np.array_equal(least,votes.reshape(N,16).min(axis=1)[g])
    assert (least[::16]>=6).sum()==152
    runs={}
    for mode in LAYOUTS:
        raw,_=paired.grades(rows,mode,slot)
        for x in raw.values():factor.orient(x,slot)
        assert np.where(raw["score"],raw["votes"]==votes[:,None],raw["votes"]<=10-votes[:,None]).all()
        assert ((raw["length"]>1)|(raw["first"]==raw["tie"])).all()
        runs[mode]=raw
    ids=routes(slot[::4])
    diff=differences(rows,runs,slot,ids)
    cov=dict(group=g[::4],display=d[::4],polarity=j[::4],slot=slot[::4],actual=truth[::4],
             swap=swap[::4],tie=preview[::4,0]==preview[::4,1],majority=least[::4]>=6)
    return cov,runs,diff


def scores(y):
    """B, O minus B, g p, g q, g (q minus p), g for a single text."""
    assert y.ndim==2 and y.shape[1]==8 and paired.binary(y)
    b,s,_,hs,k,_,kh,o=y.astype(np.int64).T
    g=(1-b)*o
    p=g*(hs-k)
    q=g*(s-kh)
    return np.column_stack((b,o-b,p,q,q-p,g))


VALUES=scores(np.asarray(factor.ALL))


@lru_cache(maxsize=6561)
def freedom(fixed,unknown):
    """One bit per distinct selected call. Each row jointly completes both anchors and controls."""
    assert 0<=fixed<=255 and 0<=unknown<=255 and fixed&unknown==0
    z=VALUES[(np.arange(256)&(255^unknown))==fixed]
    assert len(z)==2**int(unknown).bit_count()
    return z.min(axis=0),z.max(axis=0)


def endpoints(y,marked):
    assert marked.shape==y.shape and (marked.dtype.kind=="b" or paired.binary(marked))
    mask=factor.index(marked.astype(np.int64))
    fixed=factor.index(y)&(255^mask)
    limits=np.array([freedom(a,b) for a,b in zip(fixed.tolist(),mask.tolist(),strict=True)])
    return limits.reshape(-1,2,6).transpose(1,0,2)


def combine(n,opposite_n,a,opposite_a,polarity):
    """Pass all lower endpoints first, or all upper first. Subtraction reverses the second endpoint."""
    i=a[:,4]-opposite_n[:,4]
    reverse_i=opposite_a[:,4]-n[:,4]
    return np.column_stack((a[:,:2]-opposite_n[:,:2],n[:,2:5],a[:,2:5],i,
                            np.where(polarity,2*i,-2*reverse_i),n[:,5],a[:,5]))


def extremes(neutral,actual,flag_n,flag_a,polarity):
    """Return the ten request scores and sharp single-term totals, including the two gain counts."""
    assert neutral.shape==actual.shape and polarity.shape==(len(neutral),) and paired.binary(polarity)
    n,a=scores(neutral),scores(actual)
    nl,nh=endpoints(neutral,flag_n)
    al,ah=endpoints(actual,flag_a)
    observed=combine(n,n,a,a,polarity)
    lower=combine(nl,nh,al,ah,polarity)
    upper=combine(nh,nl,ah,al,polarity)
    assert np.all((lower<=observed)&(observed<=upper))
    totals=np.stack([z.sum(axis=0) for z in (lower,observed,upper)],axis=1)
    return observed[:,:10],dict(zip((*FAMILY,"gain_N","gain_A"),totals.tolist(),strict=True))


def simultaneous(pair,draws=DRAWS,order=RANK):
    """Ten integer sums of four requests per pair. One unit of the sum is 25/n points.

    As in photo_match.simultaneous, order rational squared ratios before taking any roots.
    Resetting the same PCG64 stream for each layout shares every sampled pair index.
    """
    n,c=pair.shape
    assert n>1 and c==len(FAMILY) and pair.dtype.kind=="i" and np.max(abs(pair))<=32
    assert 1<order<=draws
    rng=np.random.Generator(np.random.PCG64(SEED))
    centers=pair.sum(axis=0,dtype=np.int64)
    dev=np.empty((draws,c),dtype=np.int64)
    for start in range(0,draws,1000):
        k=min(draws-start,1000)
        ids=rng.integers(0,n,size=(k,n),dtype=np.int64)
        dev[start:start+k]=pair[ids].sum(axis=1,dtype=np.int64)-centers
    spread=[]
    catalogs=[]
    for col,x in zip(pair.T,dev.T,strict=True):
        v=x.tolist()
        s=draws*sum(t*t for t in v)-sum(v)**2
        assert (s>0)==bool(np.ptp(col))
        spread.append(s)
        if s:
            u,inv=np.unique(abs(x),return_inverse=True)
            catalogs.append(([Fraction(t*t,s) for t in u.tolist()],inv))
    correction=draws*(draws-1)
    maximum=critical=None
    if catalogs:
        values=sorted({r for ratios,_ in catalogs for r in ratios})
        ranks={r:i for i,r in enumerate(values)}
        maxima=np.zeros(draws,dtype=np.int64)
        for ratios,inv in catalogs:
            np.maximum(maxima,np.array([ranks[r] for r in ratios])[inv],out=maxima)
        maximum=values[np.partition(maxima,order-1)[order-1]]
        critical=math.sqrt(maximum*correction)
    limits={}
    for key,v,s in zip(FAMILY,centers.tolist(),spread,strict=True):
        row=dict(value=25*v/n,se=None,low=None,high=None)
        if s:
            square=maximum*s
            radius=math.sqrt(square)
            # Rationalizing the nearer endpoint preserves an exact zero and its sign test.
            far=abs(v)+radius
            near=float(v*v-square)/far if far else 0.
            lo,hi=(near,far) if v>=0 else (-far,-near)
            row.update(se=25*math.sqrt(s/correction)/n,low=25*lo/n,high=25*hi/n)
        limits[key]=row
    return limits,dict(seed=SEED,draws=draws,order=order,pairs=[n],contrasts=c,
                       calibrated=len(catalogs),critical=critical)


def signed(x,groups,total):
    """Signed total, points over the entire slice and conditional mean on the given rows."""
    net=x.sum().item()
    return dict(net=net,points=100*net/total if total else None,mean=net/len(x) if len(x) else None,
                contributing_pairs=len(np.unique(groups[x!=0])),
                net_pairs=int(np.count_nonzero(np.bincount(groups,weights=x))))


def contrast(a,b,groups,total):
    d=factor.difference(a,b,np.ones(len(a),dtype=bool),groups)
    result=signed(a-b,groups,total)
    assert d["net"]==result["net"]
    return {**d,**result}


def arms(y,groups,total):
    success=dict(zip(LABELS,y.sum(axis=0).tolist(),strict=True))
    pairs={k:len(np.unique(groups[v==1])) for k,v in zip(LABELS,y.T,strict=True)}
    compar={k:contrast(y[:,a],y[:,b],groups,total) for k,(a,b) in COMPARISONS.items()}
    losses={LABELS[k]:factor.summarize((y[:,7]==1)&(y[:,j]==0),groups)
            for k,j in zip(factor.SINGLES,factor.DOUBLES,strict=True)}
    for v in losses.values():v["fraction"]=v["count"]/len(y) if len(y) else None
    assert losses["010"]["count"]==compar["101-111"]["losses"]
    shift=signed(y[:,1]-y[:,6]-y[:,3]+y[:,4],groups,total)
    assert shift["net"]==compar["QQ"]["net"]-compar["PP"]["net"]
    return dict(requests=len(y),pairs=len(np.unique(groups)),success=success,success_pairs=pairs,
                fractions={k:v/len(y) if len(y) else None for k,v in success.items()},
                contrasts=compar,removal_losses=losses,D=shift)


def describe(y,groups):
    gain=factor.gains(y)
    loss=(y[:,0]==1)&(y[:,7]==0)
    return dict(gain=factor.summarize(gain,groups),loss=factor.summarize(loss,groups),
                advantage=contrast(y[:,7],y[:,0],groups,len(y)),
                overall=arms(y,groups,len(y)),on_gains=arms(y[gain],groups[gain],len(y)))


def turnover(neutral,actual,groups):
    """Observed memberships only. Departures enter I with a minus sign."""
    n,a=scores(neutral),scores(actual)
    before=2*neutral[:,0]+neutral[:,7]
    after=2*actual[:,0]+actual[:,7]
    table=np.bincount(4*before+after,minlength=16).reshape(4,4)
    gn,ga=before==1,after==1
    assert table[1].sum()==n[:,5].sum() and table[:,1].sum()==a[:,5].sum()
    pieces={}
    delta=a[:,4]-n[:,4]
    for label,mask in (("retained",gn&ga),("arrivals",~gn&ga),("departures",gn&~ga),("neither",~gn&~ga)):
        d=factor.summarize(mask,groups)
        d.update(signed(delta[mask],groups[mask],len(n)))
        for key,z,member in (("N",n,gn),("A",a,ga)):
            on=mask&member
            d[key]={k:signed(z[on,j],groups[on],len(n)) for j,k in enumerate(("P","Q","D"),2)}
        pieces[label]=d
    assert sum(d["count"] for d in pieces.values())==len(n)
    assert sum(d["net"] for d in pieces.values())==delta.sum()
    return dict(order=list(ANCHORS),N_to_A=table.tolist(),parts=pieces,I=signed(delta,groups,len(n)))


def breakdown(y,groups,mask):
    groups=groups[mask]
    rows={k:v[mask] for k,v in y.items()}
    texts={k:describe(v,groups) for k,v in rows.items()}
    b={k:v[:,0] for k,v in rows.items()}
    changes={left+"-"+right:contrast(b[left],b[right],groups,len(groups))
             for left,right in (("A","X"),("A","N"),("N","U"),("A","U"),("X","N"))}
    changes["half_sum-N"]=signed((b["A"]+b["X"])/2-b["N"],groups,len(groups))
    moves=turnover(rows["N"],rows["A"],groups)
    assert moves["I"]["net"]==texts["A"]["on_gains"]["D"]["net"]-texts["N"]["on_gains"]["D"]["net"]
    return dict(requests=len(groups),pairs=len(np.unique(groups)),texts=texts,B=changes,turnover=moves)


def subsets(cov):
    right=cov["slot"]==cov["actual"]
    return dict(all=np.ones(len(right),dtype=bool),correct_choice=right,wrong_choice=~right,
                ties=cov["tie"],presence=cov["polarity"]==0,absence=cov["polarity"]==1,
                display0=cov["display"]==0,display1=cov["display"]==1,
                majority=cov["majority"],five_vote=~cov["majority"])


def selected(raw,cov):
    """Pick four texts and the same eight coordinates within each. Count tied stops once."""
    ids=routes(cov["slot"])
    slot=np.repeat(cov["slot"],4)
    score,_=factor.orient(raw["score"],slot)
    y={k:score[v] for k,v in ids.items()}
    flags={k:raw[k] for k in ("first","tie","cap")}
    flags["stopped_at_cap"]=(raw["length"]==24)&(raw["cap"]==0)
    flags["marked"]=flags["tie"]|flags["cap"]
    chosen={k:factor.orient(v,slot)[0] for k,v in flags.items()}
    marked={k:chosen["marked"][ix] for k,ix in ids.items()}
    info={}
    for k,ix in ids.items():
        touched=marked[k].any(axis=1)
        info[k]=dict(count=int(marked[k].sum()),touched=factor.summarize(touched,cov["group"]),
                     gain_touched=factor.summarize(touched&factor.gains(y[k]),cov["group"]),
                     all_rows={f:int(z[ix].sum()) for f,z in flags.items()},
                     by_cell={f:dict(zip(LABELS,z[ix].sum(axis=0).tolist())) for f,z in chosen.items()})
    return y,marked,info


def outcome(raw,cov,draws=DRAWS,order=RANK):
    y,marked,flags=selected(raw,cov)
    group=cov["group"]
    assert np.array_equal(group,np.repeat(np.arange(N),4))
    x,bounds=extremes(y["N"],y["A"],marked["N"],marked["A"],cov["polarity"])
    pair=x.reshape(N,4,len(FAMILY)).sum(axis=1)
    limits,bootstrap=simultaneous(pair,draws,order)
    points={k:[100*v/R for v in bounds[k]] for k in FAMILY}
    assert all(limits[k]["value"]==points[k][1] for k in FAMILY)
    groups={k:breakdown(y,group,v) for k,v in subsets(cov).items()}
    polarity={k:groups[k]["turnover"]["I"] for k in ("presence","absence")}
    all_=groups["all"]
    assert bounds["I"][1]==all_["turnover"]["I"]["net"]
    assert bounds["I_absence-I_presence"][1]==2*(polarity["absence"]["net"]-polarity["presence"]["net"])
    assert bounds["B_A-B_N"][1]==all_["B"]["A-N"]["net"]
    assert bounds["OB_A-OB_N"][1]==all_["texts"]["A"]["advantage"]["net"]-all_["texts"]["N"]["advantage"]["net"]
    for k in ("N","A"):
        t=all_["texts"][k]
        assert bounds["gain_"+k][1]==t["gain"]["count"]
        for side in ("P","Q"):
            assert bounds[side+"_"+k][1]==t["on_gains"]["contrasts"][2*side]["net"]
        assert bounds["D_"+k][1]==t["on_gains"]["D"]["net"]
    return dict(n=R,groups=N,flags=flags,subgroups=groups,polarity=polarity,
                bounds=bounds,bound_points=points,limits=limits,bootstrap=bootstrap)


def side(lo,hi):
    if lo is None or hi is None:return 0
    return 1 if lo>0 and hi>0 else -1 if lo<0 and hi<0 else 0


def decide(layout):
    fixed,limits,signs={},{},{}
    for k in FAMILY:
        low,observed,high=layout["bounds"][k]
        row=layout["limits"][k]
        fixed[k]=side(low,high)
        limits[k]=side(row["low"],row["high"])
        signs[k]=fixed[k] if fixed[k]==limits[k] and fixed[k]*observed>0 else 0
    positive={k:layout["bounds"]["gain_"+k][0]>0 for k in ("N","A")}
    return dict(fixed=fixed,limits=limits,signs=signs,positive_gain=positive)


def finish(runs,diff):
    by_layout={k:decide(runs[k]) for k in LAYOUTS}
    one,two=(by_layout[k] for k in LAYOUTS)
    grade=diff["score"]["all"]==0
    membership=diff["membership"]["all"]==0
    valid=grade and membership
    signs={k:one["signs"][k] if valid and one["signs"][k]==two["signs"][k] else 0 for k in FAMILY}
    reversal={k:all(x["positive_gain"][k] for x in (one,two)) and
              (signs["P_"+k],signs["Q_"+k],signs["D_"+k])==(-1,1,1) for k in ("N","A")}
    helps=signs["B_A-B_N"]==1
    shrinks=signs["OB_A-OB_N"]==-1
    smaller=signs["I"]==-1
    return dict(grade_agreement=grade,membership_agreement=membership,by_layout=by_layout,
                supported_signs=signs,helps_B=helps,shrinks_advantage=shrinks,both=helps and shrinks,
                reversal=reversal,persistence=reversal["A"],shared_reversal=all(reversal.values()),
                smaller_shift=smaller,attenuation=smaller and signs["D_A"]==signs["D_N"]==1,
                more_negative_absence=signs["I_absence-I_presence"]==-1)


def analyze_rows(rows,draws=DRAWS,order=RANK):
    cov,raw,diff=build(rows)
    groups=cov["group"]
    wrong=cov["slot"]!=cov["actual"]
    preview={k:dict(total=factor.summarize(v,groups),errors=factor.summarize(v&wrong,groups),
                    ties=factor.summarize(v&cov["tie"],groups)) for k,v in subsets(cov).items()}
    runs={k:outcome(v,cov,draws,order) for k,v in raw.items()}
    decision=finish(runs,diff)
    if decision["grade_agreement"]:
        assert decision["membership_agreement"]
        for k in ("subgroups","limits","bootstrap"):
            assert runs["primary"][k]==runs["exchange"][k]
    return dict(pairs=N,requests=R,continuations=len(rows),physical=36*len(rows),
                swapped_pairs=int(cov["swap"][::4].sum()),texts=list(TEXTS),family=list(FAMILY),
                preview=preview,preview_displays=dict(total=R//2,ties=int(cov["tie"][::2].sum())),
                layouts=runs,difference=diff,decision=decision)


def report(data):
    if not __debug__:raise RuntimeError("enable assertions")
    assert isinstance(data,dict) and set(data)=={"name","panel","blocks","exchange","examples"}
    assert type(data["blocks"]) is int
    assert (data["name"],data["panel"],data["blocks"],data["exchange"])==("hteval7","hint",N,"all")
    return analyze_rows(data["examples"])


def analyze(root=ROOT):
    return report(json.loads(gzip.decompress((root/"hint"/"hteval7.json.gz").read_bytes())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    print(json.dumps(analyze(parser.parse_args().root),sort_keys=True,allow_nan=False))

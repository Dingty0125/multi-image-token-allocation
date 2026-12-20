"""Grade the historical cohort and the matched onset grid without mixing executions."""
import argparse
from collections import Counter
from pathlib import Path
import gzip
import json
import numpy as np
from . import onset as o


def validated(new,before):
    assert new['name']=='oitrain3' and new['columns']==o.names() and new['groups']==o.BLOCKS
    assert len(new['examples'])==o.N==len(before)
    for i,(q,p) in enumerate(zip(new['examples'],before,strict=True)):
        assert (q['group'],q['display'],q['prompt'])==(i//8,i%8//4,i%4)
        assert q['slot']==p['slot'] and q['annotated']==p['annotated']
        for field in o.FIELDS:
            col=q[field]
            assert len(col)==96 and all(type(x) is int for x in col)
            assert all(1<=v<=24 for v in col) if field=='length' else set(col)<={0,1}
            for base in range(0,96,32):
                assert col[base]==col[base+16] and col[base+4]==col[base+20]
                if base:
                    for start in (0,16):
                        for r in (0,3,8,11):
                            a=base+start+r
                            assert col[a]==col[a+4]
        assert all(a<=b for a,b in zip(q['first'],q['tie'],strict=True))
        assert all(n==24 or not cap for n,cap in zip(q['length'],q['cap'],strict=True))
    return new['examples']


def fuse(a,b):
    assert len(a)==len(b)==8
    return ''.join(max(x,y) for x,y in zip(a,b,strict=True))


def observations(rows,old,path):
    # Each v has both grading rules followed by cap, first tie and any-tie indicators.
    keys=(*o.GRADES,'cap','first','tie')
    out=[]
    for i,(q,p) in enumerate(zip(rows,old,strict=True)):
        r=dict(i=i,slot=q['slot'],annotated=q['annotated'],history=p[path])
        for c,v in enumerate(o.CONDITIONS):
            ix=[32*k+16*q['slot']+4*c+j for k in (o.PATHS.index(path),2) for j in range(4)]
            assert [o.names()[h] for h in ix]==[
                '.'.join((s,str(q['slot']),v,l)) for s in (('f1' if path=='fixed' else 'n1'),'n4') for l in 'BMCO']
            r[v]={a:o.bitstring([q[a][h] for h in ix]) for a in keys}
        out.append(r)
    return out


def encoded(r,v,grade):
    d=r[v]
    return d[grade]+fuse(d['cap'],d['first' if v=='history' else 'tie'])


def clear(row):
    return '1' not in row[8:]


def marginal(codes):
    low,high=zip(*(o.cells(t[:8]) for t in codes),strict=True)
    w,s,dh=map(sum,zip(*(o.units(t[:8]) for t in codes),strict=True))
    h=lambda a:(0,-1,1,0,0)[a]
    pairs=list(zip(low,high,strict=True))
    tab=Counter(pairs)
    matrix=[[tab[j,k] for k in range(4)] for j in range(4)]
    both=sum(map(sum,matrix))
    lo=sum(x>=0 for x in low)
    hi=sum(x>=0 for x in high)
    assert sum(h(x) for x in high)-sum(h(x) for x in low)==dh
    assert s==sum((h(j)-h(i))*matrix[i][j] for i in range(4) for j in range(4))
    assert w==2*(matrix[1][2]-matrix[2][1])
    def count(ids):
        ids=list(ids)
        return dict(n=len(ids),pairs=len({i//8 for i in ids}),
                    clear=sum(clear(codes[i]) for i in ids))
    def locate(v):
        return count(i for i,t in enumerate(codes) if t[:8]==v)
    return dict(low=lo, high=hi, common=both, low_only=lo-both, high_only=hi-both,
                matrix=matrix, H_low=sum(map(h,low)), H_high=sum(map(h,high)),
                forward=locate(o.F), reverse=locate(o.R), clear=sum(map(clear,codes)),
                common_counts=count(i for i,t in enumerate(pairs) if min(t)>=0),
                W=w, S=s, E=dh-s, deltaH=dh)


def tally(a,b,ids=None):
    ids=range(o.N) if ids is None else ids
    assert len(a)==len(b)==o.N
    def intersect(test):
        x={i for i in ids if test(a[i][:8])}
        y={i for i in ids if test(b[i][:8])}
        return dict(first=len(x),second=len(y),joint=len(x & y),lost=len(x-y),new=len(y-x),
                    clear_joint=sum(clear(a[i]) and clear(b[i]) for i in x&y))
    exact=[i for i in ids if a[i][:8]==b[i][:8]]
    return dict(n=len(ids),clear=sum(clear(a[i]) and clear(b[i]) for i in ids),
                exact=len(exact),exact_clear=sum(clear(a[i]) and clear(b[i]) for i in exact),
                low=intersect(lambda t:o.cell(t[:4])>=0),
                high=intersect(lambda t:o.cell(t[4:])>=0),
                common=intersect(lambda t:min(o.cells(t))>=0),
                forward=intersect(lambda t:t==o.F),reverse=intersect(lambda t:t==o.R))


def conditioned(col,ids):
    """IDs are always the historical parsed-amount cohort, also when scoring literally."""
    def partition(a,indexes):
        cnt=Counter(o.signature(a[i][:8]) for i in indexes)
        first=[i for i in indexes if a[i][:8]==o.F]
        positive=[i for i in indexes if a[i][2]==a[i][5]=='1']
        return dict(n=len(indexes),states={k:cnt[k] for k in o.LABELS},
                    clear=sum(clear(a[i]) for i in indexes),
                    clear_forward=sum(clear(a[i]) for i in first),pairs_forward=len({i//8 for i in first}),
                    two_successes=len(positive), clear_two_successes=sum(clear(a[i]) for i in positive))
    prior=col['history']
    real=col['QR']
    onset=col['PR']
    same=[i for i in ids if prior[i][:8]==real[i][:8]]
    same_gain=[i for i in ids if min(o.cells(real[i][:8]))>=0]
    current=[i for i in ids if real[i][:8]==o.F]
    joint=[i for i in current if onset[i][:8]==o.F]
    case={}
    for k,a in col.items():
        case[k]=dict(all=partition(a,ids),repeated=partition(a,same),
                     same_as_QR=tally(real,a,ids),on_exact=tally(real,a,same))
    return dict(n=len(ids),current_gain=len(same_gain),current_exact=len(same),
                current_forward=len(current),joint_forward=len(joint),
                joint_pairs=len({i//8 for i in joint}),
                joint_clear=sum(clear(real[i]) and clear(onset[i]) for i in joint),
                joint_history_clear=sum(clear(real[i]) and clear(onset[i]) and clear(prior[i]) for i in joint),
                joint_over_current=len(joint)/len(current) if current else None,
                joint_over_original=len(joint)/len(ids) if ids else None,
                exact_clear=sum(clear(real[i]) and clear(prior[i]) for i in same),
                repeated_intersection=Counter(''.join(str(int(col[k][i][:8]==o.F))
                    for k in o.CONDITIONS) for i in ids),cases=case)


def panel(rows,path,grade,cohort):
    cols={u:[encoded(r,u,grade) for r in rows] for u in ('history',*o.CONDITIONS)}
    inputs=list(zip(*(cols[u] for u in o.CONDITIONS),strict=True))
    delta=np.array([o.contrast(z) for z in inputs],dtype='int32')
    limits=np.array([o.bounds(z,path=='native') for z in inputs],dtype='int32')
    assert delta.shape==(o.N,4) and limits.shape==(o.N,4,2)
    assert (limits[:,:,0]<=delta).all() and (limits[:,:,1]>=delta).all()
    result={v:marginal(z) for v,z in cols.items()}
    pairs={}
    for a,b in [('history','QR'),('QR','PR'),('QX','PX'),('QR','QX'),('PR','PX')]:
        t=tally(cols[a],cols[b])
        if (a,b) in [('QR','PR'),('QX','PX')]:
            assert t['high']['lost']==t['high']['new']==0
            if path=='native':
                assert all(t[k]['lost']==t[k]['new']==0 for k in ('low','common'))
        pairs[a+'_'+b]=t
    counts=delta.sum(axis=0).tolist()
    for j,metric in enumerate(o.STAT[:3]):
        assert counts[j]==result["QR"][metric]-result["PR"][metric]
    assert counts[3]==counts[0]-result["QX"]["W"]+result["PX"]["W"]
    common_clear=sum(all(map(clear,z)) for z in inputs)
    summaries={}
    for j,name in enumerate(o.STAT):
        summaries[name]=dict(numerator=counts[j],points=counts[j]*100/o.N,
                             bounds=limits[:,j,:].sum(axis=0).tolist(),
                             clear=common_clear if j==3 else pairs["QR_PR"]["clear"])
    ret=dict(results=result,comparisons=pairs,contrasts=summaries)
    if path=='fixed':
        ret['history']={kind:conditioned(cols,cohort[kind]) for kind in ('common','switches')}
        if grade=='score':
            assert result['history']['forward']['n']==55 and result['history']['reverse']['n']==0
            assert result['history']['common']==149
            target=ret['history']['switches']
            assert target['current_exact']==target['current_forward']
            assert target['cases']['PR']['on_exact']['exact']==target['joint_forward']
    return ret,delta


def bootstrap(data,contrasts):
    # One sampled vector per draw, shared by both schedules and the four statistics.
    x=contrasts.reshape(o.BLOCKS,8,8).sum(axis=1,dtype='int64')
    assert x.shape==(186,8)
    gen=np.random.Generator(np.random.PCG64(o.DRAW_SEED))
    samples=np.empty((o.DRAWS,8),dtype=np.int64)
    for start in range(0,o.DRAWS,400):
        ids=gen.integers(0,o.BLOCKS,(400,o.BLOCKS))
        samples[start:start+400]=x[ids].sum(axis=1)
    center=x.sum(axis=0)
    diff=samples-center
    active=np.any(x!=x[0],axis=0)
    sd=diff.std(axis=0,ddof=1)
    assert np.array_equal(active,sd>0)
    if active.any():
        maxima=(np.abs(diff[:,active])/sd[active]).max(axis=1)
        crit=float(np.partition(maxima,94999)[94999])
    else:
        maxima=np.zeros(o.DRAWS)
        crit=0.
    for i,(path,name) in enumerate((q,j) for q in o.PATHS for j in o.STAT):
        obj=data[path]['score']['contrasts'][name]
        assert obj['numerator']==int(center[i])
        if active[i]:
            se=float(sd[i])*100/o.N
            p=obj['points']
            lo,hi=p-crit*se,p+crit*se
            sign='positive' if lo>1e-10 else 'negative' if hi< -1e-10 else 'open'
            obj.update(se=se,low=lo,high=hi,sign=sign)
        else:
            obj.update(se=0.,low=None,high=None,sign='constant')
    return dict(seed=o.DRAW_SEED,draws=o.DRAWS,order=95000,tests=8,
                active=int(active.sum()),critical=crit,below=int((maxima<crit).sum()),
                equal=int((maxima==crit).sum()))


def analyze(new,history):
    previous=o.before(history)
    panel_rows=validated(new,previous)
    ids=o.freeze(previous)
    data=dict(n=o.N,pairs=o.BLOCKS,misses=len(ids['misses']),conditions=list(o.CONDITIONS))
    counts=[]
    linked={}
    for path in o.PATHS:
        detail=observations(panel_rows,previous,path)
        linked[path]=detail
        data[path]={}
        for grade in o.GRADES:
            item,z=panel(detail,path,grade,ids)
            data[path][grade]=item
            if grade=='score':
                counts.append(z)
        # High-width outcomes are stored once, at the very same row IDs for both paths.
        if path=='native':
            for a,b in zip(linked["fixed"],linked["native"],strict=True):
                assert all(a[v][k][4:]==b[v][k][4:] for v in (*o.CONDITIONS,'history') for k in a[v])
        data[path]['flags']={v:{f:sum('1' in r[v][f] for r in detail)
            for f in detail[0][v] if f not in o.GRADES} for v in (*o.CONDITIONS,'history')}
    data['bootstrap']=bootstrap(data,np.column_stack(counts))
    return data,linked


def dumps(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def write(path,buf):
    if path.is_file():
        assert path.read_bytes()==buf,path
    else:
        with path.open('xb') as f:
            f.write(buf)


def main():
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grades',type=Path,default=o.DATA)
    p.add_argument('--patterns',type=Path,help="Write a gzip file with linked anonymous signatures")
    p.add_argument('--output',type=Path,help="Write the full report as JSON")
    args=p.parse_args()
    data,linked=analyze(o.load(args.grades/'oitrain3.json.gz'),o.load(args.grades/'rktrain3.json.gz'))
    if args.patterns:
        write(args.patterns,gzip.compress(dumps(linked).encode(),mtime=0))
    if args.output:
        write(args.output,(dumps(data)+'\n').encode())
    else:
        print(dumps(data))


if __name__=="__main__":
    main()

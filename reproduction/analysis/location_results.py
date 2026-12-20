"""Rebuild both location readers, all supplier orientations and the fixed 48-column inference."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import json
import numpy as np
from . import location_inputs as src,location_policy as p
from . import arrival_stats as primary,arrival_intervals as ci
from .orientation import near

METRICS=primary.METRICS
SEED=261285
NAMES=tuple(m+'.'+label for m in src.MODELS for label in p.TERMS)
assert len(set(NAMES))==48


def change(row,key,large,small,y):
    """Compare donor-supplied readings only. The unchanged own term receives equal mass."""
    masks=src.decode(row['masks'])
    tally=Counter()
    for i,r in enumerate(row['records']):
        # Indices 0 and 1 share an original page, as do 2 and 3, in both display orders.
        u=p.assign(key,i,i^1,i^1,large,small)
        for j in (i^2,i^3):
            v=p.assign(key,i,j,j,large,small)
            count=(masks[u]^masks[v]).bit_count()
            assert count%2==0
            x=y[i,p.COLUMNS.index(u)]
            z=y[i,p.COLUMNS.index(v)]
            diff=r['strings'][u]!=r['strings'][v]
            assert int(x!=z)<=diff<=int(count>0)
            tally.update(comparisons=1,mask=int(count>0),sites=count//2,string=int(diff),
                         grade=int(x!=z),positive=int(x>z),negative=int(x<z),equal=int(x==z),
                         gain=float(x-z),absolute=float(abs(x-z)))
    assert tally['comparisons']==8 and tally['positive']+tally['negative']==tally['grade']
    assert tally['grade']+tally['equal']==8
    return tally


def view(g,row):
    select=[t['selector_text'] for t in g['questions']]
    large,small=(tuple(t[k] for t in g['questions']) for k in ('large','small'))
    arm,net=p.policy_bank(large,small)
    aliases=p.alias_groups(row['masks'])
    boxes=np.array([[primary.boxes([r['calls'][k]]) for k in p.COLUMNS] for r in row['records']])
    assert boxes.shape==(4,15,4,5)
    text=[r['reader_text'] for r in row['records']]
    lengths=np.array([[r['calls'][k][2] for k in p.COLUMNS] for r in row['records']])
    charges=p.ledger(arm,select,text,lengths)
    results={}
    for j,metric in enumerate(METRICS):
        band=p.bound(net,boxes[:,:,j],aliases)
        values=boxes[:,:,j,0]
        levels={};moved={}
        for policy,weights in arm.items():
            z=levels[policy]={name:float(np.sum(w*values)) for name,w in weights.items()}
            direct=[p.direct(values,policy,t,large,small) for t in p.MATCHINGS]
            near([z['H'],z['M1'],z['M2'],z['M']],direct+[(direct[1]+direct[2])/2])
            moved[policy]=change(row,policy,large,small,values)
            near(z['H']-z['M'],moved[policy]['gain']/16)
        signed=p.differences(levels)
        near(band[:,0],list(signed.values()))
        both={t:p.direct(values,'11',t,large,small,True) for t in p.MATCHINGS}
        x=both['H']-(both['M1']+both['M2'])/2
        near(signed['D_11']-x,signed['Interaction']/2)
        results[metric]=dict(levels=levels,moved=moved,band=band,independent=float(x),
                             actual=values,choices=(large,small))
    return results,charges


def paired_stats(key,views,observed):
    """Integer-scaled averages over display order. Test zero variance before rounding."""
    denominators=[float(t).as_integer_ratio()[1] for v in views for t in v['actual'].flat]
    scale=max(denominators)
    values=[]
    for edges in p.MATCHINGS.values():
        total=0
        for v in views:
            long,short=v['choices']
            y=v['actual']
            for pair in edges:
                for i in pair:
                    for j in pair:
                        arm=p.assign(key,i,j,j,long,short)
                        a,b=float(y[i,p.COLUMNS.index(arm)]).as_integer_ratio()
                        total+=a*(scale//b)
        values.append(F(total,16*scale))
    near(list(map(float,values)),[observed[t] for t in p.MATCHINGS])
    h,x,y=values
    avg=sum(values)/3
    variance=sum((v-avg)**2 for v in values)/3
    separation=h-(x+y)/2
    first=F(2,9)*separation**2
    second=F(1,6)*(x-y)**2
    assert variance==first+second
    if key in ('B','Own','00','Short'):assert variance==0
    return dict(variance=float(variance),source=float(first),other=float(second),
                positive=int(separation>0),negative=int(separation<0),equal=int(separation==0),
                invariant=int(variance==0),width=float(max(values)-min(values)))


def decisions(d,reader):
    current={key:d['scores'][reader+'.'+key]['direction'] for key in p.TERMS}
    out={k:current[k] for k in ('D_E','Page','Rank','D_10-D_01','Interaction')}
    for key,b in (('E','Own'),('E','B'),('10','Short'),('11','Short')):
        gap,left,right=[current[t] for t in ('D_'+key,key+'.H-'+b,key+'.M-'+b)]
        rev='unresolved'
        if gap==left=='positive' and right=='negative':rev='H wins'
        if gap==left=='negative' and right=='positive':rev='M wins'
        out[key+' vs '+b]=rev
    return out


def aggregate(unit,metric):
    material=np.zeros((119,2,48,5))
    summary={}
    for m,s in enumerate(src.MODELS):
        all_levels={};profiles={};sensitivity={}
        independent=[]
        for j,pair in enumerate(unit):
            parts=[v[s][0][metric] for v in pair]
            independent.append(sum(v['independent'] for v in parts)/2)
            material[j,:,24*m:24*(m+1)]=np.stack([v['band'] for v in parts])
            for k in p.FAMILIES:
                levels={t:sum(q['levels'][k][t] for q in parts)/2 for t in p.ORDERS}
                all_levels.setdefault(k,[]).append(levels)
                profiles.setdefault(k,Counter()).update(paired_stats(k,parts,levels))
                for v in parts:sensitivity.setdefault(k,Counter()).update(v['moved'][k])
        summary[s]={'independent_gap':float(np.mean(independent)),'levels':{},'dispersion':{},'opportunity':{}}
        for k in p.FAMILIES:
            a=summary[s]['levels'][k]={t:float(np.mean([v[t] for v in all_levels[k]])) for t in p.ORDERS}
            q=profiles[k]
            assert q['positive']+q['negative']+q['equal']==119 and q['invariant']<=q['equal']
            summary[s]['dispersion'][k]=dict({t:q[t] for t in ('positive','negative','equal','invariant')},
                **{t:q[t]/119 for t in ('variance','source','other','width')},rms=sqrt(q['variance']/119))
            moves=dict(sensitivity[k])
            assert moves['comparisons']==1904
            n=moves['comparisons']
            moves.update(replaced=moves['sites']/(n*384),changed=moves['mask']/n,
                         grade_rate=moves['grade']/n,answer_rate=moves['string']/n)
            gap=a['H']-a['M']
            near(gap,moves['gain']/(2*n))
            assert abs(gap)<=(moves['absolute']/(2*n))+1e-12<=moves['grade_rate']/2+2e-12
            assert moves['grade_rate']<=moves['answer_rate']<=moves['changed']
            summary[s]['opportunity'][k]=moves
    rng=np.random.default_rng(SEED)
    count=np.stack([np.bincount(g,minlength=119) for g in rng.integers(119,size=(10000,119))])
    family=ci.analyze(material.mean(1),np.ones(119),count,NAMES,SEED)
    ci.display_check(family,material[:,:,:,0])
    family['decisions']={m:decisions(family,m) for m in src.MODELS}
    for m in src.MODELS:
        z=summary[m]
        for k,v in p.differences(z['levels']).items():near(v,family['scores'][m+'.'+k]['est'])
        d=p.differences(z['levels'])
        near(z['independent_gap'],(d['D_10']+d['D_01']+d['D_11'])/2)
    return dict(inference=family,readers=summary)


def report(displays,tables,metadata):
    assert len(displays)==238
    units=[]
    fees={m:{k:Counter() for k in p.FAMILIES} for m in src.MODELS}
    for j,g in enumerate(displays):
        assert (g['group'],g['display'],g['gallery'])==(j//2,j%2,j)
        if j%2==0:units.append([])
        rows={}
        for m in src.MODELS:
            rows[m]=view(g,tables[m][j])
            for k,item in rows[m][1].items():fees[m][k].update(item)
        units[-1].append(rows)
    assert len(units)==119 and all(len(v)==2 for v in units)
    for m,cells in fees.items():
        for k,row in cells.items():
            assert row['reads']==952 and row['reader_sites']==952*384
            near(row['generated.M'],(row['generated.M1']+row['generated.M2'])/2)
            for t in ('selector_text','selector_rows','visual','reader_text'):
                if k in ('10','S'):near(row[t],cells['11'][t])
            if k in ('S','11'):near(2*row['selector_text'],cells['Short']['selector_text'])
    return dict(primary=METRICS[0],units=119,displays=238,questions=952,charges=fees,
                metadata=metadata,panels={name:aggregate(units,name) for name in METRICS})


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=src.DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    text=json.dumps(report(*src.read(args.data)),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(text+'\n')
    else:print(text)

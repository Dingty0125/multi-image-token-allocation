"""Fixed gain indicators and complete grade accounting on the new and two earlier layouts."""
import numpy as np
from .history_panel import N,G,WIDTHS,TAGS,BASIC,GRADES,Panel
from .history_primary import evaluate,NAMES

HISTORY={'current':'','initial':'I.','expanded':'II.'}
STEPS=('access_M','shape_M','stored_M','core_weight','stored_C','shape_C','access_C')
COPY=('from_copy_M','copies','to_copy_C')
SCALE=4


def decompose(x):
    """All terms measured in quarter grades, positive in the direction of M minus C."""
    chain=['U1','hideU1','UU1','F1','F0','VV0','hideV0','V0']
    copies=['U1','copyU1','copyV0','V0']
    out=dict(total=4*(x['U1']-x['V0']))
    for labels,names in [(chain,STEPS),(copies,COPY)]:
        z={name:4*(x[a]-x[b]) for name,a,b in zip(names,labels[:-1],labels[1:],strict=True)}
        assert np.array_equal(sum(z.values()),out['total'])
        out.update(z)
    # First letter = origin of common visual K/V. Second = origin of nonvisual K/V.
    for w in '01':
        uu,uv,vu,vv=[x[tag+w] for tag in ('UU','UV','VU','VV')]
        out['history'+w]=4*(uu-vv)
        out['visual'+w]=2*((uu-vu)+(uv-vv))
        out['nonvisual'+w]=2*((uu-uv)+(vu-vv))
        out['interaction'+w]=4*(uu-uv-vu+vv)
        assert np.array_equal(out['visual'+w]+out['nonvisual'+w],out['history'+w])
    for key in ('history','visual','nonvisual','interaction'):
        out[key]=(out[key+'0']+out[key+'1'])//2
    out['diagonal']=4*(x['UU1']-x['VV0'])
    out['weight']=2*((x['UU1']-x['UU0'])+(x['VV1']-x['VV0']))
    out['asymmetry']=out['history1']-out['history0']
    assert np.array_equal(out['diagonal'],out['history']+out['weight'])
    assert np.array_equal(out['history'],out['visual']+out['nonvisual'])
    assert np.array_equal(out['diagonal'],sum(out[k] for k in STEPS[2:5]))
    # These simple effects expose cancellation when both components move together.
    for start in ('U','V'):
        for w in '01':
            key=start+w
            out['masked_minus_compact_'+key]=4*(x['hide'+key]-x[start+key])
            out['masked_original_minus_copy_'+key]=4*(x['hide'+key]-x['hidecopy'+key])
            out['original_minus_copy_'+key]=4*(x[key]-x['copy'+key])
    return out


def count(a):return int(np.count_nonzero(a))


def size(mask):
    m=np.asarray(mask,dtype=bool)
    assert m.shape==(N,)
    return dict(requests=count(m),pairs=count(m.reshape(G,8).any(axis=1)))


def distribution(v,mask):
    assert v.dtype.kind=='i'
    data=v[mask]
    counts=np.unique(data,return_counts=True)
    entries={str(i):int(c) for i,c in zip(*counts,strict=True)}
    total=int(np.sum(data))
    return dict(units=total,points=100*total/(SCALE*N),increases=count(data>0),decreases=count(data<0),
                affected_pairs=size((v!=0)&mask)['pairs'],counts=entries)


def aggregate(vectors,mask):
    out={k:distribution(v,mask) for k,v in vectors.items()}
    def units(key):return out[key]['units']
    assert units('total')==sum(map(units,STEPS))==sum(map(units,COPY))
    assert units('diagonal')==units('weight')+units('history')
    assert units('history')==units('visual')+units('nonvisual')
    return out


def both_widths(panel,grade,opposite):
    x=panel.vector(grade,opposite)
    wide=[decompose({tag:x[k,tag] for tag in TAGS}) for k in WIDTHS]
    low,high=wide
    diff={k:high[k]-q for k,q in low.items()}
    anchors={k:panel.membership(grade,v,opposite) for k,v in HISTORY.items()}
    # Recompute the five exact point estimates without the table of primary coefficients.
    a=anchors['current']
    for i,v in enumerate([-low['to_copy_C']*a['low'],-low['from_copy_M']*a['low'],
                          (diff['total']-diff['copies'])*a['both'],diff['core_weight']*a['both'],
                          diff['history']*a['both']]):
        assert np.array_equal(v,2*evaluate(i,x)),NAMES[i]
    out={}
    for label,membership in anchors.items():
        records={}
        for name,z in membership.items():
            m=z.astype(bool)
            # The same all-request calculation is listed once, since it uses no anchor.
            if name=='all' and label!='current':continue
            table={k:aggregate(values,m) for k,values in zip(('96','384','delta'),[low,high,diff],strict=True)}
            gains={}
            for k in WIDTHS:
                new_levels={tag:count(m&(x[k,tag]>0)) for tag in TAGS}
                gains[str(k)]=new_levels
            records[name]=dict(**size(m),current_successes=gains,current_effects=table)
        out[label]=records
    return out


def changes(p,grade,opposite):
    """Permanence of the original four actions and of the membership itself."""
    masks={t:{k:v.astype(bool) for k,v in p.membership(grade,b,opposite).items()}
           for t,b in HISTORY.items()}
    d={}
    for label,prefix in HISTORY.items():
        m=masks[label]
        widths={}
        for k in WIDTHS:
            x={tag:p.get(grade,k,tag,prefix,opposite) for tag in BASIC}
            widths[str(k)]={name:int(v.sum()) for name,v in x.items()}
        # Always distinguish using old M,C values from just reusing a set of requests.
        old=[4*(p.get(grade,k,'U1',prefix,opposite)-p.get(grade,k,'V0',prefix,opposite)) for k in WIDTHS]
        sets={}
        for a,mm in masks.items():
            entries={}
            for name,mask in mm.items():
                other=mask&m[name]
                entries[name]=dict(**size(mask),shared=size(other),only_anchor=size(mask&~m[name]),
                         only_measured=size(m[name]&~mask),
                         effects={z:distribution(v,mask) for z,v in zip(
                           ('96','384','delta'),[*old,old[1]-old[0]],strict=True)})
            sets[a]=entries
        d[label]=dict(measured_levels=widths,anchors=sets)
    return d

def compare_arms(p,k,tag,base,opposite,prefix='',ref=''):
    """Count grade changes, answer changes and stopping conditions for a fixed ordered comparison."""
    def value(key,t,layout):return p.get(key,k,t,layout,opposite)
    def pair(key):return value(key,tag,prefix),value(key,base,ref)
    def neq(key):return np.not_equal(*pair(key))
    affected=neq('text')
    result={k:count(neq(k)) for k in ('text','amount','cap','length','first','margin')}
    if 'I.' not in (prefix,ref):
        result.update({k:count(neq(k)) for k in ('tie','tokens','gaps')})
        assert result['tokens']>=result['text']
    for g in GRADES:
        a,b=pair(g)
        u,v=(a>b),(a<b)
        ok=(a==1)&(b==1)
        missed=(a==0)&(b==0)
        assert np.all(~(u|v)|affected)
        result[g]=dict(advantage=size(u),disadvantage=size(v),
                       changed_and_both_right=count(affected&ok),
                       changed_and_both_wrong=count(affected&missed),
                       signed=int((a-b).sum()))
        assert result[g]['signed']==count(u)-count(v)
        assert count(affected)==count(u)+count(v)+count(affected&ok)+count(affected&missed)
    return result


def comparisons(p,opposite):
    out={}
    for k in WIDTHS:
        cells={}
        # Include all actions at both weights, with intact versus modified and masking residuals.
        pairs=[('U1','V0'),('V1','U0'),('F1','F0'),('copyU1','copyV0'),('UU1','VV0')]
        pairs.extend((x+'1',x+'0') for x in {t[:-1] for t in TAGS})
        for w in '01':
            pairs.extend((a+w,b+w) for a,b in (
                ('U','V'),('UU','VV'),('hideU','hideV'),('UU','VU'),('UV','VV'),('UU','UV'),('VU','VV')))
            for t in 'UV':
                pairs.extend((a+w,b+w) for a,b in (
                    (t,'copy'+t),(t,'rotate'+t),(t,'alt'+t),(t,'hide'+t),
                    ('hide'+t,t+t),('hide'+t,'hidecopy'+t),(t+t,'F'),('copy'+t,'hidecopy'+t)))
        for u,v in sorted(set(pairs)):
            cells[u+'-'+v]=compare_arms(p,k,u,v,opposite)
        for a,b in (('','I.'),('','II.'),('II.','I.')):
            for u in BASIC:cells[a+u+'-'+b+u]=compare_arms(p,k,u,u,opposite,a,b)
        out[str(k)]=cells
    return out


def levels(p,opposite):
    out={}
    for label,prefix in HISTORY.items():
        for k in WIDTHS:
            for tag in BASIC if prefix else TAGS:
                def val(f):return p.get(f,k,tag,prefix,opposite)
                entry={f:count(val(f)) for f in (*GRADES,'cap','first')}
                if prefix!='I.':entry['tie']=count(val('tie'))
                entry.update(steps=int(val('length').sum()),failed_parse=count(val('amount')==-1),
                             flagged=count(p.flagged(k,tag,prefix,opposite)))
                out[f'{label}.{k}.{tag}']=entry
    return out


def witnesses(x,flag,mask,excluded):
    """Require agreement of two history comparisons, or the five specified tail conditions."""
    events={}
    for k in WIDTHS:
        for w in '01':
            for trial,hit,miss in [
                ('history',['UU','hideU'],['VV','hideV']),
                ('other',['U','rotateU'],['copyU','hideU','F']),
                ('predicted',['V','rotateV'],['copyV','hideV','F'])]:
                left=[(k,name+w) for name in hit]
                right=[(k,name+w) for name in miss]
                clean=~np.logical_or.reduce([excluded]+[flag[t] for t in left+right])
                for label,a,b in [('forward',left,right),('reverse',right,left)]:
                    m=mask&np.logical_and.reduce([x[t]==1 for t in a]+[x[t]==0 for t in b])
                    events[trial,label,k,w]=[m,m&clean]
    def union(pattern):
        assert pattern
        by_quality=list(zip(*pattern,strict=True))
        return {name:size(np.logical_or.reduce(masks))
                for name,masks in zip(('observed','clear'),by_quality,strict=True)}
    reports={}
    for trial in ('history','other','predicted','any_tail','any'):
        types={'any_tail':['other','predicted'],'any':['other','predicted','history']}.get(trial,[trial])
        for orient in ('forward','reverse','either'):
            indexes=[(a,b,k,w) for a,b,k,w in events if a in types and orient in (b,'either')]
            for k in (*WIDTHS,None):
                for w in ('0','1',None):
                    group=[events[ix] for ix in indexes if k in (None,ix[2]) and w in (None,ix[3])]
                    label='.'.join([trial,orient,str(k or 'union'),w if w is not None else 'any'])
                    reports[label]=union(group)
    return reports


def table(p,opposite):
    result=dict(levels=levels(p,opposite),transitions=comparisons(p,opposite))
    for grade in GRADES:
        x=p.vector(grade,opposite)
        flags={key:p.flagged(*key,opposite=opposite) for key in x}
        all_mask=np.ones(N,dtype=bool)
        common=p.membership(grade,opposite=opposite)['both'].astype(bool)
        necessary=np.logical_or.reduce([flags[k,t] for k in WIDTHS for t in ('U0','V1')])
        rows=both_widths(p,grade,opposite)
        earlier=changes(p,grade,opposite)
        for anchor,sets in rows.items():
            for name,item in sets.items():
                for key in ('96','384','delta'):
                    assert item['current_effects'][key]['total']==earlier['current']['anchors'][anchor][name]['effects'][key]
        result[grade]=dict(paths=rows,histories=earlier,
               full=witnesses(x,flags,all_mask,~all_mask),common=witnesses(x,flags,common,necessary))
    return result


def analyze(panel):
    return dict(reader=panel.model,scale=SCALE,requests=N,groups=G,
                predicted=table(panel,False),reversed=table(panel,True))


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reader',choices=['3','7'])
    args=p.parse_args()
    print(json.dumps(analyze(Panel(args.reader)),sort_keys=True,allow_nan=False))

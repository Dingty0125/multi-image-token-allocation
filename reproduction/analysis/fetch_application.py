"""Natural questions following a fixed 3B full scan. All policies use matched joint prompts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from . import document_answers as old,fetch_estimators as estim
from . import document_reuse as doc

FILE='fetch-answers.json.gz'
PANELS=('long','external')
IDS=(396,119)
BROAD=(315,114)
FIELDS=('length','cap','first','tie','reserved','blank')


def checksum(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(root=doc.data.DATA):
    obj=doc.read(root)
    table=doc.data.arrivals.known.pages.link.read(root/FILE)
    return obj,table


def diagnostic(k,targets,pair,winner,count):
    """Classify only for descriptive, post-retrieval breakdowns. No action uses the annotations."""
    labels=[v-int(k=='external') for v in targets]
    if not all(0<=q<count for q in labels):return 'invalid'
    if len(set(labels))>1:return 'conflict'
    return 'winner' if labels[0]==pair[winner] else 'runner' if labels[0] in pair else 'miss'


def panel(obj,table,k):
    rows=[]
    totals=Counter()
    types=Counter()
    counts,g=doc.units(obj,k,False)
    wider,h=doc.units(obj,k,True)
    assert (counts,wider)==(IDS[PANELS.index(k)],BROAD[PANELS.index(k)])
    words={}
    for e,q,j,u in zip(obj[k],table[k],g,h,strict=True):
        assert e['file']==q['file'] and set(q)=={'file','records'}
        m=len(e['pixel'])
        weight=doc.weight(obj,k,e,False)
        for i,(z,s,labels) in enumerate(zip(q['records'],e['scores'],e['targets'],strict=True)):
            assert set(z)=={'format','ordered','winner','words','answers'}
            order=sorted(range(m),key=lambda p:(-s[p],p))
            pair=sorted(order[:2])
            side=pair.index(order[0])
            assert pair==z['ordered'] and side==z['winner']
            a=z['answers']
            assert len(a)==len(estim.ACTIONS)==21 and all(len(grades)==len(labels) for grades in a)
            assert type(z['words']) is int and 1<=z['words']<=512
            assert words.setdefault(e['text'][i],z['words'])==z['words']
            sample=old.credits(a)
            usage=np.asarray([v[0][2:] for v in a],int)
            n,cap,first,tie,reserved,blank=usage.T
            flags=[(cap+first)>0,(cap+tie)>0]
            assert np.all(flags[0]<=flags[1])
            kind=z['format']
            types[kind]+=1
            stratum=diagnostic(k,labels,pair,side,m)
            allowed=old.select(k,e,kind,i,obj)
            tags={'later' if side else 'earlier',stratum}
            flags_by_action=np.stack(flags)
            totals.update(inputs=1,labels=len(labels),calls=21,graded=len(labels)*21,
                          generated=int(n.sum()),last=int(((n==32)&(cap==0)).sum()),text=21*(z['words']+23),
                          visuals=21*384,preview=192*m,preview_text=m*(39+e['length'][i]),
                          first_or_cap=int(flags[0].sum()),tie_or_cap=int(flags[1].sum()))
            totals.update({field:int(x.sum()) for field,x in zip(FIELDS[1:],usage.T[1:],strict=True)})
            rows.append(dict(data=sample,weight=weight,unit=j,broad=u,flags=flags_by_action,usage=usage,
                             tags=tags,allowed=allowed,words=z['words'],slots=m,question=e['length'][i]))
    want={'MP':1918} if k=='long' else dict(Int=123,Float=92,Str=178,List=75,NoneType=7)
    assert types==want and totals['inputs']==len(rows)==sum(want.values())
    return rows,dict(totals,formats=dict(types))


def arrays(rows,metric=0):
    return np.stack([r['data'][:,metric] for r in rows]),[r['weight'] for r in rows]


def stress(rows):
    s,w=arrays(rows)
    out={}
    for j,key in enumerate(old.TAGS):
        flags=np.stack([r['flags'][j] for r in rows])
        out[key]=dict(calls=int(flags.sum()),inputs=int(flags.any(axis=1).sum()),
                      actions=flags.sum(axis=0).tolist(),limits=estim.stability(s,flags,w))
    return out


def account(rows):
    """Visual and text input, step counts and logical feature payload. These are not wall-time gains."""
    total=sum(r['weight'] for r in rows)
    wt=[float(r['weight']/total) for r in rows]
    def mean(key):return sum(v*r[key] for v,r in zip(wt,rows,strict=True))
    billing={}
    amounts=np.einsum('i,ijk->jk',np.asarray(wt),np.stack([z['usage'] for z in rows]))
    for i,name in enumerate(estim.ACTIONS):
        billing[name]=dict(zip(FIELDS,amounts[i].tolist(),strict=True))
    reader_text=23+mean('words')
    scan_text=float(sum(v*r['slots']*(39+r['question']) for v,r in zip(wt,rows,strict=True)))
    resident={str(j):j*4096 for j in (192,336,384)}
    per_page=resident['336']-resident['192']
    assert per_page==589824
    return dict(slots=mean('slots'),before=192*mean('slots'),reader=384,
                preview_text=scan_text,reader_text=reader_text,total_visual=192*mean('slots')+384,
                total_input=scan_text+reader_text+384+192*mean('slots'),
                bytes_per_page=resident,extra_per_request=dict(B=0,M=0,X14=0,O=per_page,Hard16=192*4096),
                X14_uint16=288,billing=billing)


def describe(rows,what):
    selection=[r for r in rows if what in r['allowed'] or what in r['tags']]
    if not selection:return dict(inputs=0)
    s,w=arrays(selection)
    return dict(inputs=len(selection),mass=float(sum(w)/sum(r['weight'] for r in rows)),
                grades=estim.summary(s,w,changes=False))


def summarize(rows,k):
    variants={}
    for i,name in enumerate(old.METRICS):
        variants[name]=estim.summary(*arrays(rows,i),changes=(i==0))
    for name,stats in variants.items():
        assert abs(stats['U_gain']+stats['X_gain']+stats['L']-stats['G'])<2e-13
        assert abs(stats['primary']['O-Z']-stats['L']+stats['reverse'])<2e-13
        assert abs(sum(stats['recovery']['gain'].values())-stats['G'])<2e-13
        assert stats['L']<=stats['LW']<=stats['L5']<=stats['G']
    exclusions=('drop_repeated',) if k=='long' else old.EXTERNAL
    diagnostics=('earlier','later','winner','runner','miss','conflict','invalid')
    groups={name:describe(rows,name) for name in (*exclusions,*diagnostics)}
    assert sum(groups[t]['inputs'] for t in diagnostics[2:])==len(rows)
    assert groups['earlier']['inputs']==(923 if k=='long' else 228)
    return dict(scores=variants,stress=stress(rows),groups=groups,cost=account(rows))


def joint(bank,wide=False):
    ids=BROAD if wide else IDS
    field='broad' if wide else 'unit'
    args=[(*arrays(bank[k]),[r[field] for r in bank[k]],n) for k,n in zip(PANELS,ids,strict=True)]
    family=estim.family(*args)
    assert tuple(family['groups'])==ids
    return family


def examine(obj,table):
    doc.validate(obj)
    assert set(table)=={'physical','actions',*PANELS} and table['physical']==checksum(obj)
    assert tuple(table['actions'])==estim.ACTIONS and tuple(old.METRICS)==('ANLS','exact','literal','exact_literal')
    reports={}
    bank={}
    for k in PANELS:
        bank[k],counts=panel(obj,table,k)
        reports[k]=dict(counts=counts,**summarize(bank[k],k))
    primary=joint(bank)
    wider=joint(bank,True)
    assert primary['active']==[341,119]
    for family in (primary,wider):
        for key,res in family['interval'].items():
            k,term=key.split('.')
            assert abs(reports[k]['scores']['ANLS']['primary'][term]-res['value'])<2e-13
    return dict(panels=reports,primary=primary,wider=wider)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=argparse.FileType('x'))
    a=parser.parse_args()
    out=examine(*read())
    data=json.dumps(out,allow_nan=False,indent=2)
    if a.output:a.output.write(data+'\n')
    else:print(data)

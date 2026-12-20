"""Reconstruct display-level grades and both preview choices without any question text."""
import argparse,json,math
from collections import Counter,defaultdict
from pathlib import Path
from . import balanced_inputs as known

DATA=known.DATA
READERS=known.MODELS
ROUTES={'window':'aoweval3','triple':'aoteval3','double':'aodeval3'}
OUTPUTS={'window':'arweval','triple':'arteval'}
EXPECTED={'double':(173,184,831,834,166,813,160),
          'triple':(80,80,344,346,70,334,70),
          'window':(119,238,952,952,238,952,119)}
SIZE3={1:10,2:11,3:12,4:15,5:11,6:6,7:6,8:3,9:3,10:1,11:2}
COLLISION=27
digest=known.pages.link.digest


def folder(root,key):
    assert key in set(ROUTES.values())|{v+m for v in OUTPUTS.values() for m in READERS}
    return root/'arrival'/(key+'.json.gz')


def chosen(scores,m):
    assert len(scores)==m and all(math.isfinite(y) and y<=0 for y in scores)
    return scores.index(max(scores))


def actions(panel,n):
    if panel=='double':return set(known.labels(n))
    m=3 if panel=='triple' else 2
    names={s+str(j) for s in ('one','ratio') for j in range(m)}
    widths={384,576,768}
    if m==3:
        q,r=divmod(128,n)
        widths|={480,384+3*q,384+3*(q+int(r!=0))}
    return names|{'dense'}|{'b'+str(k) for k in widths}


def selectors(obj,panel):
    assert obj['version']==1 and obj['key']==ROUTES[panel] and obj['panel']==panel
    assert set(obj)=={'key','version','panel','order','views','diagnostics'}
    assert len(obj['order'])==64
    m=3 if panel=='triple' else 2
    nsets,ndisplays,ninputs,nrows,neligible,main,active=EXPECTED[panel]
    views=obj['views']
    assert len(views)==ndisplays
    assert [x['gallery'] for x in views]==list(range(ndisplays))
    masses=defaultdict(float)
    sizes=Counter()
    in_group=Counter()
    included=set()
    rows=0
    texts=None
    for g in views:
        assert set(g)=={'group','gallery','display','mass','outside','outside_text','outside_scores',
                        'collision','questions'}
        j=g['group']
        assert type(j) is int and 0<=j<nsets
        n=len(g['questions'])
        assert n>=1 and 0<g['mass']<=1
        masses[j]+=g['mass']
        sizes[n]+=1
        in_group[j]+=n
        if n>1:included.add(j)
        scores=g['outside_scores']
        assert g['outside']==[chosen(z,m) for z in scores]
        assert len(g['outside_text'])==len(scores)==(0 if panel=='window' else 32)
        if texts is None:texts=g['outside_text']
        assert texts==g['outside_text'] and all(type(v) is int and v>0 and v%m==0 for v in texts)
        if panel=='window':
            assert g['collision'] is None and n==4
            assert g['display'] in (0,1) and j*2+g['display']==g['gallery']
        else:
            assert g['display']==0 and g['collision']==COLLISION
        for idx,q in enumerate(g['questions']):
            assert set(q)=={'targets','small','large','selector_text','scores'}
            assert set(q['scores'])=={'small','large'}
            for kind,y in q['scores'].items():
                assert type(q[kind]) is int and q[kind]==chosen(y,m)
            dest=q['targets']
            assert dest and all(type(v) is int and 0<=v<m for v in dest)
            if panel=='window':assert dest==[idx//2^g['display']]
            rows+=len(dest)
            k=q['selector_text']
            assert type(k) is int and k>0 and k%m==0
    assert len(masses)==nsets and len(included)==active
    assert all(abs(x-1.)<1.e-12 for x in masses.values())
    assert rows==nrows and sum(in_group.values())==ninputs
    assert sum(v for k,v in sizes.items() if k>=2)==neligible and ninputs-sizes[1]==main
    if panel=='triple':assert sizes==SIZE3
    if panel=='double':assert sizes==known.SIZES
    for g in views:
        assert abs(g['mass']-len(g['questions'])/in_group[g['group']])<1e-12
    if panel=='window':
        for left,right in zip(views[::2],views[1::2],strict=True):
            for q,p in zip(left['questions'],right['questions'],strict=True):
                assert q['selector_text']==p['selector_text']
                for tag in ('small','large'):assert q['scores'][tag]==p['scores'][tag][::-1]
    return views


def check_read(r,targets,n,panel):
    assert set(r)=={'reader_text','calls'} and type(r['reader_text']) is int and r['reader_text']>0
    assert set(r['calls'])==actions(panel,n)
    for seq in r['calls'].values():
        assert len(seq)==len(targets)
        for v in seq:
            known.graded(v)
            assert seq[0][2:]==v[2:]


def single_reader(obj,panel,m,source):
    assert obj['key']==OUTPUTS[panel]+m and obj['version']==1 and obj['panel']==panel and obj['model']==m
    assert set(obj)=={'key','panel','model','version','columns','selector','order','rows','diagnostics'}
    assert obj['columns']==list(known.CALL) and obj['selector']==digest(source) and obj['order']==source['order']
    views=selectors(source,panel)
    raw=Counter()
    expanded=Counter()
    profiles=defaultdict(Counter)
    for g,table in zip(views,obj['rows'],strict=True):
        for q,r in zip(g['questions'],table,strict=True):
            check_read(r,q['targets'],len(table),panel)
            for arm,seq in r['calls'].items():
                event=known.diagnostic(seq[0])
                raw.update(event)
                profiles[arm].update(event)
                for v in seq:
                    expanded.update(grades=1,half=int(v[0]==.5),reserved_change=int(v[1]!=v[0]))
    assert raw['calls']==dict(window=7616,triple=4264)[panel]
    assert raw['calls']<=expanded['grades']
    assert profiles['dense']['calls']==EXPECTED[panel][2]
    return dict(physical=dict(raw),references=dict(expanded),by_action={k:dict(v) for k,v in profiles.items()},
                diagnostics=obj['diagnostics'])


def matching(groups):
    buckets=defaultdict(dict)
    for i,r in enumerate(groups):
        buckets[r['gallery']].setdefault(r['input'],[]).append(i)
    return {k:list(v.values()) for k,v in buckets.items()}


def double_readers(root,views):
    original,archive,cost=known.read(root)
    matched=matching(original['rows'])
    for g in views:
        groups=matched[g['gallery']]
        for q,ids in zip(g['questions'],groups,strict=True):
            assert q['targets']==[original['rows'][i]['target'] for i in ids]
            for i in ids:
                p=original['rows'][i]
                assert q['selector_text']==cost[i] and p['group']==g['group'] and p['gallery']==g['gallery']
                assert (q['small'],q['large'])==(p['small'],p['large'])
            readers=q['readers']={}
            for m in READERS:
                rows=[archive[m]['rows'][i] for i in ids]
                fields=actions('double',len(groups))
                record=dict(reader_text=rows[0]['reader_text'],calls={k:[v['calls'][k] for v in rows] for k in sorted(fields)})
                check_read(record,q['targets'],len(groups),'double')
                readers[m]=record


def read(panel,root=DATA):
    if not __debug__:raise RuntimeError('enable assertions')
    assert panel in ROUTES
    fetch=lambda k:known.pages.link.read(folder(root,k))
    source=fetch(ROUTES[panel])
    views=selectors(source,panel)
    meta={'selector':source['diagnostics']}
    if panel=='double':
        double_readers(root,views)
    else:
        codes={m:fetch(OUTPUTS[panel]+m) for m in READERS}
        for m,v in codes.items():meta[m]=single_reader(v,panel,m,source)
        for j,g in enumerate(views):
            for k,q in enumerate(g['questions']):
                q['readers']={m:y['rows'][j][k] for m,y in codes.items()}
    return views,meta


def report(panel,root=DATA):
    from .arrival_stats import report as analyze
    views,meta=read(panel,root)
    result=analyze(panel,views)
    assert 'verified' not in result
    result['verified']=meta
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=tuple(ROUTES))
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    output=json.dumps(report(args.panel,args.data),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(output+'\n')
    else:print(output)

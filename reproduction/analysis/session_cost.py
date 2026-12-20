"""Descriptive distributions on held-out timing documents. Resizing and file access are excluded."""
import gzip,json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean,median

METHODS=('Shared','Balanced','Short','Cached','Wide','NewShort','Reserve')
MENUS=('ratio','one')
FOLDER=Path(__file__).resolve().parents[1]/'data'
STEPS=('vision','select1','pack1','read1','decode1','select2','pack2','read2','decode2')
SESSIONS='ctdev3.json.gz'


def folder(root):
    return root/'arrival'/SESSIONS


def order(i,m,reverse,rep):
    k=(i+3*reverse+5*MENUS.index(m))%7
    return tuple(METHODS[(k+(6-j if rep else j))%7] for j in range(7))


def schedule(i):
    for rep in (0,1):
        for reverse in (0,1):
            for m in (MENUS[::-1] if (i+rep+reverse)%2 else MENUS):
                for k in order(i,m,reverse,rep):yield rep,reverse,m,k


def price(key,flip):
    assert not flip or key=='Reserve'
    return 1152 if key in METHODS[:3] else 576 if key=='Reserve' and not flip else 768


def check_row(t):
    assert set(t)=={'method','menu','rep','order','visual','selector_text','reader_text','retained',
                    'ns','base','peak','live','end','fallback','total'}
    a=t['method']
    assert a in METHODS and t['menu'] in MENUS
    assert type(t['fallback']) is bool
    assert t['visual']==price(a,t['fallback'])
    assert set(t['ns'])==set(STEPS) and all(type(x) is int and x>0 for x in t['ns'].values())
    assert t['total']==sum(t['ns'].values())
    assert t['peak']>=max(t['base'],t['end'],t['live']) and t['base']>0
    assert type(t['selector_text']) is int and t['selector_text']%2==0
    assert (t['selector_text']==0)==(a in ('Balanced','Wide'))
    assert type(t['reader_text']) is int and t['reader_text']>18
    s=t['retained']
    assert set(s)=={'reader','scorer','logits','features','positions'}
    assert all(type(x) is int and x>=0 for x in s.values())
    reader=a in ('Cached','Wide','Reserve')
    scorer=a in ('NewShort','Reserve')
    assert s['reader']==(36864*((768 if a=='Wide' else 384)+18) if reader else 0)
    assert s['scorer']==(2*(96+39)*36864 if scorer else 0)
    assert (s['logits']>0)==scorer and (s['features']>0)==(a not in ('Cached','Wide'))
    assert s['positions']==24*(int(reader)+2*int(scorer))
    assert t['live']-t['base']>=sum(s.values())


def process(record,n=21):
    assert len(record)==n
    position=Counter()
    totals=Counter()
    for i,rows in enumerate(record):
        assert len(rows)==56
        flips=set();entries={}
        for j,(r,ref) in enumerate(zip(rows,schedule(i),strict=True)):
            assert (r['rep'],r['order'],r['menu'],r['method'])==ref
            check_row(r)
            position[r['method'],j%7]+=1
            totals[r['method']]+=1
            if r['method']=='Reserve':flips.add(r['fallback'])
            entries[ref]=r
        assert len(flips)==1
        for rep,rev,menu,name in schedule(i):
            col=lambda m:entries[rep,rev,menu,m]
            r=col(name)
            assert r['reader_text']==col('Balanced')['reader_text']-18*int(
                name in ('Cached','Wide') or (name=='Reserve' and not r['fallback']))
            if name in ('NewShort','Reserve'):assert r['selector_text']==col('Short')['selector_text']-78
            if name=='Shared':assert r['selector_text']==col('Cached')['selector_text']
    if n==21:assert len(position)==49 and set(position.values())=={24}
    return dict(totals)


def fields(x):
    MB=1.e6
    a=x['method']
    header=156 if a=='Short' else 0 if a in ('Balanced','Wide') else 78
    unused=0 if not header else 2 if a in ('Shared','Cached') else 4
    assert x['selector_text']>=header+unused
    return dict(ms=x['total']/1.e6,visual=x['visual'],selector_text=x['selector_text'],
                selector_header=header,conditional=x['selector_text']-header,unused_last_logits=unused,
                reader_text=x['reader_text'],retained_MB=sum(x['retained'].values())/MB,
                baseline_MB=x['base']/MB,between_MB=(x['live']-x['base'])/MB,
                peak_MB=(x['peak']-x['base'])/MB,
                **{k+'_MB':v/MB for k,v in x['retained'].items()},
                **{k+'_ms':v/1.e6 for k,v in x['ns'].items()})


def describe(x):
    assert len(x)==21
    v=sorted(x)
    return dict(mean=mean(v),median=median(v),minimum=v[0],q1=v[5],q3=v[15],maximum=v[-1])


def report(obj):
    assert set(obj)=={'version','rows','key'} and obj['version']==1 and obj['key']=='ctdev3'
    assert process(obj['rows'])=={name:168 for name in METHODS}
    out={}
    for menu in MENUS:
        levels={}
        docs={}
        for name in METHODS:
            data=[]
            for rows in obj['rows']:
                v=[fields(x) for x in rows if x['method']==name and x['menu']==menu]
                assert len(v)==4
                data.append({k:mean(q[k] for q in v) for k in v[0]})
            columns={k:[row[k] for row in data] for k in data[0]}
            docs[name]=columns
            levels[name]={k:describe(v) for k,v in columns.items()}
        changes={}
        for a,b in [('Shared','Balanced'),('Shared','Short'),('Cached','Shared'),
                    ('Cached','Wide'),('Cached','NewShort'),('Reserve','Cached'),('Reserve','NewShort')]:
            changes[a+'-'+b]={}
            for k in ('ms','retained_MB','between_MB','peak_MB'):
                values=[x-y for x,y in zip(docs[a][k],docs[b][k],strict=True)]
                changes[a+'-'+b][k]=dict(**describe(values),positive=sum(x>0 for x in values),
                                          negative=sum(x<0 for x in values),units=values)
        out[menu]=dict(levels=levels,paired=changes)
    return dict(documents=21,sessions=1176,decode=4,
                fallback_documents=sum(any(x['fallback'] for x in row) for row in obj['rows']),menus=out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=FOLDER)
    with gzip.open(folder(p.parse_args().data),'rt') as src:
        print(json.dumps(report(json.load(src)),allow_nan=False))


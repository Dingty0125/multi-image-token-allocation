"""Replay per-page cache trials from signed manifests and produce anonymous credits."""
from argparse import ArgumentParser
from collections import Counter
from math import fsum,isfinite
from pathlib import Path
import os
from analysis import bank_inputs as bi
from .score import read,digest,item,store_grade,plan,checked,check_modules
from .balanced_compare import mark
from . import arrival_layout as layout,arrival_selector as sel,sessions
from .geometric import check_sha
import bank_design as d

KEYS=('bksm3','bkeval3')
NAMES=bi.ACTIONS


def setup(work,key):
    assert key in KEYS and __debug__
    check_modules()
    for task in plan([key]):checked(task,work)
    spec=read(work/key/'spec.json')
    dev=spec['smoke']
    assert spec['index']==digest(work/'mp_data/index.json')
    data=read(work/'mp_data/index.json')['rows']
    refs={t['qid']:t for t in data}
    assert len(refs)==len(data)==5187
    units,timing=d.parts(data,dev)
    if not spec['sessions']:timing=[]
    assert spec['order']==d.digest(units) and spec['timing']==d.digest(timing)
    assert spec['order']==('fb765f3734d642278ff47d8d6971d94c254f5524e6c22dbf5c82f1dab1645bd2' if dev else bi.ORDER)
    assert len(timing)*8==spec['sessions']
    files={}
    for p in d.paths(dev):
        other=read(work/p/'spec.json')
        for k in ('index','versions','revisions','model','smoke','split'):assert spec[k]==other[k]
        for name,hash_ in other['sources'].items():assert files.setdefault(name,hash_)==hash_
    assert files.items()<=spec['sources'].items() and set(spec['sources'])==set(files)|set(d.FILES)
    assert spec['eos']==read(work/spec['source']/'spec.json')['eos']
    return spec,refs,units,timing


def timed(t,g,i):
    assert t['order']==d.digest(g) and t['warm']==(i==0)
    assert len(t['rows'])==8 and t['seconds']>0
    assert list(bi.order(i))==d.agenda(i)
    reduced=[]
    seen={}
    for r,(rev,rep,k) in zip(t['rows'],d.agenda(i),strict=True):
        assert (r['rev'],r['rep'],r['key'])==(rev,rep,k)
        assert r['method']==('A' if k=='A' else 'Wide')
        assert r['retained']==bi.payload(k) and r['visual']==768
        x,y=r['first'],r['second']
        assert x['visual']==768 and y['visual']==0
        for j,h in enumerate((x,y)):
            which=rev^j
            assert len(h['tokens'])==4 and all(type(u) is int and u>=0 for u in h['tokens'])
            expected=h['text']-((32 if k=='A' else 18) if not j else 0)
            assert expected>0 and seen.setdefault(('text',which),expected)==expected
            if k=='A':
                assert h['choice']==bi.src.chosen(h['score'],2)
                assert 46<h['words']<=1070 and not h['words']%2
            else:
                assert h['choice'] is h['score'] is None and h['reader']==768 and h['words']==h['probe']==0
                assert h['reuse']==bool(j)
            signature=(h['tokens'],h['score'],h['choice'],h['words'])
            assert seen.setdefault((k,which),signature)==signature
        reduced.append(dict(**{a:r[a] for a in ('rev','rep','key','ns','total','base','peak','live','end')},
                            reader=x['text']+y['text'],score=x['words']+y['words'],payload=r['retained']))
    assert t['seconds']>=sum(a['total'] for a in reduced)/1e9
    return reduced


def score_pair(r,dev):
    v,w=r['split'],r['full']
    for a in (v,w):sessions.trial_split(a,r['words'],False)
    assert w['visual']==768 and w['aligned'] and w['prefix']==39 and w['extra_text']==2*(39+r['words'])
    assert r['drift']==dict(diff=max(abs(x-y) for a,b in zip(v['logp'],w['logp'],strict=True)
                                    for x,y in zip(a,b,strict=True)),
                            mean=max(abs(x-y) for x,y in zip(v['scores'],w['scores'],strict=True)),
                            changed=v['rank']!=w['rank'])
    if dev:probes(r['checks'],v)
    else:assert 'checks' not in r


def probes(values,signal):
    assert len(values)==2
    for row,logs in zip(values,signal['logp'],strict=True):
        sessions.check_probe(row)
        assert len(row['unbroken'])==len(logs)==signal['steps']
        assert all(isfinite(v) and v<1.e-4 for v in row['unbroken'])
        assert abs(row['max_diff']-max(abs(a-b) for a,b in zip(row['unbroken'],logs,strict=True)))<1.e-6


def development(r,eos):
    checks={}
    for k in NAMES:
        c=r['controls'][k]
        unsplit=layout.bp.trace(c['full'],eos)
        old=r['answers'][k]
        assert .99<c['cos']<=1.00001 and c['maximum']>=0
        assert c['same']==(old==unsplit) and c['same_ids']==(old['tokens']==unsplit['tokens'])
        assert c['top1']==(old['tokens'][0]==unsplit['tokens'][0])
        checks[k]={a:b for a,b in c.items() if a!='full'}
    return dict(pairs=checks,probes=r['checks'],drift=r['drift'],split=r['split']['scores'],
                unbroken=r['full']['scores'])


def positions(r,out,old,dev):
    assert r['shapes']['wide']==old['shapes']['b768']
    for k in ('user_sha','input_sha','ids_sha','question_sha'):assert r[k]==old[k]
    assert r['pack']=={k:v for k,v in old['pack'].items() if k!='ids'}
    common={k:r[k] for k in ('pack','user_count')}
    reader=layout.positions(dict(**common,answers={'w':None},shapes={'w':r['shapes']['wide']}),
                            None,2,False,{'w':out['mask']})
    for j,k in enumerate(NAMES[:2]):
        h=r['shapes'][k]
        for a in ('ids','features','input_sha'):check_sha(h[a])
        assert h['pack']['text_sha']==r['shapes']['first']['pack']['text_sha']
        prop={u:h[u] for u in ('cut','prefix','pos','seq')}
        sample=dict(pack=h['pack'],user_count=r['user_count'],answers={'p':None},shapes={'p':prop})
        assert reader==2+layout.positions(sample,None,1,False,{'p':out['local'][j]})
        assert reader==23+r['user_count']
        sessions.audit_payload(out['prefixes'][j],400,1,h['prefix'])
    if len(out['prefixes'])==3:sessions.audit_payload(out['prefixes'][2],786,1,r['shapes']['wide']['prefix'])
    if dev:
        assert r['answers']['wide']==old['answers']['b768']
        assert r['controls']['wide']==old['controls']['split']['b768']
    return reader


def verify_reversal(a,b):
    assert a['prefixes'][:2]==b['prefixes'][:2][::-1] and a['local']==b['local'][::-1]
    for k in ('visual','weights','vision'):assert a['metadata'][k]==b['metadata'][k][::-1]
    for x,y in zip(a['records'],b['records'],strict=True):
        for k in ('words','question_sha','encoded','ids_sha','user_sha','raw'):assert x[k]==y[k]
        for k in ('split','full'):
            for field in ('scores','logp'):assert x[k][field]==y[k][field][::-1]
        for k in ('answers','shapes'):
            for j in (0,1):assert x[k][NAMES[j]]==y[k][NAMES[1-j]]


def validate_gallery(out,g,prior,selector,dev):
    groups=sel.requests(g,out)
    sel.headers(out['records'],groups)
    meta=out['metadata']
    ranks=layout.ranks(meta,2,False,dev)
    masks,local,wide=d.select(meta['weights'])
    assert wide==out['mask']==prior['mask']['b768']
    assert local==out['local'] and masks==[sorted(v[:384]) for v in ranks]
    assert (meta==prior['metadata'] if selector is None else meta==selector['metadata'])
    if selector is not None:
        assert selector['aliases']==out['aliases']==prior['aliases']
        assert prior['visual']==meta['visual']
    if dev:
        probes0=out['probes']
        assert probes0['vision']==meta and out['prefixes'][2]==prior['prefixes']['b768']
        signal=probes0['one']
        sessions.trial_split(signal,1,False)
        probes(signal['checks'],signal)
    else:assert not out['probes']
    return groups


def gate(z):
    assert z['key']=='bksm3' and z['groups']==1 and z['calls']==24 and len(z['controls'])==8
    assert z['profile']['sessions']==8 and z['profile']['documents']==1
    assert z['projection']['no_clock']>0 and z['projection']['with_clock']>z['projection']['no_clock']
    assert all(a['cos']>.99 for r in z['controls'] for a in r['pairs'].values())


def generate(work,key,root,verify=None):
    spec,refs,units,timing=setup(work,key)
    dev=spec['smoke']
    if not dev:
        _,z=generate(work,'bksm3',root)
        gate(z)
        views,prior,original=bi.sources(root)
    # Anonymous double components are indexed lexically. File and gallery order remain physical.
    ids=sorted(t['key'] for t in units if t['panel']=='double')
    assert len(set(ids))==len(ids)==(0 if dev else 173)
    double_id={key:i for i,key in enumerate(ids)}
    output={k:[] for k in bi.PANELS}
    counters=Counter()
    controls=[]
    shifts=[]
    profile=[]
    seconds=0.
    measured=0.
    for i,t in enumerate(units):
        b=read(item(work,key,i))
        assert b['order']==d.digest(t)
        for k in ('doc','panel','key'):assert b[k]==t[k]
        assert b['seconds']>0
        seconds+=b['seconds']
        if i<len(timing):
            profile.append(timed(b['profile'],timing[i],i))
        else:assert b['profile'] is None
        panel=t['panel']
        both=panel=='window'
        if both:verify_reversal(*b['galleries'])
        names=d.paths(dev)[:1] if both else d.paths(dev)[1:]
        paths={k:item(work,k,t['doc']) for k in names}
        assert b['parents']=={k:digest(f) for k,f in paths.items()}
        suppliers=[read(f) for f in paths.values()]
        assert all(a['key']==t['key'] for a in suppliers)
        choices=[None]*2 if both else suppliers[1]['galleries']
        for out,g,old,sel0 in zip(b['galleries'],t['galleries'],suppliers[0]['galleries'],choices,strict=True):
            groups=validate_gallery(out,g,old,sel0,dev)
            measured+=out['measured']
            assert 0<out['measured']<b['seconds']
            keys=NAMES if dev or not both else NAMES[:2]
            assert len(out['prefixes'])==len(keys)
            display=[]
            if not dev:linked=views[panel][len(output[panel])]
            for j,(r,p,matches) in enumerate(zip(out['records'],old['records'],groups,strict=True)):
                reader=positions(r,out,p,dev)
                assert set(keys)==set(r['answers'])
                score_pair(r,dev)
                shifts.append(r['drift'])
                if dev:controls.append(development(r,spec['eos']))
                else:
                    assert not r['controls']
                    assert linked['group']==(t['doc'] if both else double_id[t['key']])
                    src=p if both else sel0['target'][j]
                    for field in ('question_sha','encoded','words','raw'):assert r[field]==src[field]
                    q=linked['questions'][j]
                    assert q['selector_text']==2*(r['words']+39)
                    assert q['targets']==[g['pages'].index(y['pages'][0]) if both else refs[y['qid']]['page']
                                          for y in matches]
                    assert q['scores']['large']==(p['scores']['large'] if both else src['large'])['scores']
                grades={}
                for k in keys:
                    a=layout.bp.trace(r['answers'][k],spec['eos'])
                    counters.update(calls=1,generated=a['generated'],caps=int(a['capped']))
                    if not dev:
                        grades[k]=[mark(a,refs[y['qid']]['labels'],verify) for y in matches]
                        counters['credits']+=len(matches)
                if not dev:
                    change=None
                    if not both:
                        a,before=r['answers']['wide'],p['answers']['b768']
                        change=[int(a['tokens'][0]!=before['tokens'][0]),int(a['tokens']!=before['tokens']),
                                int(a['pred']!=before['pred'])]
                    display.append(dict(calls=grades,scores=r['split']['scores'],full=r['full']['scores'],
                                        text=reader,wide_change=change))
            output[panel].append(display)
    assert counters['calls']==spec['calls'] and len(shifts)==spec['inputs']
    z=dict(key=key,seconds=seconds,measured=measured,calls=counters['calls'],groups=len(units),
           inputs=spec['inputs'],counters=dict(counters),controls=controls,
           flips=sum(r['changed'] for r in shifts),max_shift=max(r['diff'] for r in shifts),
           profile=bi.profile(profile,dev))
    if dev:
        block=read(item(work,key,0))['profile']['seconds']
        z['projection']=dict(no_clock=1.2*measured/8*1783,
                             with_clock=1.2*(measured/8*1783+block*21))
        gate(z)
        return None,z
    assert counters['credits']==4406
    obj=dict(key=key,version=1,order=spec['order'],new=list(bi.src.known.CALL),rows=output,profile=profile,
             links=[bi.src.digest(z) for z in (views,prior,list(original.values()))])
    v=bi.validate(obj,views,prior,original)
    assert sum(v[k]['flip'] for k in bi.PANELS)==z['flips']
    z['counts']={k:v[k] for k in bi.PANELS}
    return obj,z


def save(root,obj):
    path=bi.folder(root)
    store_grade(obj,path)
    assert bi.s.read_file(path)==obj
    return path


if __name__=='__main__':
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    p.add_argument('key',choices=KEYS)
    a=p.parse_args()
    obj,z=generate(a.work,a.key,a.work/'graded')
    print(z)
    if obj is not None:print(save(a.work/'graded',obj))

"""Admit only a complete, time-bounded and geometrically verified two-page readout."""
from collections import Counter
from math import isfinite
from pathlib import Path
import json
from . import fetch_reference as ref,fetch_geometry as geo
from .fetch import fetch_design as d
from .inputs import MODULES
from .score import read,item,digest

FOLDER=Path(__file__).resolve().parent/'fetch'
LOCAL=('fetch_design','fetch_inventory','fetch_reader','fetch_run')
SHARED=('tail_design','tail_reader','neighbor_reader','operand_diagnostic')
KEY={'dev':'listsm3','panel':'listeval3'}
FAILED_SECONDS=14
EARLIER_WARM='91a14bbc34e3c2bf4e75c48446d623080db0b5b4ce2aa0c6ce161d91016d64d6'
CPU_CHECK='COLLECTOR_OK tuple_rejected orders=2 sides=2 list_ids grids images ordinary'
CHECKS=('warm','repeat0','repeat1','repeat2','ordinary','independent','prefix','suffix','single','math','unforced')


def sources():
    return {**{k:digest(FOLDER/(k+'.py')) for k in LOCAL},
            **{k:MODULES['programs/'+k+'.py'] for k in SHARED}}


def specification(root,mode):
    prev=d.PARENT[mode]
    file=root/prev/'spec.json'
    base=read(file)
    src=base['sources'].copy()
    for name,h in sources().items():
        assert name+'.py' not in src
        src[name+'.py']=h
    design=dict(levels=[0,1,2,4,8,12,14,15,16],actions=d.NAMES,rows=['U','V','X','Hard'],
                limit=32,eos=geo.EOS,slots=2,grid=[32,24],keep=384,scan=192)
    z={k:base[k] for k in ('model','versions','extras','pymupdf','revisions','index','inventory','inputs','blocks','order')}
    z.update(sources=src,mode=mode,treatment='fetch',parents={prev:digest(file)},design=design)
    assert z['model']=='3b' and z['order']==['external','long'] and z['blocks']==d.TOTAL[mode][0]
    actual=root/KEY[mode]/'spec.json'
    assert read(actual)==z
    return digest(actual)


def numeric(f):
    assert type(f) is float and isfinite(f) and f>0
    return f


def duration(start,end):
    assert type(start) is type(end) is int and 0<start<end
    return (end-start+10**9-1)//10**9


def chronology(log,mode,spec,allow):
    lines=log.read_text().splitlines()
    assert 'Traceback' not in '\n'.join(lines)
    assert sum(x.startswith('ACTIVE_START') for x in lines)==sum(x.startswith('ACTIVE_STOP') for x in lines)==1
    first,start=lines[0].split()
    last,end,status=lines[-1].split()
    assert (first,last,status)==('ACTIVE_START','ACTIVE_STOP','0')
    start,end=int(start),int(end)
    charged=duration(start,end)
    assert charged<=allow
    events=[json.loads(s) for s in lines if s.startswith('{')]
    assert events[0]==dict(event='setup',mode=mode,spec=spec)
    model=events[1]
    assert model['event']=='model' and 0<model['peak']<23000000000
    previous=numeric(model['setup'])+numeric(model['load'])
    peak=model['peak']
    for z in events[2:]:
        assert z['event'] in ('check','saved','COMPLETE') and previous<numeric(z['seconds'])
        if 'peak' in z:
            assert peak<=z['peak']<23000000000
            peak=z['peak']
        previous=z['seconds']
    assert events[-1]['event']=='COMPLETE' and previous<=(end-start)/10**9
    clock=dict(start_ns=start,end_ns=end,seconds=(end-start)/10**9,charged=charged,
               setup=model['setup'],load=model['load'],peak=peak,run=previous,log=digest(log))
    return iter(events[2:]),clock


def read_view(folder,i,w,events,names):
    view={}
    for k in CHECKS:
        f=folder/f'check_{i}_0_{w}_{k}.json'
        assert f.name not in names
        names.add(f.name)
        e=next(events)
        assert (e['event'],e['name'],e['sha'])==('check',f.name,digest(f))
        view[k]=read(f)
    return view


def inventory(r,b,ordered,needed,dev):
    assert r['pixels']==ref.content(b['pixels'])
    assert [t['slot'] for t in r['pages']]==sorted(needed)
    timings=[]
    for a in r['pages']:
        k=a['slot']
        assert type(k) is int and a['pixel']==b['pixels'][k] and a['feature']==b['visual'][k]['feature']
        assert a['order']==ref.content(ordered[k])
        numeric(a['first'])
        t=numeric(a['seconds'])
        if not dev:assert t==numeric(a['first'])
        timings.append(t)
    return timings


def stamp_cpu(path,mode,count,files):
    entries=path.read_text().splitlines()
    assert entries.count(CPU_CHECK)==1 and entries.index(CPU_CHECK)<len(entries)-1
    lines=[json.loads(s) for s in entries if s.startswith('{"cpu"')]
    assert len(lines)==1
    row=lines[0]
    assert row['cpu']=='PASS' and row['sources']==dict(sources(),fetch_cpu=digest(FOLDER/'fetch_cpu.py'))
    info=row['ids'][mode]
    assert info['count']==count and info['files']==files
    return info['prompts']


def check_decodes(log,commits,counts):
    payload=[json.loads(s)['decodes'] for s in log.read_text().splitlines() if s.startswith('{"decodes"')]
    assert payload==[dict(files=ref.content(commits),counts=dict(counts))]
    return digest(log)


def add_counts(calls,count):
    for y in calls:
        count.update(calls=1,tokens=y['generated'],stops=int(not y['capped']))


def decodes(cell,c):
    add_counts(cell['ordinary']['output']['answers'],c)
    if 'controlled' in cell:
        t=cell['controlled']
        add_counts(t['output']['answers'],c)
        for field in ('prefix','suffix','math','unforced'):
            add_counts(t['checks'][field]['output']['answers'],c)
        for sub in t['checks']['single']['outputs']:add_counts(sub['answers'],c)


def check(root,mode,development=None):
    """Verify all raw outputs before scoring. No reference answer is consulted in this pass."""
    if not __debug__:raise RuntimeError('enable assertions')
    dev=mode=='dev'
    assert dev==(development is None)
    name=KEY[mode]
    folder=root/name
    parent=d.PARENT[mode]
    inventory_old,history=ref.recount(root,parent)
    spec=specification(root,mode)
    allow=900-FAILED_SECONDS if dev else development['forecast']['remaining']
    events,clock=chronology(root/(name+'.log'),mode,spec,allow)
    if dev:
        for kind in CHECKS[:4]:
            assert digest(folder/('check_0_0_1_'+kind+'.json'))==EARLIER_WARM
    if not dev:
        assert development['carry']==FAILED_SECONDS and development['ordinary_match']
        assert development['forecast']['D']==FAILED_SECONDS+development['clock']['charged']
        assert development['mode']=='dev' and development['forecast']['fits']
        assert clock['start_ns']>development['clock']['end_ns'] and clock['charged']+development['clock']['charged']+FAILED_SECONDS<=7200
    blocks=d.TOTAL[mode][0]
    totals=Counter()
    tokens=Counter()
    names={'spec.json'}
    profiles=[]
    samples={}
    origins=[]
    prompts=[]
    commits=[]
    old_time=clock['setup']+clock['load']
    for i in range(blocks):
        f=item(root,name,i)
        par=item(root,parent,i)
        r,b=read(f),read(par)
        origins.append(digest(par))
        assert r['parent']==origins[-1] and r['id']==i and r['peak']<23000000000
        assert all(r[k]==b[k] for k in ('id','panel','input','unit'))
        assert r['setup']==clock['setup'] and r['load']==clock['load']
        n,m=len(r['inputs']),len(b['pixels'])
        assert n==len(b['queries']) and (n==1 if dev else n>1)
        sal=ref.saliency(b)
        ordered=ref.ranks(sal)
        needed=set()
        times=[]
        for j,(z,q) in enumerate(zip(r['inputs'],b['queries'],strict=True)):
            pair,winner=ref.verify_choice(q,m)
            assert (z['index'],z['pair'],z['winner'])==(j,pair,winner)
            needed.update(pair)
            sides=[winner,1-winner] if dev else [winner]
            for obj,w in zip(z['cells'],sides,strict=True):
                sites=ref.direct([sal[p] for p in pair],w)
                v=read_view(folder,i,w,events,names) if dev else None
                totals.update(geo.cell(obj,q['visible'],w,sites,v))
                decodes(obj,tokens)
                times.append(obj['times'])
            info=z['cells'][0]['ordinary']['identity']
            prompts.append({k:info[k] for k in ('prompt','words','user','ids')})
        encoding=inventory(r,b,ordered,needed,dev)
        k=r['panel']
        if dev:samples[k]=dict(encodings=encoding,readings=times)
        measured=sum(encoding)+sum(map(sum,times))
        assert measured<=numeric(r['seconds'])
        totals.update(pages=m,selected=len(needed),inputs=n,blocks=1)
        e=next(events)
        commits.append(digest(f))
        names.add(f.name)
        assert e['event']=='saved' and e['total']==blocks and e['block']==i+1 and e['panel']==k
        assert e['sha']==commits[-1] and e['peak']==r['peak']
        assert all(e[k]==totals[k] for k in ('pages','inputs','selected','calls'))
        assert e['seconds']+1e-5>=old_time+r['seconds']
        old_time=e['seconds']
        profiles.append(dict(panel=k,inputs=n,slots=m,selected=len(needed),elapsed=r['seconds'],
                             vision=sum(encoding),reading=sum(map(sum,times))))
    assert names=={f.name for f in folder.iterdir()} and e['remaining']==0
    done=next(events)
    assert done['event']=='COMPLETE' and next(events,None) is None
    assert done['calls']==totals['calls']==(704 if dev else 50253)
    assert totals['prefix_rows']==(112 if dev else 9572) and tokens['calls']==(452 if dev else 50253)
    assert tuple(totals[k] for k in ('blocks','pages','selected','inputs'))==d.TOTAL[mode]
    assert done['files']==inventory_old['files']==ref.content(origins)
    assert done['prompts']==ref.content(prompts)==stamp_cpu(root/'list_cpu.log',mode,len(prompts),done['files'])
    verify=check_decodes(root/(name+'-decodes.log'),commits,tokens)
    cost=d.forecast(FAILED_SECONDS+clock['charged'],clock['setup'],clock['load'],samples) if dev else development['forecast']
    return dict(key=name,mode=mode,clock=clock,carry=FAILED_SECONDS,ordinary_match=True,counts=totals,cpu=digest(root/'list_cpu.log'),decodes=verify,
                spec=spec,inputs=done['files'],prompts=done['prompts'],commits=ref.content(commits),
                scan=history['timing'],profiles=profiles,forecast=cost,measurements=samples,
                decoded_from_blocks=tokens)

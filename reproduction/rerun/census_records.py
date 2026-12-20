"""Validate all 42,672 independent one-page reads. There are no sampled actions."""
from pathlib import Path
import argparse,json
from math import fsum,isfinite
from statistics import median
from collections import Counter
from . import long_answers as prior
from .score import digest,item,read,store_grade
from .inputs import MODULES
from .document_admission import admit
from .long_answers import trace,source,flow,verify_stock,record,references,d,EOS

JOBS=('gcsm3','gceval3')
PARENT=('lfsm3','lfeval3')
FILES=('document_native.py','document_reader.py','document_census.py')
TARGET=source.DATA/'census-answers.json.gz'
DEV_LIMIT=240
LIMIT=21000
COMBINED=21600
SIZES={'external':(121,475,5562,23459),'long':(398,1918,4284,19213)}


def specification(work,key):
    assert key in JOBS
    dev=key==JOBS[0]
    name=PARENT[int(not dev)]
    ref=work/name/'spec.json'
    src=read(ref)
    mode='dev' if dev else 'census'
    sources=src['sources'].copy()
    for f in FILES:
        assert f not in sources
        sources[f]=MODULES['programs/'+f]
    assert EOS==read(work/'aoweval3/spec.json')['eos']
    want={s:src[s] for s in ('model','split','smoke','revisions','versions','extras','blocks','order','index','inventory','inputs')}
    want.update(parents={name:digest(ref)},sources=sources,treatment='document-census',
                design=dict(mode=mode,scope='all-pages',answers=384,prefill=192,limit=32,eos=EOS))
    assert want['smoke'] is dev and want['order']==list(d.PANELS) and want['model']=='3b'
    assert want['blocks']==(2 if dev else 519)
    cfg=read(work/key/'spec.json')
    assert cfg==want
    assert {f.name for f in (work/key).glob('*.json')}=={'spec.json',*(f'{j:04d}.json' for j in range(cfg['blocks']))}
    return name,cfg


def check_schedule(row,n,m):
    """Reject missing, repeated or reassigned physical slots or recipients."""
    assert n>=1 and m>=2
    assert row['cells']==[list(range(m)) for _ in range(n)]
    assert all(type(j) is int for seq in row['cells'] for j in seq)
    assert [p['slot'] for p in row['pages']]==list(range(m))
    for page in row['pages']:
        assert type(page['slot']) is int
        assert [r['index'] for r in page['records']]==list(range(n))
        assert all(type(r['index']) is int for r in page['records'])


def check_history(row,origin):
    """The first pilot had only five requested cells, all must be present unchanged."""
    for t in ('panel','input','inputs','unit','parent','choices','id'):
        assert origin[t]==row[t]
    assert len(origin['pages'])==len(origin['cells'][0])
    for previous in origin['pages']:
        assert row['pages'][previous['slot']]==previous
    return len(origin['pages'])


def check_repeat(seen,pixel,encoded,rec):
    identity=pixel,encoded
    flag=int(identity in seen)
    assert seen.setdefault(identity,rec)==rec
    return flag


def old_pilot(work):
    # The old development data only control reader identity and cost.
    # Its draw is checked by the historical reader and is never used for scheduling.
    z=prior.recheck(work,'lasm3','dev')[1]
    assert prior.gate(z) and z['counts']['calls']==5
    return z


def recheck(work,key,check=None):
    assert key in JOBS
    dev=key==JOBS[0]
    mode='dev' if dev else 'census'
    if dev:
        admit(work)
        old_pilot(work)
        _,base=trace.generate(work,PARENT[0])
        physical=None
    else:
        physical,base=source.combined(work)
        flow.validate(physical)
    parent,cfg=specification(work,key)
    refs=references(work,dev)
    counts=Counter();marks=Counter();profiles=[];summary=[];known={};same={}
    setup=set();load=set();probes={}
    result=None if dev else dict(physical=d.digest(physical),mode='census',external=[],long=[])
    for k in d.PANELS:
        for j in range(1 if dev else len(physical[k])):
            seen=len(profiles)
            r=read(item(work,key,seen))
            par=item(work,parent,seen)
            ref=read(par)
            assert r['parent']==digest(par) and all(r[z]==ref[z] for z in ('panel','id','input','unit'))
            assert r['panel']==k and r['id']==seen
            inputs=[v['visible'] for v in ref['queries']]
            assert r['inputs']==inputs and r['choices']==[v['original']['rank'][0] for v in ref['queries']]
            n=len(inputs);m=len(ref['pixels'])
            check_schedule(r,n,m)
            cells=r['cells']
            slots=list(range(m))
            targets=refs.pop((k,r['input']))
            assert len(targets)==n
            if dev:
                assert n==1 and (r['input'],m)==((8,19) if k=='external' else (544,9))
                assert [z['slot'] for z in r['controls']]==slots
                counts.update(previous=check_history(r,read(item(work,'lasm3',seen))))
                a=probes[k]=r['timing']
                assert a['steps']==(9 if k=='external' else 6)
                assert len(a['times'])==5 and all(trace.finite(x)>0 for x in a['times'])
            else:
                v=physical[k][j]
                assert (v['file'],v['unit'])==(r['input'],r['unit']) and n>=2
                assert [len(g[-1]) for g in targets]==[len(t) for t in v['targets']]
                assert len(v['pixel'])==m
                assert [flow.choice(scores) for scores in v['scores']]==r['choices']
                assert not r['controls'] and not r['timing']
            scores=[[] for _ in range(n)]
            for l,p in enumerate(r['pages']):
                t=p['slot']
                visual=ref['visual'][t]
                assert p['pixel']==ref['pixels'][t] and p['feature']==visual['feature']
                w=trace.unpack(visual['saliency'],768)
                order=sorted(range(768),key=lambda q:(-w[q],q))
                mask=sorted(order[:384])
                assert mask==p['mask']
                counts.update(pages=1,boundary_ties=int(w[order[383]]==w[order[384]]))
                assert [z['index'] for z in p['records']]==[i for i in range(n) if t in cells[i]]
                for b in p['records']:
                    i=b['index']
                    rec=b['record']
                    a=record(rec,mask,dev,targets[i],inputs[i],known,marks,counts,check)
                    common=check_repeat(same,p['pixel'][0],inputs[i]['encoded'],rec)
                    counts.update(repeated=common)
                    if dev:summary.append(verify_stock(rec,r['controls'][l]))
                    scores[i].append(a)
            assert [len(u) for u in scores]==list(map(len,cells))
            if not dev:
                lengths=[v['record']['words']+21 for v in r['pages'][0]['records']]
                assert all([v['record']['words']+21 for v in page['records']]==lengths for page in r['pages'])
                result[k].append(dict(file=r['input'],formats=[x[1] for x in targets],
                                     cells=cells,answers=scores,text=lengths))
            assert sum(map(trace.finite,r['elapsed'].values()))<=trace.finite(r['total'])<=trace.finite(r['seconds'])
            setup.add(trace.finite(r['inputs_seconds']))
            load.add(trace.finite(r['model_seconds']))
            counts.update(questions=n,displays=1)
            profiles.append(dict(panel=k,pages=len(slots),calls=sum(map(len,cells)),seconds=r['seconds'],
                                 vision=r['elapsed']['vision'],read=r['elapsed']['read']))
    assert not refs and len(setup)==len(load)==1 and len(profiles)==cfg['blocks']
    assert not item(work,key,len(profiles)).exists()
    assert counts['questions']==(2 if dev else 2393) and counts['displays']==len(profiles)
    assert marks['calls']==(2 if dev else 1)*counts['calls']
    assert marks['visual']==(1152 if dev else 384)*counts['calls']
    if dev:
        assert len(summary)==counts['pages']==counts['calls']==28
        assert counts['previous']==5 and len(probes)==2
        assert all(isfinite(x['cos']) and x['cos']>.99 for x in summary)
    else:
        assert counts['pages']==9846 and counts['calls']==42672 and marks['graded']==42865
        assert counts['repeated']==144 and len(same)==42528
        assert marks['visual']==16386048
    return result,dict(key=key,mode=mode,blocks=len(profiles),spec=digest(work/key/'spec.json'),
               parent=base['spec'],counts=dict(counts),reads=dict(marks),profiles=profiles,controls=summary,
               probe=probes,seconds=fsum(x['seconds'] for x in profiles),setup=setup.pop(),load=load.pop())


def validate_elapsed(z,body):
    """One complete worker bracketed by the two process stamps."""
    assert 'Traceback' not in body and body.count('COMPLETE')==1
    assert body.count('ACTIVE_START')==body.count('ACTIVE_STOP')==1
    lines=body.splitlines()
    st,start=lines[0].split()
    et,end,status=lines[-1].split()
    assert st=='ACTIVE_START' and et=='ACTIVE_STOP' and status=='0'
    start,end=int(start),int(end)
    dev=z['key']==JOBS[0]
    limit=DEV_LIMIT if dev else LIMIT
    assert start>0 and 0<end-start<=limit*10**9
    setups=[v for v in lines if v.startswith('setup ')]
    assert setups==['setup '+str(z['blocks'])+' '+z['mode']+' '+z['spec']]
    finish,elapsed,calls=lines[-2].split()
    assert finish=='COMPLETE' and int(calls)==z['counts']['calls']
    actual=float(elapsed)
    assert 0<actual<=(end-start)/1e9+.01
    rows=[json.loads(v) for v in lines if v[:1]=='{' and '"peak_MB"' in v]
    assert [r['block'] for r in rows]==list(range(1,z['blocks']+1))
    total=0
    for r,v in zip(rows,z['profiles'],strict=True):
        assert r['total']==z['blocks'] and all(r[k]==v[k] for k in ('panel','pages','calls'))
        total+=v['calls']
        assert r['accumulated']==total and r['peak_MB']>0
    assert total==int(calls) and all(a['seconds']<b['seconds'] for a,b in zip(rows,rows[1:]))
    assert actual+.01>=rows[-1]['seconds']>=z['seconds']+z['load']+z['setup']-.01
    return dict(start_ns=start,end_ns=end,exit_code=int(status),wall=(end-start)/1e9,run_seconds=actual,
                peak_MB=max(x['peak_MB'] for x in rows))


def elapsed(work,z):
    key=z['key']
    dev=key==JOBS[0]
    log=work/(key+('.dev.log' if dev else '.log'))
    if not log.is_file() and dev:
        log=work/('gc-logs-'+key)/log.name
    assert log.is_file() and not log.is_symlink()
    return dict(**validate_elapsed(z,log.read_text()),log=digest(log))


def projection(base,old,fresh):
    assert base['key']=='lfeval3' and old['key']=='lasm3'
    assert fresh is None or fresh['key']==JOBS[0]
    probes=[old]+([fresh] if fresh is not None else [])
    setup=max(r['setup'] for r in [base,*probes])
    load=max(r['load'] for r in [base,*probes])
    panels={}
    for k in d.PANELS:
        rows=[r for r in base['profiles'] if r['panel']==k]
        tot=(len(rows),sum(r['questions'] for r in rows),sum(r['pages'] for r in rows),
             sum(r['questions']*r['pages'] for r in rows))
        assert tot==SIZES[k]
        rate=max(.23 if k=='long' else .31,*(1.1*median(p['probe'][k]['times']) for p in probes))
        stage=base['timing'][k]['stage']
        assert abs(stage-fsum(r['stage'] for r in rows))<1e-6
        panels[k]=dict(displays=tot[0],questions=tot[1],pages=tot[2],calls=tot[3],rate=rate,stage=stage,read=rate*tot[3])
    cost=load+setup+fsum(r['stage']+r['read'] for r in panels.values())
    assert 0<cost and isfinite(cost)
    high=1.25*cost+120
    return dict(panels=panels,base=cost,buffered=high,limit=LIMIT,load=load,setup=setup,
                eligible=bool(fresh is not None and high<=LIMIT-1),selector=base['spec'],
                old=old['spec'],pilot=fresh['spec'] if fresh is not None else None)


def preflight(work):
    obj,z=source.combined(work)
    flow.validate(obj)
    a=projection(z,old_pilot(work),None)
    assert a['buffered']<=LIMIT-1
    return a


def decision(work):
    preflight(work)
    _,fresh=recheck(work,JOBS[0])
    status=elapsed(work,fresh)
    obj,trace0=source.combined(work)
    plan=projection(trace0,old_pilot(work),fresh)
    assert status['wall']+LIMIT<=COMBINED
    return dict(**plan,physical=d.digest(obj),development=status)


def generate(work,key,check=None):
    if not __debug__:raise RuntimeError('enable assertions')
    if key==JOBS[0]:
        preflight(work)
        obj,z=recheck(work,key,check)
        return obj,dict(**z,execution=elapsed(work,z))
    assert key==JOBS[1]
    plan=decision(work)
    assert plan['eligible']
    obj,z=recheck(work,key,check)
    assert plan['selector']==z['parent'] and obj['physical']==plan['physical']
    for k in d.PANELS:
        for itemname in ('pages','calls'):
            assert sum(v[itemname] for v in z['profiles'] if v['panel']==k)==plan['panels'][k][itemname]
    summary=elapsed(work,z)
    dev=plan['development']
    assert dev['end_ns']<=summary['start_ns'] and dev['wall']+summary['wall']<=COMBINED
    return obj,dict(**z,execution=summary,decision=plan)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    x,stats=generate(a.work,JOBS[1])
    if a.require_identical:assert x==source.arrivals.known.pages.link.read(TARGET)
    store_grade(x,a.work/'graded'/source.DATA.name/TARGET.name)
    print(stats['counts'],stats['reads'])

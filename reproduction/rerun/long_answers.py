"""Verify single-image answers and the time branch against the complete physical table."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from math import fsum,isfinite
import argparse
from .score import read,digest,item,store_grade
from .inputs import MODULES
from . import document_scores as trace,document_tables as source
from . import arrival_layout as layout
from .balanced_compare import mark
from .geometric import check_sha
from analysis import document_reuse as flow
import document_draw as d

DRAW=source.DATA/'answer-draw.json'
HASH='58ff9029f5d9f790e6f2c339d478d14408757ff3e93ab385743956c85749fb9d'
TARGET=source.DATA/'physical-answers.json.gz'
JOBS=('lasm3','laeval3')
EXTRA=('document_draw.py','document_native.py','document_reader.py','document_answer.py')
EOS=[151643,151645]
LIMIT=3360
KINDS=dict(Str=178,Int=123,Float=92,List=75,NoneType=7)


def sample(work):
    file=work/DRAW.name
    if file.exists():assert file.read_bytes()==DRAW.read_bytes()
    obj=read(DRAW)
    meta=read(work/'full-inputs.json')
    assert digest(DRAW)==HASH==d.validate(obj,d.shape(meta))
    return obj


def references(work,dev):
    """Only used after forming the census. Do not send this information to readers."""
    import pyarrow.parquet as pq
    path,files=source.table(work)
    keys=defaultdict(list)
    for r in pq.ParquetFile(path).read(columns=['doc_id','question','answer','answer_format'],
                                       use_threads=False).to_pylist():
        keys[r['doc_id'],r['question']].append((r['answer'],r['answer_format']))
    out={};counts=Counter()
    for e in ([files[8]] if dev else [x for x in files if len(x['questions'])>=2]):
        i=e['index']
        g=out['external',i]=[]
        for q in e['questions']:
            [[ans,kind]]=keys[source.public.NAMES[i],q['text']]
            assert len(q['labels'])==1 and isinstance(ans,str) and ans.strip()
            if kind=='None':
                assert ans=='Not answerable'
                kind='NoneType'
            assert kind in KINDS
            counts[kind]+=1
            g.append((q['sha'],kind,[[ans]]))
    if not dev:assert counts==KINDS
    rows=read(work/'mp_data/index.json')['rows']
    refs={r['qid']:r for r in rows}
    assert len(rows)==len(refs)==5187
    for v in source.mp_samples(rows)[int(dev)]:
        g=out['long',v['index']]=[]
        for group in v['records']:
            matches=[]
            for file,j,sha,qid,n in group:
                r=refs[qid]
                assert (r['file'],r['index'],r['qsha'],r['qlen'])==(file,j,sha,n)
                assert sha==group[0][2] and tuple(r['pages'])==v['seq']
                assert r['labels'] and all(type(u) is str and u.strip() for u in r['labels'])
                matches.append(r['labels'])
            g.append((group[0][2],'MP',matches))
    assert len(out)==(2 if dev else 519)
    return out


def specification(work,key,mode):
    dev=key==JOBS[0]
    assert key in JOBS and (mode=='dev' if dev else mode in d.MODES)
    name=trace.JOBS[int(not dev)]
    parent=work/name/'spec.json'
    prior=read(parent)
    cfg=read(work/key/'spec.json')
    assert cfg['parents']=={name:digest(parent)} and cfg['treatment']=='document-answer'
    for k in ('model','split','smoke','revisions','versions','extras','blocks','order','index','inventory','inputs'):
        assert cfg[k]==prior[k]
    sources=prior['sources'].copy()
    for k in EXTRA:
        assert k not in sources
        sources[k]=MODULES['programs/'+k]
    assert sources==cfg['sources'] and cfg['smoke']==dev and cfg['order']==list(d.PANELS)
    assert EOS==read(work/'aoweval3/spec.json')['eos']
    assert cfg['design']==dict(mode=mode,draw=HASH,prefill=192,answers=384,limit=32,eos=EOS)
    return name,cfg


def schedule(v,perms,mode):
    m=len(v['pixel'])
    h=[flow.choice(s) for s in v['scores']]
    rows=d.assign(h,m,perms,mode)
    calls=Counter(t for r in rows for t in r['cols'])
    return h,rows,calls


def ceiling(h,encoding,mode):
    """Draw-independent union envelope and exact number of answers."""
    m=len(encoding);n=len(h)
    assert m>=2 and n>=2 and all(0<=t<m for t in h) and mode in d.MODES
    assert all(isfinite(x) and x>0 for x in encoding)
    union={0,*h}
    extra=sorted((x for j,x in enumerate(encoding) if j not in union),reverse=True)[:n]
    cap=fsum([encoding[t] for t in sorted(union)]+extra)
    if mode=='full':
        calls=n*min(m,len(union)+1)
    else:
        pools=({0,t} for t in h)
        calls=sum(min(m,len(b)+int(b!=union)+1) for b in pools)
    return calls,len(union)+len(extra),cap


def budget(work,physical,base,pilot,limit=LIMIT):
    """Admission uses only selector and pilot costs. Realized draws serve as a reconciliation."""
    assert 0<limit<=LIMIT and base['key']=='lfeval3' and pilot['key']=='lasm3'
    flow.validate(physical)
    sample0=sample(work)
    estimates={}
    rate={k:max(1.1*median(pilot['probe'][k]['times']),.23 if k=='long' else .31) for k in d.PANELS}
    setup=max(base['setup'],pilot['setup'])
    load=max(base['load'],pilot['load'])
    for mode in d.MODES:
        panels={};seen=0
        for k in d.PANELS:
            calls=pages=upper=0;io=encode=cap=0.
            for v,perms in zip(physical[k],sample0[k],strict=True):
                ref=read(item(work,base['key'],seen))
                assert ref['panel']==k and ref['input']==v['file']
                assert [q['original']['scores'] for q in ref['queries']]==v['scores']
                h,rows,bins=schedule(v,perms,mode)
                slots=sorted(bins)
                predicted,count,high=ceiling(h,ref['encode'],mode)
                assert sum(bins.values())==predicted and len(slots)<=count
                assert fsum(ref['encode'][j] for j in slots)<=high
                pages+=len(slots)
                upper+=count
                cap+=high
                calls+=predicted
                io+=fsum(ref['io'])
                encode+=fsum(ref['encode'][j] for j in slots)
                seen+=1
            assert abs(io-base['timing'][k]['io'])<1e-6
            assert 0<encode<=base['timing'][k]['encode']+1e-6
            panels[k]=dict(pages=pages,calls=calls,io=io,encode=encode,read=rate[k]*calls,rate=rate[k],
                           maximum_pages=upper,encoding_bound=cap)
        assert seen==519
        total=sum(x['calls'] for x in panels.values())
        assert 2393<=total<=d.LIMITS[mode]
        cost=load+setup+fsum(r['io']+r['encode']+r['read'] for r in panels.values())
        cap=load+setup+fsum(r['io']+r['encoding_bound']+r['read'] for r in panels.values())
        assert cost<=cap+1.e-9
        estimates[mode]=dict(panels=panels,total=total,nominal=cost,upper=cap,projected=1.15*cap+60,
                             realized_projection=1.15*cost+60)
    mode=next((m for m in d.MODES if estimates[m]['projected']<=limit),None)
    return dict(mode=mode,limit=limit,setup=setup,load=load,estimates=estimates,
                draw=HASH,physical=d.digest(physical),pilot=pilot['spec'],selector=base['spec'])


def verify_stock(rec,check):
    assert rec==check['reverse'] and rec['pack']['ids']
    stock=check['stock']
    z=layout.bp.trace(rec['answers']['dense'],EOS)
    assert stock['generated']==stock['manual']==z['tokens']
    assert stock['cos']>.99 and stock['top1'] and stock['same'] and stock['exact_vision']
    assert stock['pred'].items()<=z.items() and sorted(stock['eos'])==EOS
    assert len(stock['steps'])==z['generated'] and all(stock['steps'])
    assert stock['visual_cos']>.999 and isfinite(stock['max_abs']) and stock['max_abs']>=0
    assert stock['manual_x']==stock['official_x']==rec['input'] and stock['ids']==rec['ids']
    assert stock['pos_dims'] in [[k,1,rec['pack']['full_len']] for k in (3,4)]
    return dict(cos=stock['cos'],max_abs=stock['max_abs'],length=z['generated'],cap=z['capped'])


def record(r,mask,dev,ref,inp,known,marks,c,check):
    bank={'answer':mask}
    if dev:bank['dense']=list(range(768))
    for h in (r['user'],r['ids'],r['input'],r['pack']['text_sha']):check_sha(h)
    assert type(r['words']) is int and r['words']>0
    n=layout.positions(dict(**r,user_count=r['words']),{},1,False,bank)
    assert n==r['words']+21
    for k in ('ids','user','words'):
        value=r[k]
        assert known.setdefault((k,inp['encoded']),value)==value
    sha,kind,groups=ref
    assert sha==inp['question_sha']
    paired={}
    for k in bank:
        z=layout.bp.trace(r['answers'][k],EOS)
        paired[k]=[mark(z,g,check) for g in groups]
        marks.update(graded=len(groups),tokens=z['generated'],calls=1,visual=len(bank[k]),text=n,
                     caps=int(z['capped']),last=int(z['generated']==32 and not z['capped']),
                     first=int(z['margin']==0),ties=int(0 in z['gaps']))
    c.update(calls=1)
    return paired['answer']


def recheck(work,key,mode,check=None):
    # Validate all antecedents even when this entry point is used on its own.
    dev=key==JOBS[0]
    if dev:
        from .document_admission import admit
        admit(work)
        _,prior=trace.generate(work,trace.JOBS[0])
        source.locked(work)
        physical=None
    else:
        physical,prior=source.combined(work)
        flow.validate(physical)
    parent,cfg=specification(work,key,mode)
    draw=sample(work)
    refs=references(work,dev)
    counts=Counter();marks=Counter();profiles=[];summary=[];known={};same={}
    setup=set();load=set();probes={}
    result=None if dev else dict(draw=HASH,physical=d.digest(physical),mode=mode,external=[],long=[])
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
            targets=refs.pop((k,r['input']))
            assert len(targets)==n
            if dev:
                assert n==1 and r['input']==(8 if k=='external' else 544)
                slots={0,m-1,r['choices'][0]}
                cells=[sorted(slots)]
                assert len(r['controls'])==len(slots)
                assert [z['slot'] for z in r['controls']]==sorted(slots)
                a=probes[k]=r['timing']
                assert a['steps']==(9 if k=='external' else 6)
                assert len(a['times'])==5 and all(trace.finite(x) for x in a['times'])
            else:
                v=physical[k][j]
                assert (v['file'],v['unit'])==(r['input'],r['unit'])
                assert [len(g[-1]) for g in targets]==[len(t) for t in v['targets']]
                h,rows,freq=schedule(v,draw[k][j],mode)
                assert h==r['choices'] and not r['controls'] and not r['timing']
                cells=[z['cols'] for z in rows]
                slots=set(freq)
            assert cells==r['cells'] and sorted(slots)==[v['slot'] for v in r['pages']]
            scores=[[] for _ in range(n)]
            for l,p in enumerate(r['pages']):
                t=p['slot']
                base=ref['visual'][t]
                assert p['pixel']==ref['pixels'][t] and p['feature']==base['feature']
                w=trace.unpack(base['saliency'],768)
                order=sorted(range(768),key=lambda q:(-w[q],q))
                mask=sorted(order[:384])
                assert mask==p['mask']
                counts.update(pages=1,boundary_ties=int(w[order[383]]==w[order[384]]))
                assert [z['index'] for z in p['records']]==[i for i in range(n) if t in cells[i]]
                for b in p['records']:
                    i=b['index']
                    rec=b['record']
                    a=record(rec,mask,dev,targets[i],inputs[i],known,marks,counts,check)
                    identity=p['pixel'][0],rec['ids']
                    if identity in same:counts.update(repeated=1)
                    assert same.setdefault(identity,rec)==rec
                    if dev:summary.append(verify_stock(rec,r['controls'][l]))
                    scores[i].append(a)
            assert [len(u) for u in scores]==list(map(len,cells))
            if not dev:
                result[k].append(dict(file=r['input'],formats=[x[1] for x in targets],
                                     cells=cells,answers=scores))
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
    if dev:assert len(summary)==counts['calls']==counts['pages']
    else:assert 2393<=counts['calls']<=d.LIMITS[mode]
    z=dict(key=key,mode=mode,blocks=len(profiles),spec=digest(work/key/'spec.json'),parent=prior['spec'],
           counts=dict(counts),reads=dict(marks),profiles=profiles,controls=summary,probe=probes,
           seconds=fsum(x['seconds'] for x in profiles),setup=setup.pop(),load=load.pop())
    return result,z


def gate(z):
    assert z['key']=='lasm3' and z['mode']=='dev' and z['blocks']==2
    assert set(z['probe'])==set(d.PANELS) and len(z['controls'])==z['counts']['calls']>=4
    assert min(v['cos'] for v in z['controls'])>.99
    return True


def decision(work,limit=LIMIT):
    pilot=recheck(work,'lasm3','dev')[1]
    gate(pilot)
    physical,base=source.combined(work)
    return budget(work,physical,base,pilot,limit)


def generate(work,key,check=None,limit=LIMIT):
    if key=='lasm3':
        r,z=recheck(work,key,'dev',check)
        gate(z)
        return r,z
    plan=decision(work,limit)
    mode=plan['mode']
    assert key=='laeval3' and mode in d.MODES
    obj,z=recheck(work,key,mode,check)
    assert plan['physical']==obj['physical'] and plan['selector']==z['parent']
    expect=plan['estimates'][mode]
    assert expect['total']==z['counts']['calls']
    for k in d.PANELS:
        for label in ('pages','calls'):
            assert sum(x[label] for x in z['profiles'] if x['panel']==k)==expect['panels'][k][label]
    z['decision']=plan
    return obj,z


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--limit',type=int,default=LIMIT)
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    x,stats=generate(a.work,'laeval3',limit=a.limit)
    store_grade(x,a.work/'graded'/source.DATA.name/TARGET.name)
    if a.require_identical:assert x==source.arrivals.known.pages.link.read(TARGET)
    print(stats['mode'],stats['counts'],stats['reads'])

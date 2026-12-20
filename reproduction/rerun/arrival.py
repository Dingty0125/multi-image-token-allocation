"""Check the window and three-page jobs, retaining anonymous grade vectors for every action."""
from pathlib import Path
from collections import Counter
import argparse,os
from analysis import arrival_inputs as a
from . import arrival_layout as layout, arrival_selector as sel
from .arrival_layout import bp,check_sha,d
from .balanced_compare import mark
from .score import read,store_grade

PHASES=('sm','eval')
JOBS=[d.ancestry(p,sm,m,select)[0] for p in d.BLOCKS for sm in (True,False)
      for select in (True,False) if select or p!='double'
      for m in (['3'] if select else d.READERS)]


def reference(out,g,old):
    rec,=out['records']
    q,=old['questions']
    assert g['pages']==old['pages'] and q['qid']==g['items'][0]['qid']
    assert rec['question_sha']==q['question_sha'] and rec['user_sha']==q['user_sha']
    assert rec['user_count']==q['words'] and rec['pack']==q['pack']
    assert q['dense'].items()<=rec['answers']['dense'].items()
    if 'tiles' in out['metadata']:
        for k in ('prefix','suffix','visual'):assert out['metadata'][k]==old['metadata']['vision'][k]
    else:assert out['metadata']==old['metadata']


def emitted(out,linked,aliases,m,dev,panel):
    assert out['aliases']==linked['aliases']
    if m=='3':assert out['metadata']==linked['metadata']
    n=len(aliases)
    tracks=layout.rebuild(out['metadata'],panel,n,m=='s',dev)
    assert tracks==out['mask']
    if not dev:assert set(tracks)==a.actions(panel,n)
    sel.headers(out['records'],aliases)
    for rec,q in zip(out['records'],linked['target'],strict=True):
        for k in ('raw','question_sha') if m=='s' else ('raw','question_sha','encoded','words'):
            assert rec[k]==q[k]
        for k in ('ids_sha','input_sha','user_sha'):check_sha(rec[k])
        check_sha(rec['pack']['text_sha'])
        assert rec['pack'].get('ids',False)==dev
        assert type(rec['user_count']) is int and rec['user_count']>0
    return tracks


def verify_order(galleries,m):
    a0,a1=galleries
    assert a0['aliases']==a1['aliases']
    for x,y in zip(a0['records'],a1['records'],strict=True):
        for k in ('question_sha','raw','encoded','words','ids_sha','user_count','user_sha','pack'):
            assert x[k]==y[k]
    if m!='s':
        for k in ('visual','vision','weights'):assert a0['metadata'][k]==a1['metadata'][k][::-1]
    # Smol processes images jointly. Retain the observed feature comparison without assuming equality.
    return a0['metadata']['visual']==a1['metadata']['visual'][::-1]


def reading(work,key,spec,groups,refs,source,check):
    dev=spec['smoke']
    panel=spec['treatment']
    m=key[-1]
    pages=2 if panel=='window' else 3
    assert not spec['select']
    assert dev==(source is None)
    if not dev:
        assert source['order']==spec['order']
        views=a.selectors(source,panel)
    totals=Counter()
    diagnostics=[]
    lengths=Counter()
    table=[]
    predictions={};question_keys={}
    elapsed=0.
    for i,part in enumerate(groups):
        obj,previous=layout.block(work,key,spec,i,part)
        chosen=previous[spec['source']]['galleries']
        elapsed+=obj['seconds']
        if panel=='window':
            totals['flip_visual_same']+=int(verify_order(obj['galleries'],m))
            if dev:
                reference(obj['galleries'][0],part['galleries'][0],previous['mppsm'+m]['galleries'][0])
                totals['legacy']+=1
        for j,(out,g,picker) in enumerate(zip(obj['galleries'],part['galleries'],chosen,strict=True)):
            matches=sel.requests(g,out)
            bank=emitted(out,picker,matches,m,dev,panel)
            contexts={};prefixes={};display=[]
            if not dev:
                gallery=views[len(table)]
                assert gallery['group']==i and gallery['display']==j
                assert len(gallery['questions'])==len(matches)
            for n,(rec,rows) in enumerate(zip(out['records'],matches,strict=True)):
                extra=layout.positions(rec,out['metadata'],pages,m=='s',bank)
                assert extra>0
                info=rec['ids_sha']
                assert question_keys.setdefault(rec['raw'],(info,rec['user_sha']))==(info,rec['user_sha'])
                stamp=rec['input_sha'],d.digest(rec['answers']),d.digest(rec['shapes'])
                totals['token_repeats']+=int(info in contexts)
                assert contexts.setdefault(info,stamp)==stamp
                totals.update(questions=len(rows),unique=1)
                block={}
                if not dev:
                    assert not rec['controls']
                    targets=gallery['questions'][n]['targets']
                    assert [g['pages'].index(v['pages'][0]) if panel=='window' else refs[v['qid']]['page']
                            for v in rows]==targets
                    labels=[refs[v['qid']]['labels'] for v in rows]
                for arm,indices in bank.items():
                    outrow=bp.trace(rec['answers'][arm],spec['eos'])
                    sub=rec['shapes'][arm]
                    assert prefixes.setdefault(arm,sub['prefix'])==sub['prefix']
                    tokens=tuple(outrow['tokens'])
                    assert predictions.setdefault(tokens,outrow['pred'])==outrow['pred']
                    totals.update(calls=1,tokens=outrow['generated'],reader_text=extra,visual=len(indices))
                    lengths[arm]+=1
                    if not dev:
                        block[arm]=[mark(outrow,ref,check) for ref in labels]
                        totals['graded']+=len(rows)
                if dev:
                    assert len(rows)==len(matches)==1
                    proof=layout.official(rec,spec['eos'],m=='s')
                    diagnostics.append(proof)
                    totals['reverse']+=proof['reverse']
                else:
                    output=dict(reader_text=extra,calls=block)
                    a.check_read(output,targets,len(matches),panel)
                    display.append(output)
            if not dev:table.append(display)
            totals['galleries']+=1
    for term in ('questions','unique','galleries'):
        assert totals[term]==spec[term]
    assert totals['calls']==spec['answers'] and lengths['dense']==totals['unique']
    audit=dict(key=key,groups=len(groups),galleries=totals['galleries'],seconds=elapsed,calls=totals['calls'],
               counters=dict(totals),controls=diagnostics,widths=dict(lengths))
    if dev:
        assert len(diagnostics)==spec['galleries']==(2 if panel=='window' else 1)
        assert totals['reverse']==totals['calls']==(16 if panel=='window' else 25)
        assert totals['legacy']==int(panel=='window')
        return None,audit
    assert not diagnostics
    z=dict(key=key,panel=panel,model=m,version=1,order=spec['order'],rows=table,
           selector=a.digest(source),columns=list(a.known.CALL),diagnostics={k:v for k,v in audit.items() if k!='seconds'})
    summary=a.single_reader(z,panel,m,source)
    assert summary['physical']['generated']==totals['tokens'] and summary['references']['grades']==totals['graded']
    return z,audit


def gate_keys(panel):
    return [d.ROUTE[panel]+'sm3']+([d.READ[panel]+'sm'+m for m in d.READERS] if panel!='double' else [])


def generate(work,key,root,check=None):
    if not __debug__:raise RuntimeError('enable assertions')
    assert key in JOBS
    spec,groups,donors,refs=layout.link_panel(work,key)
    panel=spec['treatment']
    dev=spec['smoke']
    if not dev:
        for case in gate_keys(panel):
            obj,test=generate(work,case,root)
            assert obj is None and test['controls'] and test['counters']['reverse']==test['calls']
    if spec['select']:
        return sel.selection(work,key,spec,groups,donors,refs)
    selector,control=generate(work,spec['source'],root)
    assert control['calls']==(spec['unique']*2+(32*spec['galleries'] if panel=='triple' else 0))
    if not dev:assert selector==a.known.pages.link.read(a.folder(root,spec['source']))
    return reading(work,key,spec,groups,refs,selector,check)


def save(root,key,obj):
    path=a.folder(root,key)
    store_grade(obj,path)
    assert a.known.pages.link.read(path)==obj
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('jobs',nargs='+',choices=JOBS)
    args=parser.parse_args()
    os.umask(0o077)
    root=args.work/'graded'
    for task in args.jobs:
        z,counts=generate(args.work,task,root)
        if z is not None:save(root,task,z)
        print(counts)

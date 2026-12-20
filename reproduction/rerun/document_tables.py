"""Reconstruct physical-slot incidence. Join frozen question choices only after validating them."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
from .score import store_grade,digest,read
from . import document_scores as trace
from . import transfer_labels as labels
import document_assets as public
from document_inputs import mp_groups,mp_samples
from analysis.transfer_data import DATA,arrivals

TARGET=DATA/'physical.json.gz'


def table(root):
    path=root/'public-long/annotations.parquet'
    if not path.exists():path=root/'mmlongbench-doc.parquet'
    assert digest(path)==public.TABLE[3]
    with TemporaryDirectory() as t:
        dest=public.take(Path(t),public.TABLE)
        dest.write_bytes(path.read_bytes())
        groups=public.roster(Path(t))
    return path,groups


def locked(root):
    meta=read(root/'full-inputs.json')
    inv=read(root/'full-pixels.json')
    path,files=table(root)
    old=labels.generate(root,path,verified_by='aoweval3')
    assert old==arrivals.known.pages.link.read(DATA/'annotations.json.gz')
    prior=old['panels']
    full=read(root/'mp_data/index.json')['rows']
    answer={r['qid']:r['page'] for r in full}
    assert len(answer)==len(full)==5187
    rows=mp_groups(full)
    assert [dict(group=v['unit'],pages=len(v['seq']),
                 labels=[[answer[z[3]] for z in rec] for rec in v['records']]) for v in rows]==prior['long']
    omit=sorted(set(v['unit'] for v in rows if len(set(v['seq']))<len(v['seq'])))
    assert [v for v in prior['long'] if v['group'] not in omit]==prior['long_sub']
    sizes=Counter()
    for v in prior['long']:sizes[v['group']]+=len(v['labels'])
    assert list(sorted(sizes))==list(range(396))
    lookup={f['index']:f for f in inv['files']}
    assert len(lookup)==len(inv['files'])==124
    external=[g for g in files if len(g['questions'])>=2]
    assert len(external)==121
    for g0,g1 in zip([g for g in files if g['questions']],prior['external'],strict=True):
        levels=sorted(set(y for a in g0['questions'] for y in a['labels']))
        assert len(levels)==g1['pages']
        assert [[levels.index(x) for x in a['labels']] for a in g0['questions']]==g1['labels']
    main,test=mp_samples(full)
    keys={};pages={}
    combined=defaultdict(set)
    out=dict(denominators=[sizes[i] for i in range(396)],omit=omit,long=[],external=[])
    # Label masks, score grouping and dependence are separate fields.
    def join(meta,words,targets):
        assert [q['key'] for q in meta['questions']]==words
        n=len(targets)
        assert len(words)==len(set(words))==n
        lengths=[q['length'] for q in meta['questions']]
        tokens=[q['encoded'] for q in meta['questions']]
        assert len(set(tokens))==n
        for text,token in zip(words,tokens,strict=True):
            assert keys.setdefault(token,(text,len(keys)))[0]==text
        return dict(file=meta['index'],unit=meta['unit'],targets=targets,
                    text=[keys[x][1] for x in tokens],length=lengths,
                    pixel=[pages.setdefault(px,len(pages)) for px,b in meta['positions']])
    for panel in ('long','external'):
        for dev,source in [(False,main if panel=='long' else external),(True,test if panel=='long' else [files[8]])]:
            group=panel+('_pilot' if dev else '')
            for raw,e in zip(source,meta['rows'][group],strict=True):
                i=e['index']
                assert i==raw['index']
                if panel=='long':
                    assert e['unit']==raw['unit'] and len(e['positions'])==len(raw['seq'])
                    words=[rec[0][2] for rec in raw['records']]
                    targets=prior['long'][i]['labels']
                else:
                    assert e['unit']==i and e['positions']==lookup[i]['pages']
                    words=[r['sha'] for r in raw['questions']]
                    targets=[r['labels'] for r in raw['questions']]
                row=join(e,words,targets)
                for name in ('text','pixel'):
                    combined[name,group].update(row[name])
                combined['unit',group].add(e['unit'] if panel=='long' else lookup[i]['sha'])
                if dev:
                    assert len(words)==1
                    continue
                if panel=='external':
                    row.update(issue=raw['issue'],anomaly=raw['index_anomaly'],content=lookup[i]['sha'])
                out[panel].append(row)
        for name in ('unit','text','pixel'):
            assert combined[name,panel].isdisjoint(combined[name,panel+'_pilot'])
    for name in ('text','pixel'):
        assert (combined[name,'long']|combined[name,'long_pilot']).isdisjoint(
               combined[name,'external']|combined[name,'external_pilot'])
    assert len(combined['unit','external'])==119
    assert len(combined['unit','long'])==341
    tags={}
    for e in out['external']:
        origin=e['content']
        assert tags.setdefault(origin,(e['file'],e['pixel']))[1]==e['pixel']
        e['content']=tags[origin][0]
    assert [(e['file'],e['content']) for e in out['external'] if e['file']!=e['content']]==[(76,72),(98,96)]
    assert [(sum(t[0]<o or t[0]-o>=len(e['pixel']) for e in out['external'] for t in e['targets']),
             sum(any(t[0]<o or t[0]-o>=len(e['pixel']) for t in e['targets']) for e in out['external']))
            for o in (1,0)]==[(5,4),(12,11)]
    return out


def combined(root):
    from .document_admission import admit
    admit(root)
    measured,quality=trace.generate(root,trace.JOBS[1])
    obj=locked(root)
    for panel in trace.ORDER:
        for v,r in zip(obj[panel],measured[panel],strict=True):
            assert v['file']==r['file']
            assert v['length']==[q['length'] for q in r['queries']]
            assert all(len(q['scores'])==len(v['pixel']) for q in r['queries'])
            v['scores']=[q['scores'] for q in r['queries']]
    return obj,quality


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    x,stats=combined(a.work)
    store_grade(x,a.work/'graded'/DATA.name/TARGET.name)
    if a.require_identical:assert x==arrivals.known.pages.link.read(TARGET)
    print(stats['counts'])

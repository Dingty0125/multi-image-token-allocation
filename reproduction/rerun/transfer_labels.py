"""Recreate page-label tables from MP validation indexes and an external question-only file."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,argparse,ast
from .score import read,digest,store_grade
from analysis import transfer_data as d
from mp_design import group_rows
from window_design import identity,ordered,cohort,tag,distinct_requests

META=read(Path(__file__).with_name('external_pages.json'))


def summarize(views):
    counts=Counter()
    active=set()
    for v in views:
        n=len(v['labels'])
        counts['displays']+=1
        counts['requests']+=n
        counts['rows']+=sum(map(len,v['labels']))
        counts['conflict']+=sum(len(set(r))>1 for r in v['labels'])
        counts['labels_only']+=sum(len(r)-1 for r in v['labels'])
        if n>1:
            active.add(v['group'])
            counts['eligible']+=1
            counts['used']+=n
    return dict(counts,units=len({v['group'] for v in views}),active=len(active))


def external(path):
    import pyarrow.parquet as pq
    assert path.stat().st_size==META['bytes'] and digest(path)==META['sha256']
    cols=('doc_id','question','evidence_pages')
    rows=pq.ParquetFile(path).read(columns=list(cols),use_threads=False).to_pylist()
    assert len(rows)==META['rows']
    return external_views(rows,True)


def external_views(rows,release=False):
    by=defaultdict(lambda:defaultdict(list))
    stats=Counter({k:0 for k in ('rows','repeat_ids','no_page','one_page','many_pages','zero_id',
                  'question_groups','extra_rows','empty_only','multi_only','mixed','discordant','unanimous')})
    for r in rows:
        doc,q,e=(r[k] for k in ('doc_id','question','evidence_pages'))
        assert isinstance(q,str) and q.strip() and isinstance(doc,str) and doc
        assert isinstance(e,str) and len(e)<10000
        ids=ast.literal_eval(e)
        assert type(ids) is list and all(type(j) is int and j>=0 for j in ids)
        pages=sorted(set(ids))
        stats['rows']+=1
        stats['repeat_ids']+=len(ids)-len(pages)
        stats['zero_id']+=int(0 in ids)
        stats[['no_page','one_page','many_pages'][min(len(pages),2)]]+=1
        by[doc][q].append(pages)
    if release:
        assert len(by)==META['documents']
        assert sha256(('\n'.join(sorted(by))+'\n').encode()).hexdigest()==META['document_names_sha256']
    nested={'external':[],'external_fractional':[]}
    for doc,groups in sorted(by.items()):
        records={key:[] for key in nested}
        for key,sets in sorted(groups.items()):
            stats['question_groups']+=1
            stats['extra_rows']+=len(sets)-1
            cats={min(len(x),2) for x in sets}
            if cats!={1}:
                stats['mixed' if len(cats)>1 else 'empty_only' if cats=={0} else 'multi_only']+=1
                continue
            r=[a[0] for a in sets]
            records['external_fractional'].append(r)
            if len(set(r))==1:
                stats['unanimous']+=1
                records['external'].append(r)
            else:stats['discordant']+=1
        for name,vs in records.items():
            if not vs:continue
            bank=sorted({k for y in vs for k in y})
            nested[name].append(dict(group=len(nested[name]),pages=len(bank),
                                     labels=[[bank.index(z) for z in v] for v in vs]))
    assert stats['rows']==stats['question_groups']+stats['extra_rows']
    assert stats['rows']==stats['no_page']+stats['one_page']+stats['many_pages']
    assert stats['question_groups']==sum(stats[k] for k in ('mixed','empty_only','multi_only','unanimous','discordant'))
    return nested,dict(stats,documents=len(by),**{
        k:dict(summarize(v),excluded_documents=len(by)-len(v)) for k,v in nested.items()})


def original(work,*,verified_by='aodeval3'):
    assert verified_by in ('aodeval3','aoweval3')
    index=work/'mp_data/index.json'
    assert digest(index)==read(work/verified_by/'spec.json')['index']
    full=read(index)['rows']
    assert len(full)==5187
    groups=group_rows(full)
    blocks,_,_,_=cohort(full)
    labels={x['qid']:x['page'] for x in full}
    assert len(groups)==927 and len(labels)==len(full)
    old=[]
    counters=Counter()
    for items in groups.values():
        earlier=[x for x in items if 4<=x['n']<=20]
        if not earlier:continue
        bins=defaultdict(list)
        for x in earlier:bins[tuple(x['pages'])].append(x)
        old.append(dict(key=identity(items),galleries=[dict(pages=p,items=ordered(bins[p]))
                         for p in sorted(bins,key=lambda p:tag('sequence',*p))]))
        counters['outside_range_in_old_units']+=len(items)-len(earlier)
    assert len(old)==396
    blocks['long']=sorted(old,key=lambda row:tag('order',row['key']))
    output={}
    for panel,units in blocks.items():
        target=[]
        for group,u in enumerate(units):
            for v in u['galleries']:
                alias=distinct_requests(v)
                n=len(set(alias))
                m=len(v['pages'])
                counters['repeated_page_bytes.'+panel]+=int(len(set(v['pages']))!=m)
                bins=[[] for _ in range(n)]
                for k,x in zip(alias,v['items'],strict=True):
                    t=labels[x['qid']]
                    if panel=='window':
                        assert t==0 and x['n']==1
                        t=v['pages'].index(x['pages'][0])
                    else:assert x['n']==m
                    assert 0<=t<m
                    bins[k].append(t)
                assert all(bins)
                target.append(dict(group=group,pages=m,labels=bins))
        output[panel]=target
    assert len(output['long']) and all(4<=g['pages']<=20 for g in output['long'])
    return output,dict(counters,**{k:summarize(v) for k,v in output.items()})


def sensitivity(work,path,mp,ext):
    import pyarrow.parquet as pq
    data=pq.ParquetFile(path).read(columns=['doc_id','question','evidence_pages'],use_threads=False).to_pylist()
    omit=set()
    for row in data:
        z=ast.literal_eval(row['evidence_pages'])
        if 0 in z or len(set(z))!=len(z):omit.add(row['doc_id'])
    external_sub=external_views([r for r in data if r['doc_id'] not in omit])[0]['external']
    records=read(work/'mp_data/index.json')['rows']
    units=[g for g in group_rows(records).values() if any(4<=x['n']<=20 for x in g)]
    units.sort(key=lambda items:tag('order',identity(items)))
    duplicates=[(i,v) for i,g in enumerate(units) for v in g if v['n']>=4 and len(set(v['pages']))<v['n']]
    skipped={i for i,r in duplicates}
    chosen=sum(v['pages'].count(v['pages'][v['page']])>1 for i,v in duplicates)
    assert len(duplicates)==37 and chosen==12
    long_sub=[v for v in mp['long'] if v['group'] not in skipped]
    assert ext['external']==ext['external_fractional']
    result=dict(external_sub=external_sub,long_sub=long_sub)
    audit=dict(mp_dropped_groups=len(skipped),mp_repeated_rows=len(duplicates),mp_label_repeated=chosen,
               external_dropped_documents=len(omit),**{k:summarize(v) for k,v in result.items()})
    return result,audit


def generate(work,path,*,verified_by='aodeval3'):
    ext,stat=external(path)
    mp,mstat=original(work,verified_by=verified_by)
    assert set(mp)|set(ext)==set(d.PANELS)
    more,extra=sensitivity(work,path,mp,ext)
    return dict(version=1,panels={**mp,**ext,**more},audit=dict(external=stat,mp=mstat,sensitivity=extra))


def save(root,obj):
    path=root/d.DATA.name/'annotations.json.gz'
    store_grade(obj,path)
    return path


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument('--work',type=Path,default=Path('work'))
    z.add_argument('--annotations',type=Path,required=True)
    z.add_argument('--require-identical',action='store_true')
    a=z.parse_args()
    obj=generate(a.work,a.annotations)
    save(a.work/'graded',obj)
    if a.require_identical:assert obj==d.arrivals.known.pages.link.read(d.DATA/'annotations.json.gz')
    print(obj['audit'])

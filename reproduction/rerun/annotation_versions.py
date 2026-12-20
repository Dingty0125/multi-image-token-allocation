"""Project three public question collections to anonymous page labels only."""
import argparse,ast,json
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
from hashlib import sha1
from . import transfer_labels as q
from analysis import transfer_versions as v

META=q.read(Path(__file__).with_name('annotation_versions.json'))
COLUMNS=('doc_id','question','evidence_pages')


def read_github(work,name):
    r=META['files'][name]
    f=work/(name+'.json')
    assert f.stat().st_size==r['size'] and q.digest(f)==r['sha256']
    raw=f.read_bytes()
    assert sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==r['oid']
    rows=json.loads(raw)
    assert len(rows)==r['rows']
    return [{k:x[k] for k in COLUMNS} for x in rows]


def release(work):
    import pyarrow.parquet as pq
    f=work/'mmlongbench-doc.parquet'
    assert f.stat().st_size==q.META['bytes'] and q.digest(f)==q.META['sha256']
    return pq.ParquetFile(f).read(columns=list(COLUMNS),use_threads=False).to_pylist()


def identifiers(rows):
    names=defaultdict(list)
    flags=set()
    for row in rows:
        pages=ast.literal_eval(row['evidence_pages'])
        assert type(pages) is list and all(type(j) is int and j>=0 for j in pages)
        if len(pages)!=len(set(pages)) or 0 in pages:flags.add(row['doc_id'])
        names[(row['doc_id'],row['question'])].append(tuple(pages))
    return {k:tuple(sorted(vals)) for k,vals in names.items()},flags


def compare(a,b):
    def classify(values):
        pages=[set(z) for z in values]
        if all(len(s)==1 for s in pages) and len(set.union(*pages))==1:
            return next(iter(pages[0]))
        return None
    common=set(a)&set(b)
    left,right=[{k:classify(v) for k,v in d.items()} for d in (a,b)]
    good=[k for k in common if left[k] is not None and right[k] is not None]
    return dict(shared=len(common),left=len(set(a)-common),right=len(set(b)-common),
                evidence_lists_differ=sum(a[k]!=b[k] for k in common),
                both_single=len(good),single_mismatch=sum(left[k]!=right[k] for k in good),
                only_left_single=sum(left[k] is not None and right[k] is None for k in common),
                only_right_single=sum(left[k] is None and right[k] is not None for k in common))


def extract(work):
    releases={k:read_github(work,k) for k in META['files']}
    collections={'hf':release(work),'github':releases['mmlongBase'],'revised':releases['mmlongV2']}
    docs={x['doc_id'] for x in collections['hf']}
    assert set(META['listed'])<=docs and len(META['listed'])==22
    tables={};logs={};by_name={}
    for key,rows in collections.items():
        ids,flags=identifiers(rows)
        by_name[key]=ids
        files={r['doc_id'] for r in rows}
        logs[key]=dict(absent=len(docs-files),additional=len(files-docs))
        tables[key]={}
        for part,drops in [('all',set()),('issue',set(META['listed'])),('index',flags)]:
            clean=[r for r in rows if r['doc_id'] not in drops]
            raw,stats=q.external_views(clean,key=='hf' and part=='all')
            tables[key][part]=raw['external']
            logs[key][part]=dict(stats,removed=len(files&drops))
    before,_=identifiers(releases['mmlongBefore'])
    comparisons={x+'-'+y:compare(by_name[x],by_name[y]) for x,y in combinations(collections,2)}
    return dict(panels=tables,audit=logs,changes=comparisons,prior=compare(by_name['github'],before),
                same=before==by_name['github'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    z=extract(p.parse_args().work)
    assert z==v.read()
    print('Verified all three anonymous collections and the original-copy check.')

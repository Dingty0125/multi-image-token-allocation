"""Rebuild equivalence classes on ordered page bytes and raw question digests."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import argparse
import json

from .execution import controls
from .score import item,read,store_grade
from .programs.preview_design import METHODS


def stamp(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def reconstruct(root):
    spec,parts=controls(root,'paeval3')
    _,dev=controls(root,'ptdev3')
    assert len(parts)==173 and spec['questions']==834 and len(dev)==32
    ids={key:i for i,key in enumerate(sorted(p['key'] for p in parts))}
    all_rows=[]
    docs=set()
    questions=set()
    pages=set()
    page_ids=set()
    ordered=set()
    for i,part in enumerate(parts):
        b=read(item(root,'paeval3',i))
        assert b['key']==part['key']
        for g,t in zip(part['galleries'],b['galleries'],strict=True):
            pair=tuple(g['pages'])
            assert len(pair)==2
            ordered.add(pair)
            for q,x in zip(g['items'],t['questions'],strict=True):
                assert tuple(q['pages'])==pair and q['qsha']==x['qsha'] and q['qid']==x['qid']
                assert q['qid'] not in questions
                questions.add(q['qid'])
                pages.update(pair)
                page_ids.update(q['page_ids'])
                docs.add(q['doc'])
                assert q['page'] in (0,1)
                all_rows.append((ids[part['key']],(pair,q['qsha']),x,q))
    assert len(ordered)==sum(len(p['galleries']) for p in parts)
    for t in dev:
        row=t['row']
        assert row['qid'] not in questions and row['doc'] not in docs
        assert not set(row['pages'])&pages and not set(row['page_ids'])&page_ids
    all_rows.sort(key=lambda x:x[0])
    # Assign class numbers without labels, page annotations or generated strings.
    classes=defaultdict(list)
    for i,(_,signature,_,_) in enumerate(all_rows):
        classes[signature].append(i)
    duplicate=[]
    for bucket in classes.values():
        if len(bucket)==1:
            continue
        subset=[all_rows[j] for j in bucket]
        assert len({g for g,*_ in subset})==1
        for key in ('small','large'):
            assert len({stamp(x[key]) for _,_,x,_ in subset})==1
        mismatch=[]
        for name in METHODS:
            if len({tuple(x['answers'][name]['tokens']) for _,_,x,_ in subset})!=1:
                mismatch.append(name)
        duplicate.append(dict(rows=bucket,token_changes=mismatch))
    # Only now inspect which page is designated and whether reference lists agree.
    for c in duplicate:
        subset=[all_rows[j] for j in c['rows']]
        c.update(distinct_annotations=len({q['page'] for *_,q in subset}),
                 distinct_reference_lists=len({tuple(q['labels']) for *_,q in subset}))
    size=Counter(len(p['galleries']) for p in parts)
    return dict(records=len(all_rows),groups=len(parts),ordered_pairs=len(ordered),doc_ids=len(docs),
                distinct_pages=len(pages),signatures=len(classes),duplicates=duplicate,
                distinct_questions=len({s[1] for _,s,_,_ in all_rows}),
                gallery_counts={str(k):v for k,v in sorted(size.items())},
                development=dict(groups=len(dev),annotation_beyond_two=sum(t['row']['page']>=2 for t in dev)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    opts=parser.parse_args()
    data=reconstruct(opts.work)
    store_grade(data,opts.work/'graded'/'execution'/'repeats.json.gz')
    print(json.dumps(data,indent=2))


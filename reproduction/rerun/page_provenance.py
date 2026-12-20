"""Check MP-DocVQA page order, labels, images and text against all pinned Parquet rows.

Only aggregate results and checksums are printed. This is independent of the index builder.
"""
from ast import literal_eval
import argparse
from collections import Counter
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re
import pyarrow.parquet as pq


def digest(x):
    return sha256(x if isinstance(x,bytes) else x.encode('utf-8')).hexdigest()


def check(work):
    if not __debug__:
        raise RuntimeError('run without -O')
    spec = json.loads(Path(__file__).with_name('inputs.json').read_bytes())['mp']
    data = (work/'mp_data/index.json').read_bytes()
    flags = (work/'mp_flags/index.json').read_bytes()
    index = json.loads(data)
    flag = json.loads(flags)
    assert flag['index'] == digest(data)
    assert index['dataset']['revision'] == spec['revision']
    assert index['dataset']['repo'] == spec['repo']
    assert set(spec['files'])==set(index['dataset']['files']) and len(spec['files'])==29
    items = {r['qid']:r for r in index['rows']}
    assert len(items)==len(index['rows'])==5187 and set(items)==set(flag['flags'])
    vocab = set('first second previous next left right top bottom page pages sheet sheets'.split())
    assert vocab==set(flag['words'])
    root = work/'assets'/spec['repo']/spec['revision']
    counts, seen = Counter(), set()
    for file, metadata in spec['files'].items():
        path = root/file
        assert path.stat().st_size == metadata['size']
        with path.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==metadata['sha256']
        counts['shards'] += 1
        raw = pq.ParquetFile(path)
        row_id = 0
        for batch in raw.iter_batches(batch_size=11,use_threads=False):
            for i in range(len(batch)):
                def field(k):
                    return batch.column(k)[i].as_py()
                key = field('questionId')
                assert field('data_split')=='val' and key not in seen
                seen.add(key)
                item = items[key]
                assert item['file']==file and item['index']==row_id
                assert item['doc']==digest(field('doc_id'))
                answers = literal_eval(field('answers'))
                assert isinstance(answers,list) and answers and answers==item['labels']
                pages = literal_eval(field('page_ids'))
                assert len(pages)==item['n']==len(item['pages'])
                assert list(map(digest,pages))==item['page_ids']
                page = int(field('answer_page_idx'))
                assert page==item['page'] and 0<=page<len(pages)
                text = field('question')
                assert digest(text)==item['qsha']==flag['flags'][key]['qsha']
                assert len(text)==item['qlen']
                hits = vocab.intersection(re.findall(r'\w+',text.casefold()))
                assert sorted(hits)==flag['flags'][key]['flags']
                counts['rows'] += 1
                counts['two_page_rows'] += int(item['n']==2)
                counts['answer_variants'] += len(answers)
                counts['rows_with_position_words'] += int(bool(hits))
                for j in range(20):
                    blob = (field('image_'+str(j+1)) or {}).get('bytes')
                    if j < len(pages):
                        assert blob and digest(blob)==item['pages'][j]
                        counts['image_occurrences'] += 1
                    else:
                        assert not blob
                row_id += 1
        assert row_id==raw.metadata.num_rows
    assert seen==set(items) and counts['two_page_rows']==940
    return dict(counts=dict(counts),index_sha256=digest(data),flag_index_sha256=digest(flags),
                revision=spec['revision'],script_sha256=digest(Path(__file__).read_bytes()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    print(json.dumps(check(parser.parse_args().work),sort_keys=True))

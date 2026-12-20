"""Independent flag checks on validation question strings, without retaining the strings."""
from pathlib import Path
from hashlib import sha256
import os,re,json
import pyarrow.parquet as pq
from mp_public import DB,ROOT,valid
def digest(x):return sha256(x).hexdigest()
def main():
    assert os.getenv('HF_HUB_OFFLINE')=='1'
    os.umask(0o077)
    index=Path('mp_data/index.json')
    raw=json.loads(index.read_bytes())
    assert raw['dataset']==DB
    words=('page','pages','sheet','sheets','first','second','previous','next','top','bottom','left','right')
    compiled={s:re.compile(r'(?<!\w)'+s+r'(?!\w)') for s in words}
    lookup={}
    for name in DB['files']:
        loc=ROOT/name;assert valid(loc,DB['files'][name])
        body=pq.ParquetFile(loc).read(columns=['questionId','question'],use_threads=False)
        for i,q in enumerate(body.to_pylist()):
            key=q['questionId']
            assert key not in lookup
            lookup[key]=(name,i,q['question'])
    assert len(lookup)==len(raw['rows'])==5187
    flags={}
    for row in raw['rows']:
        file,i,q=lookup[row['qid']]
        assert (file,i)==(row['file'],row['index'])
        assert digest(q.encode())==row['qsha']
        flags[row['qid']]=dict(qsha=row['qsha'],flags=sorted(t for t,v in compiled.items() if v.search(q.casefold())))
    dest=Path('mp_flags');dest.mkdir()
    obj=dict(flags=flags,index=digest(index.read_bytes()),words=words,script=digest(Path(__file__).read_bytes()))
    with (dest/'index.json').open('x') as f:json.dump(obj,f,allow_nan=False)
    print('checked',len(flags));print('COMPLETE')
if __name__=='__main__':main()

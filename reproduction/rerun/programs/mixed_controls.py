"""Numerical criteria for a second, development-only examination of one 7B gallery."""
from hashlib import sha256
from itertools import product
import json,math,re

CONTROL='mixed_7b_matched_math'
REFS=('split','triple','three_math','combined','combined_math')
MATH=('three_math','combined_math')
EXTRA=('mixed_diagnosis.py','mixed_controls.py','mixed_dual.py','mixed_dual_run.py')
COORDS=list(product(range(2),range(4),(96,384),('SS','SG','GS','GG')))
INITIAL_FAILURES={'triple':[(0,0,96,'SG',2)],'combined':[(0,3,384,'GG',0)]}
INITIAL_FIRST={'triple':[(1,1,384,'GG',1),(1,3,96,'SG',0)],'three_math':[],
               'combined':[(1,0,96,'GS',0)],
               'combined_math':[(1,0,96,'GS',0),(1,2,96,'SS',0),(1,3,96,'SG',0)]}


def digest(d):
    b=(json.dumps(d,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n').encode()
    return sha256(b).hexdigest()


def coords(row):return (row['f'],row['j'],row['k'],row['tag'])


def test_rows(measures):
    """A failure of either default cosine check remains a failure."""
    assert set(measures)==set(REFS[1:])
    choice=None
    for name,rows in measures.items():
        assert len(rows)==3
        ids=[]
        for r in rows:
            assert set(r)=={'first','max_abs','cos'} and len(r['first'])==2
            a,b=r['first']
            ids.append(a)
            assert type(a)==type(b)==int and 0<=a<152064 and 0<=b<152064
            assert type(r['cos'])==float and -1.00002<r['cos']<1.00002
            assert type(r['max_abs'])==float and 0<=r['max_abs']<math.inf
            if name in MATH:assert r['cos']>.99
            if name=='three_math' or r['cos']<=.99:assert a==b
        if choice is None:choice=ids
        else:assert choice==ids


def context(reference):
    q={name:reference['tests']['split-'+name] for name in REFS[1:]}
    test_rows(q)
    return dict(point=list(coords(reference)),x=reference['x'],positions=reference['positions'],
                hashes=reference['hashes'],tests=q)


def require_match(record,reference,point):
    assert tuple(point)==coords(reference)
    expected=context(reference)
    assert record==expected
    assert set(record['hashes'])==set(REFS)
    for h in (record['x'],record['positions'],*record['hashes'].values()):
        assert re.fullmatch('[a-f0-9]{64}',h)
    test_rows(record['tests'])


def preflight(spec,d):
    assert spec['model']=='7b' and spec['smoke'] is True and spec['split']=='dev'
    assert spec['dataset']=='cord' and spec['source']=='ezsm7' and spec['blocks']==1 and spec['questions']==8
    assert spec['backend']=='math' and spec['direct_backend']=='default_sdpa'
    assert spec['development_control']==CONTROL and spec['diagnostic']==digest(d)
    assert d.keys()=={'records','versions','sources','parents'}
    assert d['versions']==spec['versions'] and d['parents']==spec['parents']
    assert d['sources'].items()<=spec['sources'].items() and EXTRA[0] in d['sources']
    assert set(spec['sources'])-set(d['sources'])==set(EXTRA[1:])
    assert len(d['records'])==len(COORDS)==64
    flagged={'triple':[],'combined':[]}
    disagreements={k:[] for k in REFS[1:]}
    result={}
    for point,ref in zip(COORDS,d['records'],strict=True):
        row=context(ref)
        require_match(row,ref,point)
        for name,triplet in row['tests'].items():
            for i,r in enumerate(triplet):
                if r['cos']<=.99:flagged[name].append((*point,i))
                if r['first'][0]!=r['first'][1]:disagreements[name].append((*point,i))
        result[point]=ref
    # Pin the numerical events of the recorded development run. A new profile requires inspection.
    assert flagged==INITIAL_FAILURES and disagreements==INITIAL_FIRST
    return result


def contract(evidence,name):
    records=evidence['tests'][name]
    return dict(cos=[z['cos'] for z in records],top=[z['first'][0]==z['first'][1] for z in records])


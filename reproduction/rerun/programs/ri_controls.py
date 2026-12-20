"""Frozen diagnostic and exact all-pairs checks for the amended 7B RI development invocation."""
from itertools import product,combinations
from mixed_controls import REFS,digest,test_rows

LABEL='ri7_dev_both_math_references'
INITIAL='6a32b7eff7ece41c9008a9fff2d8dcbcee64ec98adbceb74a7b78522286e750b'
DSET='8145583e452be4f3893e6115423d5f78c2240f9b4ffa573cd989302d9f74bd8d'
PARTIAL='76eb043b59e98dc109f8a6455b1de4ebd349087ccec7d7dd655c45ee5a0e1558'
EXTRA=('ri_diagnosis.py','ri_controls.py','ri_dual_pack.py','ri_dual_run.py')
POINTS=list(product(range(2),range(4),(96,384)))
NAMES=[a+'-'+b for a,b in combinations(REFS,2)]


def original(spec):
    src=dict(spec)
    assert src.pop('development_control')==LABEL and src.pop('diagnostic')==DSET
    assert src.pop('base_spec')==INITIAL
    src['sources']=dict(src['sources'])
    for name in EXTRA:del src['sources'][name]
    assert digest(src)==INITIAL
    return src


def signed(ref):
    return {k:ref[k] for k in ('x','positions','hashes','tests')}


def validate(x,ref,point):
    assert len(point)==3 and tuple(point)==(ref['f'],ref['j'],ref['k'])
    assert x==signed(ref) and set(x['hashes'])==set(REFS)
    assert set(x['tests'])==set(NAMES)
    tests={key:x['tests']['split-'+key] for key in REFS[1:]}
    test_rows(tests)
    assert all(u['cos']>.99 for u in tests['triple'])
    assert len(x['tests'])==10 and all(len(z)==3 for z in x['tests'].values())


def form(x,name):
    rows=x['tests']['split-'+name]
    return dict(cos=[r['cos'] for r in rows],top=[r['first'][0]==r['first'][1] for r in rows])


def preflight(spec,diag):
    if not __debug__:raise RuntimeError('enable assertions')
    base=original(spec)
    assert base['model']=='7b' and base['split']=='dev' and base['source']=='mxsm7'
    assert base['blocks']==1 and base['questions']==16 and base['smoke']
    assert digest(diag)==DSET and diag['versions']==spec['versions']
    assert diag['spec']==INITIAL and diag['program']==spec['sources'][EXTRA[0]]
    index={};failed=[];different=[]
    for pt,v in zip(POINTS,diag['records'],strict=True):
        x=signed(v)
        validate(x,v,pt)
        index[pt]=v
        for name in REFS[1:]:
            for j,r in enumerate(x['tests']['split-'+name]):
                if r['cos']<=.99:failed.append([name,*pt,j])
                if r['first'][0]!=r['first'][1]:different.append([name,*pt,j])
    assert failed==[['combined',0,0,384,2]]
    assert different==[['triple',0,2,384,1],['combined',0,3,96,1],['combined_math',0,3,96,1]]
    return index

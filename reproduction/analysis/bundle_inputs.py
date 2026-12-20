"""Bind the auxiliary 576-site answer records to the ordinary two-page grades."""
from . import same_page_inputs as a, execution as ex, reserved, rate_limits, preview_width

FILE='bundle_checks.json.gz'
PATHS=('3.split','7.split','3.single')
FLAGS=('score','exact','cap','tie')
SEAL=a.link


def parents(root):
    signed=SEAL.check(root)['ordered']
    refs={k:signed[k] for k in SEAL.FILES[:4]}
    for name in (a.FILE,reserved.NAME):
        refs[name]=SEAL.digest(SEAL.read(root/name))
    return refs


def call(row,j):
    z={k:row[k][j] for k in FLAGS}
    assert .5<=z['score']<=1 or z['score']==0
    assert z['exact']==int(z['score']==1) and z['cap'] in (0,1) and z['tie'] in (0,1)
    return z


def collect(root,pages):
    pm=preview_width.read(root/'preview/pweval3.json.gz')['examples']
    columns={m:rate_limits.read(root/'limits'/('kdeval'+m+'.json.gz'))['examples'] for m in '37'}
    split=rate_limits.lookup('n3','B',0)
    assert split==14 and rate_limits.lookup('n3','B',1)==split
    z,pa,_=reserved.inputs(root)
    _,literal=reserved.apply(z,pa,SEAL.read(root/reserved.NAME))
    index=ex.ARMS.index('B576')
    normal=[];others=[];cost=[]
    assert len(pages['rows'])==len(pa['rows'])==834
    for i,(r,q,v,t) in enumerate(zip(pages['rows'],pm,pa['rows'],literal['rows'],strict=True)):
        assert q['group']==v['group']==t['group']==r['group']
        assert q['large']==r['large'] and q['small']==r['small'] and q['annotated']==r['target']
        base={}
        for m,rows in columns.items():
            b=rows[i]
            assert (b['group'],b['slot'],b['annotated'])==(r['group'],r['large'],r['target'])
            base[m+'.split']=call(b,split)
        assert call(v['prior'],index)==base['3.split']
        base['3.single']=call(v['live'],index)
        normal.append(base)
        others.append({'3.split':call(t['prior'],index),'3.single':call(t['live'],index)})
        cost.append(q['extra_text'])
    for pair in pages['duplicates']:
        u,v=pair
        assert cost[u]==cost[v]
    return normal,others,cost


def validate(info,pages,root):
    assert info['version']==1 and info['parents']==parents(root) and info['records']==834
    assert set(info)=={'version','parents','records','auxiliary','duplicate_text','prefixes'}
    assert set(info['auxiliary'])==set(PATHS)
    nrows,others,cost=collect(root,pages)
    changes=[]
    for k in PATHS:
        col=info['auxiliary'][k]
        assert col['calls']==834 and len(col['changes'])<=col['reserved']<=col['calls']
        assert col['ties']==sum(v[k]['tie'] for v in nrows)
        assert col['caps']==sum(v[k]['cap'] for v in nrows)
        assert col['half']==sum(v[k]['score']==.5 for v in nrows)
        assert col['length32']>=col['caps']
        seq=col['changes']
        assert [u for u,v in seq]==sorted({u for u,v in seq})
        for i,x in seq:
            assert 0<=i<834 and .5<=x<=1 and nrows[i][k]['score']==nrows[i][k]['exact']==0
            changes.append((i,k,x))
    revised=[{k:v.copy() for k,v in row.items()} for row in nrows]
    for i,k,x in changes:revised[i][k].update(score=x,exact=int(x==1.))
    for row,known in zip(revised,others,strict=True):
        assert all(row[k]==v for k,v in known.items())
    assert len(info['duplicate_text'])==len(pages['duplicates'])==3
    for flags,pair in zip(info['duplicate_text'],pages['duplicates'],strict=True):
        assert set(flags)==set(PATHS) and all(type(v) is bool for v in flags.values())
        assert len(pair)==2
    assert set(info['prefixes'])==set(a.MODELS)
    for m,p in info['prefixes'].items():
        assert p['galleries']==184 and p['instances']==834 and p['lengths']==[384,768]
        assert p['per_page']==(405 if m=='s' else 768)
        assert min(p['bank_bytes'])>0 and len(p['bank_bytes'])==2
    return nrows,revised,cost


def read(root=a.DATA):
    if not __debug__:raise RuntimeError('assertions required')
    pages=a.read(root)
    info=SEAL.read(root/FILE)
    return pages,info,validate(info,pages,root)

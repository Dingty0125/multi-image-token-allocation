"""Release only anonymous grades, numerical flags and equivalence classes for diagonal replay."""
from collections import Counter
from . import location_inputs as src

DATA=src.DATA
MODELS=src.MODELS
NATIVE=('ratio1','b384','ratio0')
DIAG=(0,4,8)
CHANGES=('first','tokens','text','length','termination','margin','gaps','top')


def folder(root,m):
    assert m in MODELS
    return root/'arrival'/('cheval'+m+'.json.gz')


def verify(row,base):
    assert set(row)=={'masks','records'} and len(row['records'])==len(base)==4
    out=Counter()
    masks=row['masks']
    assert list(sorted(masks))==sorted(NATIVE)
    for k,c in zip(NATIVE,(48,192,336),strict=True):
        b=masks[k]
        assert len(b)==384 and all(j in '0123456789abcdef' for j in b)
        s=int(b,16)
        assert (s%(1<<768)).bit_count()==c and (s>>768).bit_count()==384-c
    for i in range(2):
        a,b,c=[(int(masks[k],16)>>(768*i))%(1<<768) for k in NATIVE[::1-2*i]]
        assert a&b==a and b&c==b
    for q,old in zip(row['records'],base,strict=True):
        assert set(q)=={'reader_text','calls','drift','equivalence'}
        assert q['reader_text']==old['reader_text']
        v=q['calls']
        assert len(v)==9 and len(q['drift'])==3
        for t in v:
            src.page.known.graded(t)
            out.update(src.page.known.diagnostic(t))
        originals=[old['calls'][k][0] for k in NATIVE]
        values=q['equivalence']
        assert len(values)==12
        src.equality(values)
        seen={}
        for a,z in zip(values,v+originals,strict=True):assert seen.setdefault(a,z[:2])==z[:2]
        for j,(u,x,y) in enumerate(zip(DIAG,originals,q['drift'],strict=True)):
            t=v[u]
            assert len(y)==len(CHANGES) and all(type(r) is int and r in (0,1) for r in y)
            assert y[2]==(values[u]!=values[9+j])
            assert y[3]==(x[2]!=t[2]) and y[4]==(x[3]!=t[3])
            assert not any(y[n] for n in (0,2,3,4)) or y[1]
            assert not y[5] or y[6]
            assert not (x[4]!=t[4]) or y[5]
            assert not (x[5]!=t[5]) or y[6]
            out.update({'anchor_'+k:n for k,n in zip(CHANGES,y,strict=True)})
            out.update(anchors=1,anchor_score=int(x[0]!=t[0]),anchor_literal=int(x[1]!=t[1]))
    return out


def validate(obj,m,base,picker):
    assert set(obj)=={'version','key','reader','selector','order','axes','changes','rows'}
    assert obj['version']==1 and obj['key']=='cheval'+m
    assert obj['reader']==src.page.digest(base) and obj['selector']==src.page.digest(picker)
    assert obj['axes']==[48,192,336] and obj['changes']==list(CHANGES)
    assert obj['order']==base['order']==picker['order']
    assert len(obj['rows'])==len(base['rows'])==238
    tally=Counter()
    for q,b in zip(obj['rows'],base['rows'],strict=True):
        tally.update(verify(q,b))
    assert tally['calls']==8568 and tally['anchors']==2856
    return dict(tally)


def read(root=DATA):
    assert __debug__
    records={};meta={};original={}
    source=None
    for m in MODELS:
        old,picker=src.prior(root,m)
        if source is not None:assert source==picker
        source=picker
        obj=src.read_file(folder(root,m))
        meta[m]=validate(obj,m,old,picker)
        records[m]=obj['rows']
        original[m]=old['rows']
    return src.page.selectors(source,'window'),records,meta,original

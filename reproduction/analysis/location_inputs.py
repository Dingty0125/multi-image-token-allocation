"""Check the anonymous per-display location records against the paired saliency runs."""
from collections import Counter
from . import arrival_inputs as page
from . import location_policy as policy

MODELS=('3','7')
PAGES='window'
DATA=page.DATA
read_file=page.known.pages.link.read


def folder(root,m):
    assert m in MODELS
    return root/'arrival'/('pleval'+m+'.json.gz')


def bits(indices):
    assert indices==sorted(set(indices)) and len(indices)==384 and 0<=indices[0]<=indices[-1]<1536
    return format(sum(1<<i for i in indices),'0384x')


def decode(masks):
    assert set(masks)==set(policy.COLUMNS)
    out={}
    for k,s in masks.items():
        assert len(s)==384 and all(t in '0123456789abcdef' for t in s)
        v=out[k]=int(s,16)
        pair=policy.SIZES[k.split('.')[-1]]
        assert ((v%(1<<768)).bit_count(),(v>>768).bit_count())==pair
    for prefix in ('',*(f'r{i}.' for i in range(4))):
        for slot in range(2):
            p=out[prefix+'ratio'+str(slot)]
            q=out[prefix+'b384']
            t=out[prefix+'ratio'+str(1-slot)]
            a,b,c=[(k>>(768*slot))%(1<<768) for k in (p,q,t)]
            assert a&b==b and b&c==c
    return out


def equality(seq):
    labels={}
    for k in seq:
        assert type(k) is int and k>=0 and labels.setdefault(k,len(labels))==k
    return len(labels)


def verify_display(row,previous):
    assert set(row)=={'masks','sets','users','records'}
    outcomes=row['records']
    assert len(row['sets'])==len(row['users'])==len(outcomes)==len(previous)==4
    counts=Counter()
    masks=decode(row['masks'])
    counts.update(unique_masks=len(set(masks.values())),displays=1,
                  distinct_users=equality(row['users']),distinct_sets=equality(row['sets']))
    counts['distinct_ri_equal']=len({masks[f'r{i}.b384'] for i in range(4)})
    for i,(r,old) in enumerate(zip(outcomes,previous,strict=True)):
        assert set(r)=={'calls','strings','reader_text'}
        assert type(r['reader_text']) is int and r['reader_text']==old['reader_text']
        assert set(r['calls'])==set(r['strings'])==set(masks)
        equality([r['strings'][k] for k in policy.COLUMNS])
        seen={};graded={}
        for k in policy.COLUMNS:
            val=r['calls'][k]
            page.known.graded(val)
            counts.update(page.known.diagnostic(val))
            counts.update(reader_text=r['reader_text'],visual=384,stop32=int(val[2]==32 and not val[3]))
            t=r['strings'][k]
            # A common string and question have a common grade, including literal conventions.
            assert graded.setdefault(t,val[:2])==val[:2]
            assert seen.setdefault(masks[k],(val,t))==(val,t)
            if k in policy.SIZES:
                assert old['calls'][k]==[val]
                counts['anchors']+=1
        for j in range(i):
            if row['users'][i]==row['users'][j]:
                assert row['sets'][i]==row['sets'][j]
                assert r['strings']==outcomes[j]['strings']
                for k in masks:assert r['calls'][k][2:]==outcomes[j]['calls'][k][2:]
            if row['sets'][i]==row['sets'][j]:
                assert all(masks[f'r{i}.'+key]==masks[f'r{j}.'+key] for key in policy.SIZES)
    return counts


def validate(obj,m,base,picker):
    assert set(obj)=={'version','key','reader','selector','order','columns','rows'}
    assert obj['version']==1 and obj['key']=='pleval'+m
    assert obj['reader']==page.digest(base) and obj['selector']==page.digest(picker)
    assert obj['order']==base['order']==picker['order'] and obj['columns']==list(policy.COLUMNS)
    assert len(obj['rows'])==len(base['rows'])==238
    tally=Counter()
    for j,(row,b) in enumerate(zip(obj['rows'],base['rows'],strict=True)):
        tally.update(verify_display(row,b))
        if j%2:
            for k in ('sets','users'):assert row[k]==obj['rows'][j-1][k]
    assert tally['calls']==14280 and tally['anchors']==2856
    assert tally['stop32']+tally['cap']==tally['length32']
    return dict(tally)


def prior(root,m):
    picker=read_file(page.folder(root,'aoweval3'))
    old=read_file(page.folder(root,'arweval'+m))
    page.single_reader(old,PAGES,m,picker)
    return old,picker


def read(root=DATA):
    if not __debug__:raise RuntimeError('assertions required')
    records={};meta={}
    source=None
    for m in MODELS:
        old,picker=prior(root,m)
        if source is not None:assert source==picker
        source=picker
        obj=read_file(folder(root,m))
        meta[m]=validate(obj,m,old,picker)
        records[m]=obj['rows']
    return page.selectors(source,PAGES),records,meta

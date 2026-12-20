"""Sharp sample bounds for the own-to-other margin and the matched partner contrast."""
from fractions import Fraction as F
from hashlib import sha256
import argparse,json
from . import transfer_data as d
from .transfer_frontier import envelope

def number(x):
    return dict(value=float(x),exact=str(x))


def sign(lo,hi):
    assert lo<=hi
    if lo>0:return 'positive'
    if hi<0:return 'negative'
    if lo==hi:return 'zero'
    if lo==0:return 'nonnegative'
    if hi==0:return 'nonpositive'
    return 'both'


def category(obj,target,mode):
    x,y=[obj[k]['limits'][target][mode] for k in ('lower','upper')]
    if x is None:
        assert y is None
        return 'infeasible'
    return sign(F(x['value_exact']),F(y['value_exact']))


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def solve(rows,key,floors,book):
    candidates=[[(x[0],d.transform(x,key)) for x in r] for r in rows]
    shape=envelope(candidates,floors,True)
    def save(entry):
        if entry is None:return
        assignment=entry.pop('witness')
        identity=entry['sha256']
        assert digest(assignment)==identity
        extra=assignment['extra']
        if extra:extra=(int(extra[0]),int(extra[1]),F(extra[2]))
        z=d.evaluate(rows,assignment['slots'],extra)
        assert z[0]==F(entry['c_exact']) and d.transform(z,key)==F(entry['value_exact'])
        certificate=dict(witness=assignment,other=str(z[1]),contrast=str(z[3]))
        marker=digest(certificate)
        assert book.setdefault(marker,certificate)==certificate
        entry['record']=marker
        entry['other']=float(z[1])
    for side in ('lower','upper'):
        collection=shape[side]
        save(collection['last'])
        for name,items in collection['limits'].items():
            for mode,r in items.items():
                save(r)
                if r is not None:
                    value=F(r['c_exact'])
                    assert value>=floors[name] and (mode!='exact' or value==floors[name])
            if items['floor'] is not None:
                forced=(F(items['floor']['value_exact'])>0 if side=='lower' else F(items['floor']['value_exact'])<0)
                last=collection['last']
                assert forced==(last is None or F(last['c_exact'])<floors[name])
    shape['signs']={name:{k:category(shape,name,k) for k in ('exact','floor')} for name in floors}
    return shape


def single(views,keys,book,*,labels,equal=False,null=False,cell=None,metric=None,paired=False):
    entries,chosen,p=d.table(views,cell=cell,metric=metric,equal=equal,null=null,paired=paired)
    assert labels==(cell is None)
    assert not null or keys==('J0',)
    true_z=sum(r[0][2] for r in entries)
    z=None if null or keys==('J0',) else true_z
    floors={'80':d.FLOOR} if labels else {}
    result=dict(n=len(entries),actions=sum(map(len,entries)),p=number(p),
                uniform=None if z is None else number(z),equal_gallery=equal,null=null)
    if chosen:
        point=d.evaluate(entries,chosen)
        c,o,baseline,delta=point
        assert baseline==true_z
        if labels:assert abs(o-p)<=1-c
        result['actual']=dict(C=number(c),O=number(o),offsets={k:number(d.transform(point,k)) for k in keys})
        floors['actual']=c
    assert floors
    result['floors']={k:number(f) for k,f in floors.items()}
    result['bounds']={}
    for k in keys:
        obj=solve(entries,k,floors,book)
        for name,f in floors.items():
            lo,hi=[obj[a]['limits'][name] for a in ('lower','upper')]
            if name=='actual':
                observed=F(result['actual']['offsets'][k]['exact'])
                for mode in ('exact','floor'):
                    assert F(lo[mode]['value_exact'])<=observed<=F(hi[mode]['value_exact'])
            obj['signs'][name]['above']=True if k=='H-M' else f>(z if k=='J' else 0)
            if labels and k!='H-M' and lo['floor'] is not None:
                penalty=z if k=='J' else F(0)
                lower=2*p-2+f-penalty
                upper=2*p+2-3*f-penalty
                assert lower<=F(lo['floor']['value_exact'])<=F(hi['floor']['value_exact'])<=upper
                obj['signs'][name].update(cheap=sign(lower,upper),cheap_lower=number(lower),cheap_upper=number(upper))
        result['bounds'][k]=obj
    return result


def labels(panel,views,book):
    external=panel.startswith('external')
    out={}
    for null in (False,True):
        for equal in ([False] if external else [False,True]):
            key=('gallery' if equal else 'original')+('.null' if null else '.listed')
            obj=single(views,('J0',) if external or null else ('J0','J'),book,labels=True,null=null,equal=equal)
            out[key]=obj
    lower=out['original.listed']['bounds']['J0']['signs']['80']['floor']
    relaxed=out['original.null']['bounds']['J0']['signs']['80']['floor']
    return dict(variants=out,listed=lower,relaxed=relaxed)


def label_report(data):
    assert data['version']==1 and set(data['panels'])==set(d.PANELS)|{'long_sub','external_sub'}
    out={}
    book={}
    for panel in (*d.PANELS,'long_sub','external_sub'):
        views=data['panels'][panel]
        out[panel]=labels(panel,views,book)
        if panel=='external_fractional':assert out[panel]==out['external']
    predictions={k:out[k]['relaxed' if k=='external' else 'listed']==('negative' if k=='external' else 'positive')
                 for k in ('double','triple','long','external')}
    return dict(panels=out,predictions=predictions,audit=data['audit']),book


def answer_report(panel,views):
    paired=panel=='window'
    keys=('J','H-M') if paired else ('J',)
    book={}
    labels=single(views,('J','J0'),book,labels=True)
    items={}
    for metric in d.METRICS:
        items[metric]={}
        for cell in d.CELLS:
            out=single(views,keys,book,cell=cell,metric=metric,labels=False,paired=paired)
            items[metric]['.'.join(cell)]=out
    return dict(primary='default.score',panel=panel,cells=items,localization=labels),book


def report(part,root=d.arrivals.DATA):
    if part=='labels':
        obj=d.arrivals.known.pages.link.read(root/'transfer'/'annotations.json.gz')
        return label_report(obj)
    return answer_report(part,d.loaded(part,root))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=('labels',*d.INPUTS))
    p.add_argument('--record')
    flags=p.parse_args()
    result,records=report(flags.part)
    answer=records[flags.record] if flags.record else result
    print(json.dumps(answer,indent=2,allow_nan=False))

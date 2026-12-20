"""Check the four nine-choice sets in the selected paired observation."""
import json,gzip,math
from . import matched_controls as mc

LOCATION=mc.obs.r.switches.PATH/'selected-answers.json.gz'


def read():
    return json.loads(gzip.decompress(LOCATION.read_bytes()))


def check(data):
    witnesses={m:mc.strict_examples(m) for m in '37'}
    candidates=[(reader,k,d,i) for reader,v in witnesses.items() for k,gd in v.items()
                for d,group in gd.items() for i in group['rows']]
    assert candidates==[('3','fixed','forward',1257)]
    x=read()
    assert x==data and x['m']=='3B' and x['row']==1257
    j=x['row']
    src=mc.strength.read(mc.strength.DATA/'skytrain3.json.gz')['examples'][j]
    assert src['slot']==src['annotated'] and not src['same_total']
    cols=mc.strength.columns()
    keys=[k for t in ('f1','n4') for k in mc.columns(t,src['slot'],9)]
    assert len(keys)==len(set(keys))==36
    for kind in ('answers','token_classes'):mc.obs.validate(x[kind],36)
    assert x['answers']==x['token_classes']
    for k,m,d in zip(keys,x['marks'],x['measurements'],strict=True):
        i=cols.index(k)
        exact,cap,gap=d
        assert m in (1,2) and exact==src['exact'][i] and src['score'][i]==(m==1)
        assert cap==src['cap'][i]==0 and math.isfinite(gap) and gap>0 and src['any_tie'][i]==0
    ords=[0,2,10,1,18,20,28,19]
    pattern=[0,0,1,1,0,1,0,1]
    assert [x['token_classes'][i] for i in ords]==pattern
    assert [x['measurements'][i][0] for i in ords]==pattern
    assert [x['marks'][i] for i in ords]==[2-b for b in pattern]
    info={}
    for start,width in [(0,'96'),(18,'384')]:
        for arm,col in [('M',2),('C',10)]:
            indices=[start]+list(range(start+col,start+col+8))
            seq=[x['token_classes'][i] for i in indices]
            if (start==0)==(arm=='M'):assert seq==[0]*9
            info[width+arm]=dict(actions=9,sequence=seq,other_id=seq.count(0),target_id=seq.count(1),
                         numeric=sum(x['marks'][i]==1 for i in indices),
                         exact=sum(x['measurements'][i][0] for i in indices),
                         gap=min(x['measurements'][i][2] for i in indices))
    return dict(views=witnesses,actions=len(keys),ids=len(set(x['token_classes'])),
          lower_gap=min(z[-1] for z in x['measurements']),sets=info)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps(check(read()),indent=2))

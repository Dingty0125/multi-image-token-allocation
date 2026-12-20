"""Expected effort for the complete audit versus probing, in units of 384 visual appearances."""
from functools import lru_cache
from math import floor,ceil
import numpy as np
from .orientation import near
from .switch_sampling import union,BUDGETS

FRACTIONS=(.25,.5,1.)


def fees(a,p):
    """Marginal inclusion probabilities of individual answer and selection calls per probe."""
    columns=a['selection']
    selectors=np.bincount(columns.ravel(),weights=np.repeat(p,columns.shape[1]),minlength=len(a['texts']))
    readers=np.bincount(a['query'],weights=p[a['probe']],minlength=len(a['own']))
    near(selectors.sum(),columns.shape[1])
    assert np.all((selectors>=0)&(selectors<=1.+1.e-12))
    assert np.all((readers>=0)&(readers<=1.+1.e-12))
    return selectors,readers


def effort(selectors,readers,mode,cells):
    """The uniform law can sample without screening. Prepayment covers C and all long prompts."""
    assert mode in ('screen','lazy','given_C')
    setup=len(selectors) if mode=='screen' else 0
    slope=float(cells*readers.sum()+(selectors.sum() if mode=='lazy' else 0.))
    @lru_cache(None)
    def price(d,cached):
        assert d>=1
        if cached:
            selectors_paid=union(selectors,d) if mode=='lazy' else 0.
            return setup+cells*union(readers,d)+selectors_paid
        return setup+slope*d
    return setup,slope,price


def mixture(target,price,cached):
    """Independent randomization between two successive positive sample counts."""
    budget=float(target)
    first=price(1,cached)
    if first>budget+1.e-10:return None
    lo=1
    while price(2*lo,cached)<=budget:
        lo*=2
        if lo>=2**40:raise ArithmeticError('budget above effective support')
    hi=2*lo
    while hi-lo>1:
        mid=(lo+hi)//2
        if price(mid,cached)<=budget:lo=mid
        else:hi=mid
    bottom=price(lo,cached)
    top=price(hi,cached)
    prob=max(0.,(budget-bottom)/(top-bottom))
    assert 0<=prob<=1
    near(bottom+prob*(top-bottom),budget)
    return dict(low=lo,high=hi,probability_high=prob,expected_calls=budget,
                mse_factor=(1-prob)/lo+prob/hi)


def budgets(a,p,mode,cells):
    selectors,readers=fees(a,p)
    if mode=='given_C':readers=readers[~a['own']]
    setup,slope,price=effort(selectors,readers,mode,cells)
    exact=(0 if mode=='given_C' else len(selectors))+cells*int(np.count_nonzero(readers))
    assert cells in (1,6)
    threshold=1 if not slope else max(1,ceil((exact-setup)/slope-1.e-12))
    if threshold:
        assert price(threshold,False)>=exact-1.e-9
        if threshold>1:assert price(threshold-1,False)<exact+1.e-9
    fixed={}
    for k in BUDGETS:
        nom,cache=price(k,False),price(k,True)
        assert cache<=exact+1.e-9 and cache<=nom+1.e-9
        fixed[str(k)]=dict(calls=nom,cached=cache,exact_no_more=exact<=nom+1.e-10)
    matched={}
    for f in FRACTIONS:
        target=exact*f
        if target==exact:
            matched[str(f)]=dict(exhaustive=True,expected_calls=target,mse_factor=0.)
        else:
            matched[str(f)]={name:mixture(target,price,k) for name,k in [('direct',False),('cached',True)]}
    return dict(prepaid=len(selectors)*(1+cells) if mode=='given_C' else 0,
                exact=exact,setup=setup,per_draw=slope,threshold=threshold,fixed=fixed,matched=matched)


def resources(contents,a,pages):
    """One reader table per distinct input and display. This is separate from the deployment ledger."""
    result={}
    for _,tables,_,_,_ in contents:
        for cell in tables:result.setdefault(cell,dict(generated=[],reader_text=[]))
        for cell,(_,lengths,_,prompts,_,_) in tables.items():
            result[cell]['generated'].extend(lengths[:,:,:pages].ravel().tolist())
            result[cell]['reader_text'].extend(np.repeat(prompts.ravel(),pages).tolist())
    count=len(a['own'])
    for c,row in result.items():
        for k,arr in row.items():
            assert len(arr)==count
            row[k]=np.asarray(arr)
    return result


def chances(call_prob,d):
    assert d>=1
    t=np.minimum(call_prob,1.)
    x=np.ones_like(t,dtype=float)
    ok=t<1
    x[ok]=-np.expm1(d*np.log1p(-t[ok]))
    near(x.sum(),union(t,d))
    return x


def bill(a,reads,select,table,pages):
    amount=float(select.sum())
    answers=float(reads.sum())
    return dict(selectors=amount,selector_text=float(a['texts']@select),selector_rows=pages*amount,
                selector_visual=384*amount,reads=answers,reader_visual=384*answers,
                by_cell={c:{k:float(v@reads) for k,v in row.items()} for c,row in table.items()},
                all_cells=384*(amount+len(table)*answers),one_cell=384*(amount+answers))


def accounts(contents,a,cold,warm,pages):
    table=resources(contents,a,pages)
    screened=np.ones_like(a['texts'],dtype=float)
    own=a['own']
    all_calls=np.ones_like(own,dtype=float)
    needed=np.zeros_like(own)
    needed[a['query']]=True
    fixed=dict(full=bill(a,all_calls,screened,table,pages),
               exact=bill(a,needed,screened,table,pages),
               C=bill(a,own,screened,table,pages),
               exact_extra=bill(a,needed&~own,screened*0,table,pages),
               union_C=bill(a,needed|own,screened,table,pages))
    for k in ('one_cell','all_cells'):near(fixed['C'][k]+fixed['exact_extra'][k],fixed['union_C'][k])
    plans={}
    for mode,laws in [('screen',cold),('lazy',{'uniform':cold['uniform']}),('given_C',warm)]:
        plans[mode]={}
        for code,(p,_) in laws.items():
            price=plans[mode][code]={k:budgets(a,p,mode,m) for k,m in [('one_cell',1),('all_cells',6)]}
            for k in ('one_cell','all_cells'):
                ref='exact_extra' if mode=='given_C' else 'exact'
                near(price[k]['exact']*384,fixed[ref][k])
            selectors,readers=fees(a,p)
            if mode=='given_C':readers=readers*(~own)
            raw={}
            for n in BUDGETS:
                item=raw[str(n)]={}
                for cost,view,turn in [('calls',readers*n,selectors*n),('cached',chances(readers,n),chances(selectors,n))]:
                    if mode=='screen':turn=screened
                    if mode=='given_C':turn=screened*0
                    r=bill(a,view,turn,table,pages)
                    item[cost]=r
                    for k in ('one_cell','all_cells'):near(r[k],384*price[k]['fixed'][str(n)][cost])
            price['ledger']=raw
    return dict(fixed=fixed,plans=plans)


def inclusive(inputs,conditional,pages):
    """Cost of an ordinary baseline for ALL eligible galleries, including n=2 and 3."""
    import copy
    result=copy.deepcopy(conditional)
    for meta,tables in inputs:
        if meta['n'] not in (2,3):continue
        d=len(meta['galleries'])
        n=meta['n']
        sample=next(iter(tables.values()))
        for variant in ('C','union_C','full'):
            ledger=result[variant]
            width=pages if variant=='full' else 1
            extra=d*n*width
            ledger['selectors']+=d*n
            ledger['selector_rows']+=pages*d*n
            ledger['selector_text']+=float(sample[2].sum())
            ledger['selector_visual']+=384*d*n
            ledger['reader_visual']+=384*extra
            ledger['reads']+=extra
            ledger['one_cell']+=384*(d*n+extra)
            ledger['all_cells']+=384*(d*n+len(tables)*extra)
            for c,(_,lengths,selector,prompt,long,_) in tables.items():
                assert np.array_equal(selector,sample[2])
                y=ledger['by_cell'][c]
                y['reader_text']+=float(width*prompt.sum())
                if width>1:y['generated']+=float(lengths[:,:,:pages].sum())
                else:y['generated']+=float(sum(lengths[j,i,h] for j,row in enumerate(long) for i,h in enumerate(row)))
    for k in ('one_cell','all_cells'):
        near(result['C'][k]+result['exact_extra'][k],result['union_C'][k])
    for key in ('C','full','union_C'):
        row=result[key]
        near(row['one_cell'],384*(row['selectors']+row['reads']))
        near(row['all_cells'],384*(row['selectors']+len(row['by_cell'])*row['reads']))
    return result

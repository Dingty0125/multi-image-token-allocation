"""Three physical prefixes crossed with three finite visual-key multipliers."""
from place_design import population
from window_design import plans

COST=384
COUNTS=(48,192,336)
ACTIONS=('ratio1','b384','ratio0')
DIAGONAL=(0,4,8)
RECIPES=tuple((i,j,COST-j) for i in range(3) for j in COUNTS)
FILES=('place_design.py','coverage_design.py','coverage_reader.py','retained_bank.py',
       'channel_design.py','channel_pack.py','channel_run.py')


def supports(weights):
    table=plans('window',4,False,weights)
    out={k:table[k] for k in ACTIONS}
    for k,c in zip(ACTIONS,COUNTS,strict=True):
        assert len(out[k])==len(set(out[k]))==COST and sorted(out[k])==out[k]
        assert sum(i<768 for i in out[k])==c
    return out


def align(out,prior,dev):
    """Open a prior result only after both displays have all nine continuations."""
    assert out['metadata']==prior['metadata']
    assert out['mask']=={k:prior['mask'][k] for k in ACTIONS}
    assert len(prior['records'])==(1 if dev else 4)
    assert len(out['records'])==4
    for x,y in zip(out['records'][:len(prior['records'])],prior['records'],strict=True):
        assert {k:v for k,v in y.items() if k not in ('answers','controls','shapes')}==x['prompt']
        assert x['shapes']=={k:y['shapes'][k] for k in ACTIONS}
        if dev:assert x['native']=={k:y['answers'][k] for k in ACTIONS}
    return True

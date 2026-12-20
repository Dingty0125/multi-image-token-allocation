"""Both checkpoints receive exactly the same mask lists under each ranking."""
from polar_design3 import quota
from mass_design import AXES
ANCHORS=(0,4,8,9,10)
LABELS=('Z','L','X','U','B','M','Y','C','O','E','Eopp')
COUNTS=(36,144,252,288,0)
GRID=AXES+((288,288),(0,0))
RANK=('3b','7b')
def plan(weights):
    physical=[];recipe=[];methods={}
    for source in RANK:
        ids=quota(weights[source])
        mask_index=[];outputs=[]
        for j,(n,m) in enumerate(GRID):
            chosen=ids[n//36]
            if chosen not in physical:physical.append(chosen)
            row=physical.index(chosen)
            if j in ANCHORS:mask_index.append(row)
            arg=[row,m,288-m]
            if arg not in recipe:recipe.append(arg)
            outputs.append(recipe.index(arg))
        assert len(mask_index)==5 and len(outputs)==11
        methods[source]=dict(ids=mask_index,outputs=outputs)
    assert 5<=len(physical)<=10 and 11<=len(recipe)<=22
    return dict(ids=physical,recipe=recipe,methods=methods)
def orient(side):
    assert side in (0,1)
    return {name:(j if not side else (8-j if j<9 else 19-j)) for j,name in enumerate(LABELS)}


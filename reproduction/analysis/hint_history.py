"""Replay the historical question-start lookup on the earlier nine-row grids."""
import json
from pathlib import Path
from . import advice as a

ROOT=Path(__file__).resolve().parents[1]/"data"


def analyze(root=ROOT):
    file="mheval7.json.gz"
    many=a.load(root/"advice"/file)["rows"]
    grids=a.grid(root/"grids"/file)["examples"]
    values=[a.effects(g,r) for g,r in zip(grids,many,strict=True)]
    assert len(values)==1088 and len({x["group"] for x in many})==136
    cases={}
    for kind,code in (("original",""),("command","I"),("bare","S")):
        keys=[code or "B",code+"M",code+"C",code+"O"]
        responses=[[r[k] for k in keys] for r in values]
        assert all(t in (0,1) for row in responses for t in row)
        total=[sum(x) for x in zip(*responses,strict=True)]
        gained=[(m,c) for b,m,c,o in responses if not b and o]
        cells=[[gained.count((m,c)) for c in (0,1)] for m in (0,1)]
        n=len(gained)
        lost=sum(b*(1-o) for b,_,_,o in responses)
        assert total[3]-total[0]==n-lost
        cases[kind]=dict(all=dict(zip("BMCO",total,strict=True)),gains=n,losses=lost,
                         cells=cells,M=sum(cells[1]),C=cells[0][1]+cells[1][1],
                         net=cells[1][0]-cells[0][1])
    return dict(source="mheval7",pairs=136,requests=len(values),mask="Q",rows=9,
                errors=sum(1-r["hit"] for r in values),ties=sum(r["tie"] for r in values),cases=cases)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,allow_nan=False))

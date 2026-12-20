"""Exercise every output on generated 18-cell arrays. Contains no model readings."""
from pathlib import Path
import gzip
import json
import tempfile
import unittest

import numpy as np

from analysis import photo_match as a


def stand_in(panel,n,m,scope):
    rows=[]
    rng=np.random.default_rng(419)
    for i in range(n):
        for display in range(2):
            for j in range(m//2):
                familiar=panel=="familiar"
                ann=display^(j%2)^((j//2) if familiar else int(i<73))
                estimates=[1.,0.] if i%4 else [-1.,0.]
                slot=int((i%4==0)^(j%2==1))
                score=rng.integers(0,2,18)
                score[9::4]=score[:9:4]
                grades=dict(score=score.tolist(),votes=(score*(5+i%6)).tolist(),length=[3]*18,
                            cap=[0]*18,tie=[0]*18,first=[0]*18)
                row=dict(group=i,display=display,iteration=j,annotated=ann,slot=slot,
                         repeated=int(familiar and i<3),swapped=i%2,primary=grades,
                         preview=estimates,fresh=estimates)
                if i<16 or scope=="all":
                    row.update(exchange=grades,layout_diff={k:[0]*18 for k in a.LAYOUT})
                if familiar:
                    row.update(previous=grades["score"],history_diff={k:[0]*18 for k in a.HISTORY})
                rows.append(row)
    return rows


class Simulated(unittest.TestCase):
    def test_both(self):
        with tempfile.TemporaryDirectory() as base:
            root=Path(base)
            (root/"photo_match").mkdir()
            for scope in ("all","subset"):
                for key,(name,n,m) in a.PANEL.items():
                    target=root/"photo_match"/(key+".json.gz")
                    rows=stand_in(name,n,m,scope)
                    data=dict(name=key,panel=name,blocks=n,exchange=scope,examples=rows)
                    target.write_bytes(gzip.compress(json.dumps(data).encode(),compresslevel=1))
                    item,table=a.panel(root,key)
                    out=item["primary"]
                    self.assertEqual(out["records"],n*m)
                    self.assertEqual(out,item["preview"]["rescored"])
                    exchange=item["exchange"]
                    self.assertEqual(exchange["readings"],18*(n if scope=="all" else 16)*m)
                    self.assertEqual(exchange["main"],exchange["repeat"])
                    self.assertEqual(out,item["votes"][4]["graded"])
                    self.assertEqual(out,item["flags"]["tie"]["clear"])
                    self.assertEqual(table.shape,(n,3))
                    if name=="familiar":
                        self.assertEqual(out,item["previous"]["previous"])
                        self.assertEqual(item["unique_base"]["records"],(n-3)*m)
                    json.dumps(item,allow_nan=False)
                    rows[3]["slot"]^=1
                    target.write_bytes(gzip.compress(json.dumps(data).encode(),compresslevel=1))
                    with self.assertRaises(AssertionError):a.panel(root,key)


if __name__=="__main__":unittest.main()

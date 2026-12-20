"""Test linked columns, flags, switch accounting and interval edge cases on synthetic outputs."""
from collections import Counter
import random
import unittest
from analysis import onset as o
from analysis import onset_results as r


def simulate(history,diff):
    gen=random.Random(9154)
    before=o.before(history)
    def row(i):
        src=before[i]
        q={k:src[k] for k in ('slot','annotated')}
        q.update(group=i//8,display=i%8//4,prompt=i%4)
        for f in o.FIELDS:
            values=[]
            for j in range(3):
                orig=src[o.PATHS[int(j==1)]]
                for d in range(2):
                    for c in range(4):
                        for h in range(4):
                            v=(int(orig[f][(4 if j==2 else 0)+h]) if f in o.GRADES else
                               1 if f=='length' else int(f=='tie' and gen.random()<.04))
                            if diff and f in o.GRADES and c and gen.random()<.3:
                                v^=1
                            values.append(v)
            for base in range(0,96,32):
                for col in (0,4):
                    values[base+16+col]=values[base+col]
                if base:
                    for off in (0,16):
                        for col in (0,3,8,11):
                            t=base+off+col
                            values[t+4]=values[t]
            q[f]=values
        return q
    return dict(name='oitrain3',groups=o.BLOCKS,columns=o.names(),examples=[row(i) for i in range(o.N)])


def run():
    history=o.load(o.DATA/"rktrain3.json.gz")
    for changing in (False, True):
        inputs=simulate(history,changing)
        data,linked=r.analyze(inputs,history)
        assert bool(data['bootstrap']['active'])==changing
        a=data['fixed']['score']['history']['switches']
        assert a["current_exact"]==a["current_forward"]==55
        if not changing:
            assert a["joint_forward"]==55 and a["joint_over_current"]==1
            assert a["cases"]["QX"]["on_exact"]["exact"]==55
        assert 94800<=data["bootstrap"]["below"]+data["bootstrap"]["equal"]<=100000
        assert data["bootstrap"]["below"]<95000<=data["bootstrap"]["below"]+data["bootstrap"]["equal"]
        for path in o.PATHS:
            for grade in o.GRADES:
                b=data[path][grade]
                for name,m in b['results'].items():
                    assert m["deltaH"]==m["S"]+m["E"]
                    assert m["low"]==m["common"]+m["low_only"]
                    assert m["high"]==m["common"]+m["high_only"]
                    assert m["W"]==2*(m['forward']['n']-m['reverse']['n'])
                    rows=Counter(t[name][grade] for t in linked[path])
                    assert rows[o.F]==m['forward']['n'] and rows[o.R]==m['reverse']['n']
                for term,z in b["contrasts"].items():
                    assert z["bounds"][0]<=z["numerator"]<=z["bounds"][1]
                    if not changing:assert z["numerator"]==0
        # An altered native O anchor must fail even when it is not the selected direction.
        inputs["examples"][0]["score"][39]^=1
        try:r.validated(inputs,o.before(history))
        except AssertionError:continue
        raise AssertionError("unmatched duplicate accepted")


class OnsetResults(unittest.TestCase):
    def test_pairing_and_sensitivity(self):
        run()


if __name__=="__main__":
    unittest.main()

"""Physical ordering, frequency tables and exact tests can be verified without a device."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest import TestCase
import gzip
import json

from analysis import ordinary_suffix as effects
from analysis import ordinary_distribution as distribution
from analysis import ordinary_patterns as patterns
from analysis.policy_pairs import mass_band
from collections import Counter

DATA = Path(__file__).resolve().parents[1]/"data"


def oracle(bits):
    b, d, z, h, balanced, x, o, u = bits
    e = int(h > o)
    base = {"D-O": d-o, "Z-U": z-u, "U-O": u-o,
            "Z-D": z-d, "interaction": (z-u)-(d-o)}
    out = {name+".all":v for name, v in base.items()}
    out.update({name+".E":e*v for name,v in base.items()})
    for label, v in zip(("D","U","Z","101","X"), (d,u,z,balanced,x), strict=True):
        out["majority."+label] = (1 if v else -1) if e else 0
    out.update({"Z-101.E": e*(z-balanced), "X-Z.E": e*(x-z), "X-101.E": e*(x-balanced),
                "D-101.E": e*(d-balanced), "D-U.E": e*(d-u)})
    return out


class OrdinaryPrefix(TestCase):
    def test_effects(self):
        for v in product(range(2), repeat=8):
            self.assertEqual(oracle(v), effects.terms(v))

    def test_joint_grades(self):
        # Check all assignments of an unflagged zero, an unflagged one,
        # or a free outcome to the seven arms used in these contrasts.
        for spec in product(range(3), repeat=7):
            cells = (0,) + spec
            y = tuple(int(c == 1) for c in cells)
            flags = tuple(int(c == 2) for c in cells)
            cases = [oracle(v) for v in product(*[(0,1) if c == 2 else (c,) for c in cells])]
            expected = {k:(min(o[k] for o in cases),max(o[k] for o in cases)) for k in cases[0]}
            self.assertEqual(expected, effects.envelope(y, flags))
            self.assertEqual(expected, effects.envelope(y, (1,)+flags[1:]))

    def test_radius(self):
        for delta in (-2,-1,0,1,2):
            hist = [Counter({0:n}) for n in (157,226,174)]
            hist[0] = Counter([0]*156+[delta])
            total = mass_band(hist,dict(net=delta,low=-2,high=2),400)
            self.assertEqual(distribution.verify(total)["net"],delta)
            bad = deepcopy(total)
            bad["radius"] += 1
            with self.assertRaises(AssertionError):
                distribution.verify(bad)

    def test_orientations(self):
        raw = json.loads(gzip.decompress((DATA/"ordinary_suffix/oseval7.json.gz").read_bytes()))
        prior = raw["examples"]
        records = list(effects.rows(prior))
        self.assertEqual((len(records),set(r["slot"] for r in prior)),(4220,{0,1}))
        for r,v in zip(prior,records,strict=True):
            ix = ((4,14,5,16,15,6,8,7),(4,12,3,10,11,2,0,1))[r["slot"]]
            self.assertEqual(v.y,tuple(r["primary"]["score"][j] for j in ix))
        for field in ("slot","annotated","display","group"):
            item = deepcopy(prior[0])
            item[field] += 1
            with self.assertRaises(AssertionError):
                list(effects.rows([item]+prior[1:]))

    def test_joint_patterns(self):
        # Include both signs of the maximum interaction.
        observed = patterns.group(list(product(range(2),repeat=8)))
        self.assertEqual(observed["interaction_counts"], [16,64,96,64,16])
        self.assertEqual(observed["D-Z"],[64]*4)
        computed = patterns.analyze(DATA)
        rr = [v for v in effects.rows(effects.read(DATA)) if v.tag in effects.PANELS]
        panel = effects.report(rr)
        for set_name in ("E","all"):
            counts = computed[set_name]
            dz = panel[set_name]["effects"]["Z-D"]
            self.assertEqual(counts["D-Z"],[dz["neither"],dz["gain"],dz["loss"],dz["both"]])
            self.assertEqual(counts["interaction_net"],dz["net"]-panel[set_name]["effects"]["U-O"]["net"])
            self.assertEqual(sum(counts["interaction_counts"]),panel[set_name]["n"])

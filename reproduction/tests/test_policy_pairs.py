"""Check paired contrast arithmetic, flags, orientation, cue linkage and drift handling."""
import json
import gzip
import unittest
from itertools import product
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import aligned_policy as aligned
from analysis import policy_pairs as pairs
from analysis import hard_photo as hard
from analysis import matched_s as matched


class ExactChecks(unittest.TestCase):
    def test_shared_eligibility_uses_one_grade(self):
        # Exhaust every combination of fixed incorrect, fixed correct and free
        # on the four distinct calls that can enter a paired comparison.
        for a,b in ((5,3),(3,6),(7,3),(4,2),(0,5),(5,5)):
            axes = sorted({0,6,a,b})
            for state in product(range(3),repeat=len(axes)):
                y = [0]*8
                f = [0]*8
                for j,v in zip(axes,state,strict=True):
                    y[j] = int(v == 1)
                    f[j] = int(v == 2)
                trials = []
                for values in product(*[((0,1) if r else (g,)) for g,r in zip(y,f,strict=True)]):
                    d = values[a]-values[b]
                    trials.append(dict(all=d, gain=d if not values[0] and values[6] else 0,
                                       both_wrong=d if not values[0] and not values[6] else 0,
                                       errors=d if not values[0] else 0, correct=d if values[0] else 0))
                for m,(lo,hi) in pairs.interval(tuple(y),tuple(f),a,b).items():
                    self.assertEqual([lo,hi],[min(t[m] for t in trials),max(t[m] for t in trials)])

    def test_integer_radius_and_zeros(self):
        for panels in (((0,0),(0,)), ((-2,1,0),(0,2)), ((1,1),(1,0,-1))):
            outcomes = Counter(sum(x) for x in product(*(p for p in panels for _ in p)))
            net = sum(map(sum,panels))
            for d in (5,100,180):
                ans = pairs.mass_band([Counter(p) for p in panels],
                                      dict(net=net,low=net-1,high=net+1),d)
                r = 0
                while d*sum(v for k,v in outcomes.items() if abs(k-net) <= r) < (d-1)*sum(outcomes.values()):
                    r += 1
                self.assertEqual(ans["radius"], r)
                self.assertEqual(ans["total"],sum(outcomes.values()))
                self.assertEqual(ans["below"],sum(v for k,v in outcomes.items() if abs(k-net)<r))
                self.assertEqual(ans["through"],sum(v for k,v in outcomes.items() if abs(k-net)<=r))

    def test_families_and_direction(self):
        self.assertEqual(set(hard.TESTS),{("X-Hard","all"),("Z-Hard","all"),("Hard-111","all"),
                                           ("X-Hard","gain"),("Z-Hard","gain")})
        self.assertEqual(len(aligned.TESTS),9)
        for slot,indices in enumerate(((4,14,7,16,15,6,8,5),(4,12,1,10,11,2,0,3))):
            for j in range(18):
                y = [int(k==j or (j in (0,4,8,9,13,17) and k%9 == j%9)) for k in range(18)]
                r = dict(preview=[0,slot],slot=slot,iteration=0,consensus=10,minimum=10,
                         primary=dict(score=y,votes=[10*x for x in y],length=[24]*18,
                                      cap=y,first=[0]*18,tie=[0]*18))
                observed = tuple(y[i] for i in indices)
                self.assertEqual(matched.projection(r),(observed,observed))
                r.update(preview=[slot,0],iteration=1)
                self.assertEqual(matched.projection(r),(observed,observed))
                if slot:
                    r.update(preview=[1,1])
                    with self.assertRaises(AssertionError):
                        matched.projection(r)


class InputChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = matched.base.ROOT
        cls.source = hard.read(cls.root,True)
        cls.obs = json.loads((cls.root/"visibility/observations.json").read_bytes())

    def test_alignment(self):
        rows = list(hard.rows(self.source))
        a,b = aligned.align(self.obs,self.source,rows)
        self.assertEqual((len(a),len(b)),(3160,1060))
        self.assertEqual(sum(r.tag!="familiar" for r in a),2364)
        self.assertEqual(sum(r.tag!="familiar" and r.y[0]<r.y[6] for r in a),297)
        obs = deepcopy(self.obs)
        obs["panels"]["single"][0][0][0] ^= 1
        with self.assertRaises(AssertionError):
            aligned.align(obs,self.source,rows)
        switched = self.source.copy()
        switched[0],switched[1] = switched[1],switched[0]
        with self.assertRaises(AssertionError):
            aligned.align(self.obs,switched,rows)

    def test_drift_detection(self):
        current = self.source.copy()
        target = current[0] = deepcopy(current[0])
        index = (15,11)[target["slot"]]
        fields = target["primary"]
        fields["score"][index] ^= 1
        fields["votes"][index] = fields["score"][index]*target["consensus"]
        stats = hard.compare(current,self.source)["familiar"]
        self.assertEqual((stats["selected_grades"],stats["rows_score"],stats["different_gains"]),(1,1,0))
        target["annotated"] ^= 1
        with self.assertRaises(AssertionError):
            hard.compare(current,self.source)

    def test_five_tests_use_only_current_grades(self):
        # Fixture values exercise the code path, not Hard outcomes.
        with TemporaryDirectory() as temp:
            p = Path(temp)
            (p/"hard_photo").mkdir()
            raw = dict(examples=self.source,name="hfeval7",panel="menu",exchange="dev",blocks=693)
            (p/"hard_photo/hfeval7.json.gz").write_bytes(gzip.compress(json.dumps(raw).encode()))
            r = hard.analyze(p)
            self.assertEqual(len(r["family"]),5)
            for term in r["family"].values():
                self.assertEqual(term["denominator"],100)
                self.assertEqual([sum(k for _,k in h) for h in term["histograms"]],[157,226,174])
            ev = r["panels"]["evaluation"]
            self.assertEqual(ev["n"]["all"],3132)
            self.assertLessEqual(ev["contrasts"]["Hard-111"]["gain"]["high"],0)
            self.assertEqual(ev["hits"]["X"]["all"],2475)


if __name__ == "__main__":
    unittest.main()

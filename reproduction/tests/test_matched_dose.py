"""Check one response per policy, then replay the matched-dose family on CPU."""
from itertools import product
from pathlib import Path
from unittest import TestCase
import json
import numpy as np
from analysis import matched_dose as e
from analysis import matched_dose_independent as other
from analysis import matched_dose_signs as signs
from analysis import matched_dose_knots as knots
from analysis import ordinary_suffix as old

DATA = Path(__file__).resolve().parents[1]/"data"
Q = 1 << 24


class MatchedDose(TestCase):
    def test_boundaries(self):
        self.assertEqual(e.ratio(1,2*Q),0)
        self.assertEqual(e.ratio(3,2*Q),2)
        self.assertEqual(e.ratio(5,2*Q),2)
        for tv in ((0,0,0,0,0,0),(10,0,8,0,9,0)):
            choice=e.match(tv)
            self.assertEqual(choice.boost,(Q,0,0,0))
            self.assertEqual(choice.down,0)
        self.assertEqual(e.match([1]*6).boost,(0,Q,0,0))
        self.assertEqual(e.match([2,1,1,2,2,2]).boost,(0,0,Q,0))
        self.assertEqual(e.match([6,1,4,1,5,3]).down,Q//2)
        with self.assertRaises(AssertionError):
            e.match((9,45,5,11,8,89))

    def test_shared_grade(self):
        for dose in ((54,10,31,31,48,58),(30,1,10,6,15,16),(2,3,1,18,1,99)):
            mix=e.match(dose)
            mat=other.distribution(dose)
            for j,y in enumerate(product((0,1),repeat=8)):
                flags=tuple(int(((j+93) >> k)&1) for k in range(8))
                r=e.Row("single",136,1,dose,mix,y,flags,(0,)*8)
                ys=np.array(y)
                f=np.array(flags,dtype=bool)
                self.assertEqual(tuple(mat@ys),e.values(y,mix))
                self.assertEqual(tuple(zip(*other.ranges(ys,f,mat),strict=True)),e.envelope(r))

    def test_label_free(self):
        m=e.match([10,5,2,25,9,60])
        self.assertEqual(m.boost,(0,3*Q//4,Q//4,0))
        self.assertEqual(m.down,Q)
        self.assertEqual(m.residuals,(0,0,0))
        # All grades changed. The choice remains fixed.
        for bit in (0,1):
            a=e.values((bit,)*8,m)
            self.assertEqual(a,(bit*Q,)*10)

    def test_replay(self):
        data=e.read(DATA)
        result=e.evaluate(data)
        aux=other.check(data,result)
        self.assertEqual(aux["centered_values"],1920000)
        self.assertEqual(aux["reassignment_endpoints"],32)
        self.assertEqual(knots.audit(data,result)["evaluation"]["all_shifts"],3132)
        self.assertEqual(signs.summarize(data,result,e)["unit"],Q)
        self.assertEqual(len(result["tests"]),16)
        for tag,out in result["panels"].items():
            self.assertEqual(out["readings"]["Hard"]["gain"],out["E"]*Q)
            self.assertEqual(out["readings"]["O"]["net"],0)

    def test_archived_joins(self):
        report=json.loads((DATA/"matched_dose/links.json").read_bytes())
        totals=report["cross_run"]["totals"]
        self.assertEqual((totals["rows"],totals["selected_rows"]),(42200,16880))
        prior=old.read(DATA)
        current=e.read(DATA)
        for x,y in zip(prior,current,strict=True):
            keys=("group","display","iteration","swapped","minimum","consensus","annotated")
            self.assertTrue(all(x[k]==y[k] for k in keys))
            if report["cross_run"]["equivalent"]:
                self.assertEqual((x["preview"],x["slot"]),(y["preview"],y["slot"]))
                for k in x["primary"]:
                    for col in (0,1,7,8,9,10,12,14,16,17):
                        self.assertEqual(x["primary"][k][col],y["primary"][k][col])

    def test_rejection(self):
        rr=e.read(DATA)
        for key,val in (("queries",0),("slot",1-rr[0]["slot"]),("patch","")):
            with self.assertRaises(AssertionError):
                next(e.rows([{**rr[0],key:val},*rr[1:]]))
        rr[0]["primary"]["tie"][9]^=1
        with self.assertRaises(AssertionError):
            next(e.rows(rr))

"""Separate item aggregation, answer-set overlap, and fixed-summary decisions."""
import unittest
import paired_checks as s


class Additional(unittest.TestCase):
    def test_fixed_panel_aggregates(self):
        out=s.compute()
        for name,y in out.items():
            self.assertEqual(y["half"]["pooled_four"][0],"undecided")
            sign="above" if name in ("familiar","single") else "below"
            self.assertEqual(y["half"]["grouped_two"][0],sign)
        for key,sub,sw,exclusive in (
            ("familiar",[24,3,19,14,7],[19,16,21],[74,592,70,-36,25]),
            ("single",[14,0,12,3,3],[7,5,11],[90,360,52,-28,13])):
            self.assertEqual(out[key]["separate"],sub)
            self.assertEqual(out[key]["both"],[sw,[0,0,0]])
            self.assertEqual(out[key]["disjoint"],exclusive)

    def test_threshold_equality_is_undecided(self):
        p=[("g","x",1,0,.5,0,1)]
        q=[("g","x",1,0,0,0,1)]
        self.assertEqual(s.half(p,q)["grouped_two"],["undecided",50.,50.])

    def test_switch_extrema_require_gain(self):
        switch=(0,1,0,1,1,0)
        uncertain=(1,0,0,0,0,0)
        none=(0,)*6
        free=[(switch,uncertain)]*4
        fixed=[(switch,none)]*4
        impossible=free[:3]+[((0,0,0,1,1,0),none)]
        self.assertEqual(s.switches([free,fixed,impossible]),[[2,1,2],[0,0,0]])


if __name__=="__main__":unittest.main()

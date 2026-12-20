"""Check Figure 1 and the four photo and two receipt comparisons."""
import unittest
import start_here as quick


class TestOpening(unittest.TestCase):
    def test_opening(self):
        example=quick.compute()
        self.assertEqual(example["replacement"],{
            "Gains":[391,295,353,-58,-76,-42],
            "Both miss":[822,316,230,86,52,113],
            "B right":[1919,1792,1806,-14,-34,7],
            "All":[3132,2403,2389,14,-40,64]})
        self.assertEqual(example["combined"],{"Gains":357,"Both miss":319,"B right":1799,"All":2475})
        d=example["opening"]
        self.assertEqual(list(d.values()),[
            [131,47,106,-59],[131,98,58,40],[131,98,106,-8],[131,47,58,-11],
            [1488,958,815,143],[183,70,90,-20]])

    def test_both_orders(self):
        for exchange in (False,True):
            p,q=quick.onset.photos("familiar",exchange)
            paired=quick.paired_photos(p,q)
            opposite=quick.paired_photos(q,p)
            self.assertEqual(quick.count(quick.gains(opposite)),[131,47,58,-11])
            self.assertEqual(quick.count(opposite),[1088,709,592,117])
            self.assertEqual(quick.count(quick.gains(paired)),[131,98,106,-8])
            self.assertEqual(quick.count(paired),[1088,803,735,68])
            self.assertEqual([u[1] for u in quick.gains(paired)],
                             [u[1] for u in quick.gains(p)])

    def test_alignment(self):
        p=[("block","request",288,0,1,0,1)]
        q=[("block","request",288,0,0,1,1)]
        self.assertEqual(quick.paired_photos(p,q),[("block","request",288,0,0,0,1)])
        for idx,bad in ((0,"group"),(1,"new"),(2,144),(3,1),(6,0)):
            changed=list(q[0])
            changed[idx]=bad
            with self.assertRaises(ValueError):
                quick.paired_photos(p,[tuple(changed)])
        with self.assertRaises(ValueError):
            quick.paired_photos(p,[])


if __name__=="__main__":
    unittest.main()

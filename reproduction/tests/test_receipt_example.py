"""Offline reconstruction of the receipt examples in the main paper."""
import unittest
import receipt_example as demo


class TestReceiptExample(unittest.TestCase):
    def test_recorded_margins(self):
        v = demo.compute("7")
        overall,on_gains,cells = v["high"]
        self.assertEqual((overall,on_gains), (143,-20))
        self.assertEqual(v["totals"],(879,958,815,994))
        self.assertEqual((cells[1,0],cells[0,1],cells[1,1],cells[0,0]), (47,67,23,46))
        self.assertEqual([v[t] for t in ("common","forward","reverse")], [64,10,0])
        self.assertEqual([v[t] for t in ("net","same","entry_exit")], [294,49,245])
        self.assertEqual(v["limits"], {"U":(-24,114),"F":(7,81),"K":(21,75),
                                     "P":(21,75),"L":(49,49)})

    def test_recorded_switches(self):
        v = demo.compute("3")
        self.assertEqual([v[t] for t in ("common","forward","reverse")], [149,55,0])
        self.assertEqual([v[t] for t in ("net","same","entry_exit")], [448,183,265])
        self.assertEqual(v["limits"]["U"], (29,300))

    def test_pairing(self):
        records = list(demo.rows("7"))
        self.assertEqual(len(records), 2976)
        self.assertEqual({(g,k) for g,k,w,*x in records if w==96},
                         {(g,k) for g,k,w,*x in records if w==384})
        self.assertTrue(all(len(r)==7 and r[2] in (96,384) for r in records))

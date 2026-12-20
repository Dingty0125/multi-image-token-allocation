import unittest
from analysis import answer_classes as a


class Identity(unittest.TestCase):
    def test_forward(self):
        z=[0,0,1,1,0,1,0,1]
        self.assertEqual(a.test_pair([1-x for x in z]*2,z,z*2),(True,)*5)
        diff=z.copy()
        diff[5]=2
        self.assertEqual(a.test_pair(z*2,diff,z*2),(True,True,True,True,False))
        self.assertEqual(a.test_pair(diff*2,z,z*2),(True,True,False,False,False))
        self.assertEqual(a.test_pair(z+diff,z,z*2),(True,False,False,False,False))
        diff=z.copy()
        diff[1]=2
        self.assertEqual(a.test_pair(diff*2,z,z*2),(True,True,True,False,False))

    def test_classes(self):
        self.assertEqual(a.encode([9,2,9,7,2]),[0,1,0,2,1])
        a.validate([0,0,1,2],4)
        for row in ([0,1,2,4],[True,0,1,0],[0,1,2],[-1,0,0,1]):
            with self.assertRaises(AssertionError):a.validate(row,4)

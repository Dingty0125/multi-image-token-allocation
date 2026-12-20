"""The page analysis must not trust prices from an unchecked parent witness."""
import unittest
from unittest.mock import patch
from analysis import transfer_page as pages


class ParentReplay(unittest.TestCase):
    def test_negative_price(self):
        src=pages.j.file("double")
        if not src.is_file():
            self.skipTest("requires the two-page supplement")
        read=pages.d.arrivals.known.pages.link.read
        name='/'.join(next(pages.j.recipe("double")))
        hits=[]
        def damaged(path,*a,**kw):
            item=read(path,*a,**kw)
            if path==src:
                hits.append(name)
                item[name]["y"][-1]="-1"
            if path==pages.path("double"):
                raise ValueError("read child before verifying its parent")
            return item
        with patch.object(pages.d.arrivals.known.pages.link,"read",damaged):
            with self.assertRaises(AssertionError):
                pages.report("double")
        self.assertEqual(hits,[name])

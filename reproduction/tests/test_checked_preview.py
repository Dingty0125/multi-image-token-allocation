"""Reject row transpositions invisible to the three public grouping columns."""
from collections import defaultdict
from unittest import TestCase
from unittest.mock import patch
from analysis import checked_preview as joint
from pathlib import Path

DATA=Path(__file__).resolve().parents[1]/"data"/"execution"


class TestOrderedExports(TestCase):
    def test_known_order(self):
        record=joint.check(DATA.parent)
        self.assertEqual(len(record['ordered']),6)
        self.assertEqual(len(set(record['ordered'].values())),6)

    def test_swapped_rows(self):
        root=DATA.parent
        choices=joint.read(root/joint.FILES[0])['examples']
        target=root/joint.FILES[1]
        rates=joint.read(target)
        families=defaultdict(list)
        for idx,c in enumerate(choices):
            families[(c['group'],c['large'],c['annotated'])].append(idx)
        rows=rates['examples']
        i,j=next((i,j) for indexes in families.values() for i in indexes for j in indexes
                 if choices[i]['small']!=choices[j]['small'] and rows[i]!=rows[j])
        rows[i],rows[j]=rows[j],rows[i]
        for idx,c in enumerate(choices):
            x=rows[idx]
            self.assertEqual((x['group'],x['slot'],x['annotated']),
                             (c['group'],c['large'],c['annotated']))
        actual=joint.read
        def read(file):
            return rates if file==target else actual(file)
        with patch.object(joint,'read',new=read):
            with self.assertRaisesRegex(ValueError,'ordered export differs for limits/kdeval3'):
                joint.check(root)


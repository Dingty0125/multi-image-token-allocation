"""Check that a legal-looking row reorder cannot change an archived replay."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from analysis import control_replay as r


class OrderTests(unittest.TestCase):
    def test_unaltered(self):
        self.assertEqual(len(r.checked_inputs(r.DATA)),16)
        original,_=r.plan()
        r.validate(original)
        original["settings"]["kheval3.n1"]["stages"]["safe"]["plans"]["union"]["queried"]+=1
        with self.assertRaisesRegex(ValueError,"charges"):
            r.validate(original)

    def test_same_group_same_slot(self):
        archive=r.checked_inputs(r.DATA)
        with TemporaryDirectory() as d:
            root=Path(d)
            for k,raw in archive.items():
                p=root/k
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(raw)
            key="rates/kheval3.json.gz"
            data=json.loads(gzip.decompress(archive[key]))
            z=data["examples"]
            i,j=next((i,j) for i,x in enumerate(z) for j in range(i+1,min(i+8,len(z)))
                     if (x["group"],x["slot"])==(z[j]["group"],z[j]["slot"])
                     and x["score"]!=z[j]["score"])
            z[i],z[j]=z[j],z[i]
            (root/key).write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))
            with self.assertRaisesRegex(ValueError,"record order"):
                r.checked(root)
            (root/key).write_bytes(archive[key])
            access=root/"access"/"kheval3.json.gz"
            x=json.loads(gzip.decompress(access.read_bytes()))
            x["rows"][0][3][1]^=1
            access.write_bytes(gzip.compress(json.dumps(x).encode(),mtime=0))
            with self.assertRaisesRegex(ValueError,"record order"):
                r.checked(root)

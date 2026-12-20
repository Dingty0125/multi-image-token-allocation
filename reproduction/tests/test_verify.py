import unittest
from hashlib import sha256
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from verify import strict_json,parse,verify,MANIFEST


class VerifyTests(unittest.TestCase):
    def test_bad_paths(self):
        h='f'*64+'  '
        for path in ('../hidden','d/../hidden','/outside','.','./file','d//file',MANIFEST):
            with self.assertRaises(ValueError):
                parse(h+path)
        with self.assertRaises(ValueError):
            parse(h+'same\n'+h+'same')
        with self.assertRaises(ValueError):
            parse('')

    def test_duplicate_json(self):
        for v in ('{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}'):
            with self.assertRaises(ValueError):
                strict_json(v)

    def test_integrity(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            f=root/'rerun/programs/a.py'
            f.parent.mkdir(parents=True)
            f.write_bytes(b'pass\n')
            meta=root/'rerun/modules.json'
            code=sha256(f.read_bytes()).hexdigest()
            meta.write_text(json.dumps({'programs/a.py':code}))
            (root/MANIFEST).write_text(code+'  rerun/programs/a.py\n'+sha256(meta.read_bytes()).hexdigest()
                                      +'  rerun/modules.json\n')
            self.assertEqual(verify(root,True),dict(files=2,data=0,programs=1))
            ext=root/'unlisted.txt'
            ext.write_bytes(b'more')
            with self.assertRaises(ValueError):
                verify(root,True)
            self.assertEqual(verify(root,False)['files'],2)
            f.write_bytes(b'pass\npass\n')
            with self.assertRaises(ValueError):
                verify(root)


if __name__=='__main__':
    unittest.main()

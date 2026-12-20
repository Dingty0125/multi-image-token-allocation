"""Check process completion, memory, clocks and calibration before regrading."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
from rerun import matched_dose_evidence as receipts


class Admission(TestCase):
    def test_completion(self):
        with TemporaryDirectory() as d:
            work=Path(d)
            folder=work/"dsdev7"
            folder.mkdir()
            spec=folder/"spec.json"
            spec.write_text(json.dumps(dict(blocks=1,requests=8)))
            item=folder/"0000.json"
            group=dict(passes=[dict(memory=dict(total=1000))])
            item.write_text(json.dumps(dict(displays=[group,group])))
            head=dict(setup=1.,manifest=receipts.sha(spec))
            block=dict(block=1,blocks=1,requests=8,processed=8,elapsed=4.,remaining=0,
                       seconds=3.9,allocated=500,reserved=899,total=1000,free=101,sha=receipts.sha(item))
            def run(changes,seconds=6,status=0):
                rows=["ACTIVE_START 1",json.dumps(head),json.dumps({**block,**changes}),
                      "COMPLETE",f"ACTIVE_STOP {seconds*10**9+1} {status}"]
                (work/"dsdev7.log").write_text("\n".join(rows)+"\n")
                return receipts.validate_log(work,"dsdev7")
            self.assertEqual(run({})["wall_seconds"],6)
            self.assertEqual(run({},584)["wall_seconds"],584)
            for args in (({},585),({},4),({},6,1),({"reserved":900},),({"free":100},),
                         ({"sha":"0"*64},),({"remaining":1},),({"processed":7},)):
                with self.assertRaises(AssertionError):
                    run(*args)

    def test_stamps(self):
        with TemporaryDirectory() as d:
            work=Path(d)
            with self.assertRaises(ValueError):
                receipts.fixture(work)
            with patch.object(receipts,"identity",return_value={"test":"abc"}):
                receipts.seal_fixture(work,b"PAIRED {'rows': 180, 'exchanged': 180}\nONE {'rows': 72}\nOK\n")
                receipts.fixture(work)
                with self.assertRaises(ValueError):
                    receipts.require(work,"dsdev7")
                (work/".matched-dose-fixture.log").write_text("changed")
                with self.assertRaises(AssertionError):
                    receipts.fixture(work)

    def test_underflow(self):
        from analysis import matched_dose_first as view
        import numpy as np
        p=np.zeros((1,28,3))
        p[0,0]=[0.,1000.,-1.]
        p[0,1]=[-5000.,-6000.,0.]
        p[0,2]=[-6000.,-5000.,0.]
        self.assertEqual(view.monitor(p)[0,0,0],1.)
        self.assertEqual(view.signs(p,1)[0,:3].tolist(),[-1,1,-1])
        self.assertEqual(view.signs(p,21)[0,3],0)

    def test_first(self):
        from analysis import matched_dose as estimator
        from analysis import matched_dose_first as first
        import gzip
        data=Path(__file__).resolve().parents[1]/"data"
        items=estimator.read(data)
        info=json.loads(gzip.decompress((data/"matched_dose/first.json.gz").read_bytes()))
        result=first.collect(items,list(estimator.rows(items)),info)
        self.assertEqual(result["evaluation"]["all"]["first_head"]["n"],28*3132)
        self.assertEqual(result["evaluation"]["all"]["all_queries_request"]["n"],3132)

    def test_receipt(self):
        key="dsdev7"
        with TemporaryDirectory() as d:
            work=Path(d)
            repo="cache/snapshots/Qwen/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5/"
            (work/repo).mkdir(parents=True)
            (work/key).mkdir()
            for file in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json"):
                (work/repo/file).write_text("{}")
            for file in ("matched_dose_design.py","hint_design.py","factor_design.py","hint-requests.json",
                         "factor-requests.json","fill-requests.json","fill8_design.py","photo_match_design.py","polar_design3.py"):
                (work/file).write_bytes(b"fixture")
            (work/key/"spec.json").write_text(json.dumps(dict(blocks=1)))
            answers=[dict(generated=1,capped=False)]*16+[dict(generated=24,capped=b) for b in (False,True)]
            row=dict(answers=answers)
            display=dict(passes=[dict(rows=[row]*5)]*2)
            (work/key/"0000.json").write_text(json.dumps(dict(displays=[display]*2)))
            files={str(f.relative_to(work)):receipts.sha(f) for f in work.rglob("*") if f.is_file()}
            data=dict(name=key,checked=360,prompts=20,decisions=1280,caps=20,eos_at_24=20,files=files)
            receipts.validate_tokens(work,key,data)
            for field in ("decisions","caps","eos_at_24"):
                bad=dict(data)
                bad.pop(field)
                for change in (bad,dict(data,**{field:1})):
                    with self.assertRaises(AssertionError):
                        receipts.validate_tokens(work,key,change)
            for skip in ("hint_design.py",repo+"tokenizer.json"):
                with self.assertRaises(AssertionError):
                    receipts.validate_tokens(work,key,dict(data,files={a:b for a,b in files.items() if a!=skip}))

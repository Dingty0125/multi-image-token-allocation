"""Recreate prompts from local indices with an answer-free worker manifest."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from .inputs import check_modules

HERE=Path(__file__).resolve().parent
ORIGIN="2d273f1ceb0cb580fe56352c8667e63131006aa839773ea7ba34c32285e2ac4b"
GRADES="4357b4b0c227b249c624607fd96c7da399f88a641a7acaf85df11be708bed873"


def build(work,include_grades):
    check_modules()
    sys.path.insert(0,str(HERE/"programs"))
    try:
        from fill_inputs import build as derive,encode
        from fill8_design import MANIFEST
    finally:
        sys.path.pop(0)
    inputs,answers=derive(work)
    data=encode(inputs)
    assert sha256(data).hexdigest()==MANIFEST
    previous=(HERE/"factor_origin.json").read_bytes()
    assert sha256(previous).hexdigest()==ORIGIN
    assert json.loads(previous)["index"]==inputs["inputs"]
    # Write a configuration only. There is no completion stamp or old reading.
    folder=work/"pheval7"
    if not folder.exists():
        if include_grades:raise FileNotFoundError("missing reader origin")
        folder.mkdir()
        with (folder/"spec.json").open("xb") as out:out.write(previous)
    assert (folder/"spec.json").read_bytes()==previous
    path=work/"fill-requests.json"
    if not path.exists() and not include_grades:
        with path.open("xb") as out:out.write(data)
    assert path.read_bytes()==data
    if include_grades:
        path=work/"fill-references.json"
        data=encode(answers)
        assert sha256(data).hexdigest()==GRADES
        if not path.exists():
            with path.open("xb") as out:out.write(data)
        assert path.read_bytes()==data


def prepare_fill8(work):build(work,False)


def attach_grades(work):
    from .jobs import checked,registry
    checked(registry()["fppair7"],work)
    build(work,True)

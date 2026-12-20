"""Recreate prompts from local indices with an answer-free worker manifest."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from .inputs import check_modules

HERE=Path(__file__).resolve().parent
ORIGIN="2d273f1ceb0cb580fe56352c8667e63131006aa839773ea7ba34c32285e2ac4b"
GRADES="1e678e5db87d9796dfdf3afec4798bd3037be6b3b251b9d4e8a30ddc7e3f82c1"


def build(work,include_grades):
    check_modules()
    sys.path.insert(0,str(HERE/"programs"))
    try:
        from text_factor_inputs import build as derive,encode
        from factor_design import MANIFEST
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
    path=work/"factor-requests.json"
    if not path.exists() and not include_grades:
        with path.open("xb") as out:out.write(data)
    assert path.read_bytes()==data
    if include_grades:
        path=work/"factor-references.json"
        data=encode(answers)
        assert sha256(data).hexdigest()==GRADES
        if not path.exists():
            with path.open("xb") as out:out.write(data)
        assert path.read_bytes()==data


def prepare_factor(work):build(work,False)


def attach_grades(work):
    from .jobs import checked,registry
    checked(registry()["fxtext7"],work)
    build(work,True)

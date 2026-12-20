"""Build prompts separately from grades. Release labels only for a completed sweep."""
from . import fill8_prepare, factor_prepare, hint_prepare
from .jobs import checked, registry


def prepare_ordinary_suffix(work):
    for m in (fill8_prepare,factor_prepare,hint_prepare):
        m.build(work,False)


def attach_grades(work):
    checked(registry()["oseval7"],work)
    for m in (fill8_prepare,factor_prepare,hint_prepare):
        m.build(work,True)

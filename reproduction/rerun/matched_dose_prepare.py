"""Build prompts separately from grades. Release labels only for a completed sweep."""
from . import fill8_prepare, factor_prepare, hint_prepare
from .matched_dose_evidence import require


def prepare_matched_dose(work):
    for m in (fill8_prepare,factor_prepare,hint_prepare):
        m.build(work,False)


def attach_grades(work):
    require(work,"dseval7")
    for m in (fill8_prepare,factor_prepare,hint_prepare):
        m.build(work,True)

"""Synthetic checks for the Appendix E direct-to-split Hard comparison."""
from collections import Counter
from unittest import TestCase

from rerun import earlier_photo_link as link


def direct(text, margin=1., length=2, cap=False):
    return dict(pred=text, margin=margin, generated=length, capped=cap)


def current(text, margin=1.):
    return dict(**direct(text, margin), tokens=[7, 8], gaps=[margin, 0.])


def report():
    return {k: Counter() for k in ("selected", "opposite", "both", "first_image", "second_image")}


class EarlierPhoto(TestCase):
    def test_identity_and_opposite(self):
        self.assertEqual(link.HARD, (16, 10))
        left = [direct("a"), direct("b")]
        right = [current("a"), current("b")]
        counts = report()
        link.add_request(counts, left, right, (1, 1), [[0, 1], [0, 1]])
        self.assertEqual(counts["selected"]["old_hits"], 1)
        self.assertEqual(counts["selected"]["new_hits"], 1)
        self.assertEqual(counts["both"]["rows"], 2)
        self.assertEqual(counts["both"]["changed_grade"], 0)
        self.assertEqual(counts["both"]["changed_first"], 0)
        # The direct run did not save generated IDs or ties after the first step.
        self.assertFalse({"changed_tie", "changed_tokens", "changed_gaps"} & counts["both"].keys())

    def test_routing_change_uses_both_previews(self):
        left = [direct("first"), direct("second")]
        right = [current("first"), current("second")]
        counts = report()
        link.add_request(counts, left, right, (1, 0), [[0, 1], [0, 1]])
        self.assertEqual(counts["both"]["changed_pred"], 0)
        self.assertEqual(counts["selected"]["changed_pred"], 1)
        self.assertEqual(counts["selected"]["lost"], 1)
        self.assertEqual(counts["opposite"]["gained"], 1)
        self.assertEqual(counts["both"]["changed_grade"], 0)
        self.assertEqual(counts["selected"]["gained"], 0)

    def test_old_fields_and_no_development_grade(self):
        d = link.differences(direct("blue", 0., 24, True), current("red"))
        for field in ("changed_pred", "changed_first", "changed_capped", "changed_margin", "changed_generated"):
            self.assertEqual(d[field], 1)
        self.assertNotIn("changed_grade", d)
        with self.assertRaises(AssertionError):
            link.differences(direct("invalid", cap=True), current("x"))
        with self.assertRaises(AssertionError):
            link.differences(direct("same"), current("same"), (0, 1))

    def test_normalized_text_and_margins_are_distinct(self):
        d = link.differences(direct("Two"), current("2", 2.), (1, 1))
        self.assertEqual(d["changed_normalized"], 0)
        self.assertEqual(d["changed_pred"], 1)
        self.assertEqual(d["changed_margin"], 1)
        self.assertEqual(d["changed_first_or_cap"], 0)
        self.assertEqual(d["changed_grade"], 0)

    def test_archive_group_order_and_relative_quotas(self):
        left = [direct("a"), direct("b")]
        right = [current("c"), current("d", 0.)]
        # Historical group 1 is now group 0. Both selectors chose the second image.
        old = dict(group=1, display=1, iteration=2, annotated=0, slot=1,
                   scores=dict(hard=[1,1,0], quota8=[1,1,0], quota0=[0,0,0]))
        fields = {k:[0]*18 for k in ("cap", "length", "score", "first", "tie")}
        fields["length"][10] = fields["length"][16] = 2
        fields["first"][10] = fields["tie"][10] = fields["tie"][16] = 1
        fields["score"][16] = 1
        new = dict(group=0, display=1, iteration=2, annotated=0, slot=1,
                   primary=fields, preview=[-2, 1], swapped=1)
        args = (([None]*14+[old], [None]*6+[new]), (1,0), 1, 2, (1,1), [-2,1], True, left, right)
        self.assertEqual(link.grades(*args), [[0,1],[1,0]])
        fields["tie"][10] = 0
        with self.assertRaises(AssertionError):
            link.grades(*args)
        fields["tie"][10] = 1
        old["scores"]["quota8"] = [0,0,0]
        with self.assertRaises(AssertionError):
            link.grades(*args)

    def test_layout_in_both_orders(self):
        old = dict(weights=[list(range(384)), [1.]*384], div=[list(range(384))]*2)
        for flip in (0,1):
            w = old["weights"][::1-2*flip]
            desc, plan, _, _ = link.new.expected(w)
            batch = dict(plan=plan, details=dict(desc, cache_bytes=2*28*18*306*2*512))
            counts = Counter()
            link.check_layout(old, old, batch, flip, counts)
            self.assertEqual(counts["layouts"], 2)
            self.assertEqual(counts["changed_sites"], 0)
            self.assertEqual(counts["changed_positions"], 0)
            self.assertEqual(counts["changed_preview_masks"], 0)
            with self.assertRaises(AssertionError):
                link.check_layout(old, old, dict(batch, plan="wrong"), flip, counts)

"""One matched 16-row prefix and suffix batch at each count, total and direction."""
import math
import torch
from cord_pack import bits
from coverage_reader import causal
from retained_bank import Bank, offsets
from tail_design import digest
from tail_reader import Guard, Embeddings, generate, require, tensors
from onset_spec import check_layout, duplicate_pairs, DIRECTIONS, CAP


def column_check(tags, shifts, records, stage):
    # Use ordinal zero-based position IDs, independently of the kernel that forms offsets.
    checks = []
    for ids, bias, row in zip(tags.tolist(), shifts, records, strict=True):
        actual = [sum(t >= 0 and t//384 == j for t in ids) for j in DIRECTIONS]
        assert actual == row["counts"] and ids.count(-1) == 18
        w = row[stage][1:]
        expected = [0. if t < 0 else math.log(w[t//384]/actual[t//384]) for t in ids]
        checks.append((bias == torch.tensor(expected, device=bias.device, dtype=torch.float32)).all())
    require(checks)


def recipe(rows, stage):
    return [r[stage] for r in rows]


class PrefixGrid(Guard):
    """Keep Guard's suffix checks. Validate and apply the nonneutral prefill here."""
    def __init__(self, b, config):
        self.config = config
        self.rows = config["rows"]
        super().__init__(b, b.choices)
        assert self.cut == 18 + config["k"]
        self.anchors = duplicate_pairs(config["k"], config["total"])
        self.twins = [(0, 1), (2, 3), (8, 9), (10, 11)] + self.anchors
        # These inputs and complete prefill masks are duplicates, even before fork().
        q = torch.tensor([a for a, _ in self.twins], device=self.x.device)
        p = torch.tensor([c for _, c in self.twins], device=self.x.device)
        require([(z.index_select(0, q) == z.index_select(0, p)).all()
                 for z in (self.x, self.tags, self.prefix_bias, *tensors(self))])
        assert torch.equal(self.p[:, q], self.p[:, p])
        assert len(tensors(self)) == 2*self.depth

    def call(self, mask, p, **payload):
        if self.after is not None:
            return super().call(mask, p, **payload)
        # The parent Bank supplies a neutral causal mask. Its future entries stay forbidden.
        assert self.tags.shape == (16, self.cut) and torch.equal(p, self.prefill)
        assert mask.dtype == torch.float32 and mask.shape == (16, 1, self.cut, self.cut)
        steps = torch.arange(self.cut, device=p.device)
        future = steps[None, :] > steps[:, None]
        assert torch.equal(mask.isneginf(), future.expand_as(mask))
        assert not mask.masked_fill(future, 0).count_nonzero()
        digests = {}
        for stage in ("prefix", "suffix"):
            order, prior, counts = offsets(self.tags, self.n, recipe(self.rows, stage), None)
            assert order.tolist() == list(range(16))
            assert counts == [v["counts"] for v in self.rows]
            column_check(self.tags, prior, self.rows, stage)
            digests[stage] = bits(prior)
            if stage == "prefix":
                self.prefix_bias = prior
                actual = causal(self.cut, 0, p.device, prior)
                assert torch.equal(actual, mask + prior[:, None, None, :])
        self.bias_hashes = digests
        seen = set()
        def inspect(layer, args, kwargs):
            assert kwargs["attention_mask"] is actual and id(layer) not in seen
            seen.add(id(layer))
        stack = self.eng.net.model.language_model.layers
        handles = [v.self_attn.register_forward_pre_hook(inspect, with_kwargs=True) for v in stack]
        try:
            out = Bank.call(self, actual, p, **payload)
        finally:
            for handle in handles:
                handle.remove()
        self.checks = len(seen)
        assert self.checks == self.depth
        return out


def equal_rows(a, b, label):
    assert len(a) == len(b), (label, "size")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        assert x == y, (label, "row", i, "fields", sorted(t for t in x if x[t]!=y[t]))


def compare_tensors(old, current, label):
    assert len(old) == len(current), label
    for i, (x, y) in enumerate(zip(old, current, strict=True)):
        assert x.shape == y.shape and x.dtype == y.dtype, (label, "layout", i)
        if not torch.equal(x, y):
            bad = (x!=y).flatten(1).any(1).nonzero().flatten().tolist()
            diff = (x.float()-y.float()).abs().max().item()
            raise AssertionError((label, "tensor", i, "rows", bad, "max_abs", diff))
    return len(old)


def answers(bases, plan, config, cap=CAP, reference=None, capture=None, event=None):
    assert cap in (2, CAP)
    selection = check_layout(plan, config)
    first = Embeddings(bases[0], selection)
    bank = PrefixGrid(first, config)
    outputs, anchors, replays = [], [], []
    for i, base in enumerate(bases):
        if event is not None:
            event("prompt", index=i)
        wrapped = first if i == 0 else Embeddings(base, selection)
        row, logits = generate(bank, wrapped, recipe(bank.rows, "suffix"))
        assert max(a["generated"] for a in row["answers"]) <= cap
        assert wrapped.proof == first.proof and len(row["answers"]) == 16
        for a, b in bank.anchors:
            assert row["answers"][a] == row["answers"][b], ("native path", i, a, b)
            assert torch.equal(logits[a], logits[b]), ("native logits", i, a, b)
        # Real B at either onset is independent of the favored slot.
        anchors.append([bits(logits[j]) for j in (0, 4)])
        outputs.append(row)
        if i == 0 and capture is not None:
            if reference is None:
                assert not capture
                capture["prefix"] = [t.detach().clone() for t in tensors(bank)]
                capture["logits"] = [logits.detach().clone()]
            else:
                count = compare_tensors(capture["prefix"], tensors(bank), "repeat K/V")
                assert count == 2*bank.depth
                assert compare_tensors(capture["logits"], [logits], "repeat logits") == 1
                signature = bits(capture["logits"][0])
                capture.clear()
                record = reference(base, bank, config, row, logits, cap)
                assert record["logits"] == signature
                record.update(repeated_tensors=count, repeated_rows=logits.shape[0], repeated_logits=signature)
                replays.append(record)
    measurements = dict(plan=digest(selection), layout=first.proof, offsets=bank.bias_hashes,
                        anchors=anchors, twins=len(bank.twins), layers=bank.checks, outputs=outputs)
    assert measurements["layout"]["counts"] == [0]*8 + [config["k"]*3//8]*8
    return measurements, replays


def matching_directions(a, b):
    for j,(x, y) in enumerate(zip(a["outputs"], b["outputs"], strict=True)):
        for i in (0, 4):
            assert a["anchors"][j][i//4] == b["anchors"][j][i//4], ("real B logits", j, i)
            assert x["answers"][i] == y["answers"][i], ("real B path", j, i)

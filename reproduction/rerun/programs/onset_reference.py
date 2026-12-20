"""Replay prefix construction and full attention from one development prompt, without the grid masks."""
import math
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from cord_pack import bits
from operand_diagnostic import compare
from split_reference import assemble, independent, identical, pairs
from onset_grid import compare_tensors


def plan_rows(weights, k, total, d):
    # Build separate columns from the originally ranked sites and the two discrete copy rules.
    core, lists, copies = independent(weights, k, d)
    sites, sources, starts, factors = [], [], [], []
    for step in range(16):
        site_rule = (step//2) % 2
        ref = 2*(step//8) + site_rule
        pos, vals = lists[ref], copies[ref]
        sites.append(pos)
        sources.append(vals)
        assert set(core) <= set(pos)
        if step >= 8:
            assert set(vals) == set(core)
        else:
            assert pos == vals
        # P begins at first visual input at index 15. The first visible key there is itself.
        starts.append(15 if (step//4) % 2 else 18+k)
        pred_coeff = (7 if step % 2 else 4)*total//8
        physical = [sum(v//384 == j for v in pos) for j in range(2)]
        assert physical[d] == (7*k//8 if site_rule else k//2)
        factors.append([math.log((pred_coeff if j == d else total-pred_coeff)/n)
                        for j, n in enumerate(physical)])
    return sites, sources, starts, factors


def attention(device, order, starts, factors, length, n):
    # Entries in order are original absolute indices. A generated key always receives zero bias.
    x = torch.zeros((16, length), dtype=torch.float32, device=device)
    end = min(length, len(order[0]))
    assigns = [[a if 15 <= i < 399 else b if 401 <= i < 785 else 0.
                for i in sequence[:end]]
               for sequence, (a, b) in zip(order, factors, strict=True)]
    x[:, :end] = torch.tensor(assigns, device=device, dtype=torch.float32)
    queries = torch.arange(length-n, length, device=device)
    keys = torch.arange(length, device=device)
    visible = queries[None, :] >= torch.tensor(starts, device=device)[:, None]
    bias = x[:, None, None, :]*visible[:, None, :, None]
    return bias.masked_fill(keys[None, :] > queries[:, None], -torch.inf).contiguous()


def replay(base, bank, config, row, logits, cap, weights, progress):
    k, t, d = (config[s] for s in ("k", "total", "slot"))
    sites, src, starts, factors = plan_rows(weights, k, t, d)
    x, p, order = assemble(base, sites, src)
    cut, length, dev = k+18, x.shape[1], x.device
    assert torch.equal(bank.x, x[:, :cut]) and torch.equal(bank.p, p[:, :, :cut])
    assert bank.prefix.tolist() == [v[:cut] for v in order]
    e = base.eng
    calls = []
    def invoke(position, embeddings=None, ids=None, saved=None):
        previous = saved.get_seq_length() if saved is not None else 0
        count = position.shape[-1]
        mask = attention(dev, order, starts, factors, previous+count, count)
        args = dict(position_ids=position, attention_mask={"full_attention": mask},
                    return_dict=True, use_cache=True, logits_to_keep=1)
        if saved is not None:
            args["past_key_values"] = saved
        if ids is None:
            args["inputs_embeds"] = embeddings
        else:
            args["input_ids"] = ids
        seen = set()
        def check(layer, args_, kwargs):
            assert kwargs["attention_mask"] is mask and id(layer) not in seen
            seen.add(id(layer))
        hooks = [a.self_attn.register_forward_pre_hook(check, with_kwargs=True)
                 for a in e.net.model.language_model.layers]
        try:
            out = e.net(**args)
        finally:
            for h in hooks:
                h.remove()
        assert len(seen) == bank.depth and out.past_key_values.get_seq_length() == previous+count
        calls.append(dict(queries=count, columns=previous+count, mask=bits(mask), positions=bits(position)))
        return out

    with sdpa_kernel(SDPBackend.MATH):
        full = invoke(p.contiguous(), x.contiguous())
        direct = full.logits[:, -1].float().clone()
        del full
        first = invoke(p[:, :, :cut].contiguous(), x[:, :cut].contiguous())
        try:
            matched = identical(pairs(first.past_key_values), pairs(bank.cache))
        except AssertionError:
            compare_tensors(pairs(first.past_key_values), pairs(bank.cache), "reference K/V")
            raise
        out = invoke(p[:, :, cut:].contiguous(), x[:, cut:].contiguous(), saved=first.past_key_values)
        assert out.past_key_values.get_seq_length() == length
        split = out.logits[:, -1].float()
        assert compare_tensors([split], [logits], "reference logits") == 1
        assert matched == 2*bank.depth
        records = compare(direct, split)
        progress("first", k=k, total=t, slot=d, checks=records)
        assert min(a["cos"] for a in records) > .99
        paths = [[] for _ in range(16)]
        gaps = [[] for _ in range(16)]
        for j in range(cap):
            values = out.logits[:, -1].float()
            assert torch.isfinite(values).all()
            token = values.argmax(1, keepdim=True)
            pair = values.topk(2, dim=1).values
            margin = pair[:, 0]-pair[:, 1]
            for a, b, g, v in zip(paths, gaps, margin.tolist(), token[:, 0].tolist(), strict=True):
                if not a or a[-1] not in e.eos:
                    a.append(v)
                    b.append(g)
            if j+1 == cap or all(a[-1] in e.eos for a in paths):
                break
            out = invoke(p[:, :, -1:]+j+1, ids=token, saved=out.past_key_values)
        for i, a in enumerate(row["answers"]):
            assert paths[i] == a["tokens"], ("reference tokens", i)
            assert gaps[i] == a["gaps"], ("reference margins", i)
        assert len(calls) == 2+max(map(len, paths))
    return dict(matched=matched, calls=calls, records=records,
                logits=bits(split), direct=bits(direct), tokens=paths, gaps=gaps)

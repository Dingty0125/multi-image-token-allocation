"""Frozen Qwen2.5-VL inference with explicit image positions and physical compaction."""

from dataclasses import dataclass
from time import perf_counter

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


@dataclass
class Grid:
    features: torch.Tensor   # [H, W, D] after Qwen's own merger

    @property
    def shape(self):
        return tuple(self.features.shape[:2])


@dataclass
class View:
    values: torch.Tensor     # [K, D] in causal order
    coords: torch.Tensor     # [2, K], relative image row and column
    span: int                # first text coordinate following the image, relative to its start


def dense(grid):
    h, w = grid.shape
    idx = torch.arange(h * w, device=grid.features.device)
    return View(grid.features.flatten(0, 1), torch.stack((idx // w, idx % w)), max(h, w))


def clock():
    torch.cuda.synchronize()
    return perf_counter()


class Engine:
    """Each batch contains equally long views of the same question. There is no padding."""

    def __init__(self, folder):
        self.proc = AutoProcessor.from_pretrained(folder, use_fast=False, local_files_only=True)
        self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            folder, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, device_map={"": "cuda:0"},
        ).eval()
        self.tokenizer = self.proc.tokenizer
        self.device = self.net.device
        letters = [self.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(t) != 1 for t in letters) or len({t[0] for t in letters}) != 4:
            raise ValueError("expected four distinct single-token option identifiers")
        self.option_ids = torch.tensor([t[0] for t in letters], device=self.device)
        cfg = self.net.config
        self.image_id = cfg.image_token_id
        self.eos = self.net.generation_config.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
        if (cfg.vision_config.patch_size, cfg.vision_config.spatial_merge_size) != (14, 2):
            raise ValueError("unexpected vision patch or merge size")

    def template(self, prompt):
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return self.proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True)

    def text(self, prompt):
        ids = self.tokenizer(self.template(prompt), add_special_tokens=False).input_ids
        if ids.count(self.image_id) != 1:
            raise ValueError("expected a single image placeholder")
        cut = ids.index(self.image_id)
        tokens = torch.tensor(ids, device=self.device, dtype=torch.long)
        x = self.net.get_input_embeddings()(tokens)
        return x[:cut], x[cut + 1:]

    def pixels(self, image):
        out = self.proc.image_processor(images=image, do_resize=False, return_tensors="pt")
        t, h, w = out.image_grid_thw[0].tolist()
        if (t, h * 14, w * 14) != (1, image.height, image.width) or h % 2 or w % 2:
            raise ValueError("grid mismatch")
        return out.pixel_values.to(self.device), out.image_grid_thw.to(self.device), (h // 2, w // 2)

    def encode(self, pixels):
        values, grid_thw, shape = pixels
        (x,) = self.net.get_image_features(values, grid_thw)
        return Grid(x.reshape(*shape, -1))

    def pack(self, text, views):
        before, after = text
        b, k = len(views), len(views[0].values)
        start = len(before)
        values = torch.stack([v.values for v in views])
        embeddings = torch.cat((before.expand(b, -1, -1), values, after.expand(b, -1, -1)), dim=1)
        pos = torch.empty(3, b, embeddings.shape[1], dtype=torch.long, device=self.device)
        pos[:, :, :start] = torch.arange(start, device=self.device)
        pos[0, :, start:start+k] = start
        pos[1:, :, start:start+k] = start + torch.stack([v.coords for v in views], dim=1)
        end = torch.tensor([v.span + start for v in views], device=self.device).unsqueeze(1)
        pos[:, :, start+k:] = end + torch.arange(len(after), device=self.device)
        return embeddings, pos

    def prefill(self, packed):
        embeddings, pos = packed
        out = self.net(inputs_embeds=embeddings, position_ids=pos,
                       use_cache=True, return_dict=True, logits_to_keep=1)
        if out.past_key_values.get_seq_length() != embeddings.shape[1]:
            raise RuntimeError("physical KV cache length differs from the packed sequence")
        return out.logits[:, -1], out.past_key_values, pos[:, :, -1:]

    def decode(self, prefilled, limit, fixed=False):
        """Advance physical cache positions and rotary positions separately."""
        logits, cache, last_position = prefilled
        finished = torch.zeros(logits.shape[0], device=self.device, dtype=torch.bool)
        ids = []
        for step in range(limit):
            token = logits.argmax(dim=-1, keepdim=True)
            ids.append(token)
            if step + 1 == limit:
                break
            if not fixed:
                for stop in self.eos:
                    finished |= token[:, 0].eq(stop)
                if finished.all().item():
                    break
            out = self.net(input_ids=token, past_key_values=cache,
                           position_ids=last_position + step + 1, use_cache=True,
                           return_dict=True, logits_to_keep=1)
            cache, logits = out.past_key_values, out.logits[:, -1]
        return torch.cat(ids, dim=1)

    def unpack(self, tokens):
        predictions = []
        for ids in tokens.tolist():
            stop = next((j for j, t in enumerate(ids) if t in self.eos), len(ids))
            answer = self.tokenizer.decode(ids[:stop], skip_special_tokens=True).strip()
            predictions.append(dict(pred=answer, generated=min(stop + 1, len(ids)), capped=stop == len(ids)))
        return predictions

    def predict(self, text, views, limit):
        x = self.prefill(self.pack(text, views))
        logits = x[0].float().topk(2, dim=-1).values
        pred = self.unpack(self.decode(x, limit))
        for row, margin in zip(pred, (logits[:, 0] - logits[:, 1]).tolist(), strict=True):
            row["margin"] = margin
        return pred

    def choice(self, text, views):
        """Score single-token A–D continuations and record the unrestricted top token."""
        logits, _, _ = self.prefill(self.pack(text, views))
        choices = logits.index_select(1, self.option_ids).float()
        ids = logits.argmax(dim=-1, keepdim=True)
        raw = self.unpack(ids)
        result = []
        for scores, greedy, token in zip(choices.tolist(), raw, ids[:, 0].tolist(), strict=True):
            order = sorted(range(4), key=scores.__getitem__, reverse=True)
            result.append(dict(pred="ABCD"[order[0]], generated=1, capped=False,
                               unconstrained=greedy["pred"], unconstrained_id=token,
                               option_logits=scores,
                               margin=scores[order[0]] - scores[order[1]]))
        return result

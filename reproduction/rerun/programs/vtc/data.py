"""Versioned public inputs, image-level splits and task scoring."""

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
LARGE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MODELS = {"3b": MODEL, "7b": LARGE_MODEL}
CHART = "HuggingFaceM4/ChartQA"
STAR = "Lin-Chen/MMStar"
REVISIONS = {
    MODEL: "66285546d2b821cf421d4f5eb2576359d3770cd3",
    LARGE_MODEL: "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    CHART: "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
    STAR: "bc98d668301da7b14f648724866e57302778ab27",
}
FILES = {
    "dev": (CHART, "data/val-00000-of-00001-0f11003c77497969.parquet"),
    "test": (CHART, "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"),
    "mmstar": (STAR, "mmstar.parquet"),
}


def root_for(cache, repo):
    return Path(cache) / repo / REVISIONS[repo]


@dataclass(frozen=True)
class Item:
    split: str
    row: int
    group: str
    stratum: str
    question: str
    answer: str
    raw: bytes

    def image(self):
        with Image.open(io.BytesIO(self.raw)) as im:
            return im.convert("RGB")

    def prompt(self):
        if self.split == "mmstar":
            return self.question + "\nAnswer with the option's letter from the given choices directly."
        return self.question + "\nAnswer the question with a single word or phrase."


def group_items(cache, split, seed):
    """Use the full SHA-256 of the encoded image for paired splits and inference reuse."""
    import pyarrow.parquet as pq

    repo, name = FILES[split]
    records = pq.read_table(root_for(cache, repo) / name)
    grouped = {}
    for i, row in enumerate(records.to_pylist()):
        # MMStar stores binary JPEGs. ChartQA uses an Arrow image struct.
        raw = row["image"] if split == "mmstar" else row["image"]["bytes"]
        if not isinstance(raw, bytes) or not raw:
            raise ValueError(f"no image bytes at {split} row {i}")
        group = hashlib.sha256(raw).hexdigest()
        if split == "mmstar":
            question, answer, stratum = row["question"], row["answer"], row["category"]
            if answer not in {"A", "B", "C", "D"}:
                raise ValueError(f"unexpected multiple-choice label in row {i}")
        else:
            question, (answer,) = row["query"], row["label"]
            stratum = {0: "human", 1: "augmented"}[row["human_or_machine"]]
        item = Item(split, i, group, stratum, question, answer, raw)
        grouped.setdefault(group, []).append(item)
    order = sorted(grouped, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).digest())
    return [grouped[g] for g in order]


def grid_image(image, max_tokens=640, minimum=192, multiple=2):
    """Bicubic image with a controlled post-merger grid (height, width)."""
    w, h = image.size
    target = max(minimum, min(max_tokens, w * h / 28**2))
    scale = math.sqrt(target / (h * w))
    def snap(side):
        return 28 * multiple * max(1, round(side * scale / multiple))
    return image.resize((snap(w), snap(h)), Image.Resampling.BICUBIC)


def reduce_pixels(high, factor=2):
    w, h = high.size
    if w % (28 * factor) or h % (28 * factor):
        raise ValueError("image grid must be divisible by the reduction factor")
    return high.resize((w // factor, h // factor), Image.Resampling.BICUBIC)


def _number(text):
    try:
        return float(text.rstrip("%")) / 100 if text.endswith("%") else float(text)
    except ValueError:
        return None


def score(split, gold, prediction):
    """Answer-only scoring. ChartQA follows the Pix2Struct relaxed metric."""
    gold, pred = gold.strip(), prediction.strip()
    if split == "mmstar":
        return int(gold == pred.upper())
    x, y = _number(gold), _number(pred)
    if x and y is not None:
        return int(abs(y - x) / abs(x) <= 0.05)
    return int(gold.lower() == pred.lower())

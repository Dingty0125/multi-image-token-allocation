"""Global max-min traversal adapted from DivPrune (Ranjbar Alvar et al.,
CVPR 2025, Algorithm 1, https://arxiv.org/html/2503.02175v1).

Here the candidates are Qwen2.5-VL post-merger vectors. We compute the entire
ranking in CPU float32, then partition it into four consecutive equal groups.
The evaluation restores raster order and original positions for every nonempty
union of these groups, including unions that are not greedy prefixes.
"""

import numpy as np


def diverse_groups(features):
    """Return four ranking quartiles of flat raster indices, without cell quotas."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite, nonempty H x W x D features")
    h, w, dim = x.shape
    if h % 2 or w % 2:
        raise ValueError("expected an even grid on both axes")
    x = x.reshape(h * w, dim)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    normalized = x / np.maximum(norms, np.float32(1e-12))
    distance = 1 - np.clip(normalized @ normalized.T, -1, 1)
    if distance.dtype != np.float32:
        raise TypeError("expected float32 cosine distances")

    # Seed with the point whose nearest *other* point is farthest away.
    # argmax resolves ties by the lowest index in the original raster.
    np.fill_diagonal(distance, np.inf)
    order = np.empty(h * w, dtype=np.int64)
    order[0] = distance.min(axis=1).argmax()
    closest = distance[order[0]].copy()
    closest[order[0]] = -np.inf
    for i in range(1, len(order)):
        new = closest.argmax()
        order[i] = new
        np.minimum(closest, distance[new], out=closest)
        closest[new] = -np.inf
    if not np.array_equal(np.sort(order), np.arange(h * w)):
        raise AssertionError("ranking does not cover the grid exactly once")
    return order.reshape(4, -1)

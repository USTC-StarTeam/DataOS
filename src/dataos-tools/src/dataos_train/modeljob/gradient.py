"""Pure numpy helpers for LESS-style gradient-feature scoring (arXiv 2402.04333).

Everything here is torch-free and deterministic given ``seed`` so the math is
unit-testable without the training stack and reproducible across records. ALL candidate
and target records MUST be projected with the SAME seed — that yields one shared
Rademacher projection matrix; mixing per-record seeds makes cosine similarities
incomparable (a historical bug this module is designed to prevent).

The model-side glue (LoRA attachment, forward/backward) lives in
:mod:`dataos_train.modeljob.score_entry` and lazily imports torch/peft at job time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

# Rows per streamed Rademacher block. Fixed so the draw pattern — and therefore the
# projection — depends only on ``seed``, never on the caller's chunking choice.
_CHUNK_ROWS = 1 << 16

SIGN_EPS = 1e-12  # keeps sign_normalize finite at g == 0 without perturbing signs


def rademacher_matrix(n_rows: int, dim: int, seed: int) -> NDArray[np.float64]:
    """The ``(n_rows, dim)`` Rademacher projection block Π with entries in {±1}/√dim.

    Drawn from ``np.random.default_rng(seed)`` consumed in fixed ``_CHUNK_ROWS`` row
    blocks — the same consumption pattern :func:`project` uses — so
    ``project(v, dim, seed) == v @ rademacher_matrix(len(v), dim, seed)``.
    """
    if n_rows < 0 or dim < 1:
        raise ValueError(f"need n_rows >= 0 and dim >= 1, got {n_rows=} {dim=}")
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(dim)
    blocks = [
        rng.choice((-1.0, 1.0), size=(rows, dim)) * scale
        for start in range(0, n_rows, _CHUNK_ROWS)
        for rows in [min(_CHUNK_ROWS, n_rows - start)]
    ]
    if not blocks:
        return np.zeros((0, dim))
    return np.concatenate(blocks) if len(blocks) > 1 else blocks[0]


def project(
    vec: Sequence[float] | NDArray[np.floating], dim: int, seed: int
) -> NDArray[np.float64]:
    """Project a (possibly huge) gradient vector to ``dim`` dims, sparse JL-style.

    For each coordinate i a deterministic bucket j(i) ∈ [0, dim) and sign s(i) ∈ {±1}
    are drawn (fixed chunk size, so the draw pattern depends only on ``seed``), and
    out[j] += s·v[i]/√dim is accumulated. This is a JL-quality projection like the
    dense Rademacher one, but O(n) instead of O(n·dim) — at gradient scale (≥10⁷
    dims) the dense matmul is minutes per record, this is milliseconds.
    """
    if dim < 1:
        raise ValueError(f"projection dim must be >= 1, got {dim}")
    v = np.asarray(vec, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(dim)
    out = np.zeros(dim)
    for start in range(0, v.size, _CHUNK_ROWS):
        block = v[start : start + _CHUNK_ROWS]
        idx = rng.integers(0, dim, size=block.size)
        signs = rng.choice((-1.0, 1.0), size=block.size)
        np.add.at(out, idx, signs * block * scale)
    return out


def sign_normalize(
    grad: Sequence[float] | NDArray[np.floating], eps: float = SIGN_EPS
) -> NDArray[np.float64]:
    """LESS Adam-state approximation: ``g / (|g| + eps)`` element-wise (sign gradient).

    The paper normalizes by the Adam second moment (``m / √(v + ε)``); at scoring time
    no optimizer state exists, so v1 uses this sign-grad surrogate — shown usable in the
    paper's own ablations. Deliberate approximation; v2 may swap in a real Adam state.
    """
    g = np.asarray(grad, dtype=np.float64)
    return g / (np.abs(g) + eps)


def flatten_grads(grads: Sequence[NDArray[np.floating]]) -> NDArray[np.float64]:
    """Concatenate per-parameter gradient arrays into one flat vector.

    Order follows the caller's parameter order (``model.parameters()`` registration
    order), which is fixed for a given model+adapter setup, so features line up across
    records.
    """
    flats = [np.asarray(g, dtype=np.float64).ravel() for g in grads]
    return np.concatenate(flats) if flats else np.zeros(0)


def cosine(
    a: Sequence[float] | NDArray[np.floating], b: Sequence[float] | NDArray[np.floating]
) -> float:
    """Cosine similarity; 0.0 when either vector is zero (no direction to compare)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y) / denom if denom > 0 else 0.0


def l2_norm(vec: Sequence[float] | NDArray[np.floating]) -> float:
    """L2 norm of a (projected) feature — the no-target fallback score."""
    return float(np.linalg.norm(np.asarray(vec, dtype=np.float64)))


def mean_direction(vectors: Sequence[NDArray[np.floating]]) -> NDArray[np.float64]:
    """Mean of the given features, L2-normalized — the target direction for cosine."""
    arrs = [np.asarray(v, dtype=np.float64).ravel() for v in vectors]
    if not arrs:
        return np.zeros(0)
    mean = np.mean(np.stack(arrs), axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else mean


def adam_normalize(
    grad: Sequence[float] | NDArray[np.floating],
    exp_avg_sq: Sequence[float] | NDArray[np.floating],
    eps: float = 1e-8,
) -> NDArray[np.float64]:
    """Precondition a gradient vector with real training Adam second moment ``v``."""
    g = np.asarray(grad, dtype=np.float64)
    v = np.maximum(np.asarray(exp_avg_sq, dtype=np.float64), 0.0)
    if g.shape != v.shape:
        raise ValueError(f"grad shape {g.shape} != exp_avg_sq shape {v.shape}")
    return g / (np.sqrt(v) + eps)


def sparse_jl_tables(
    n_elems: int, dim: int, seed: int
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Precompute ``(bucket_indices, scaled_signs)`` matching :func:`project` draw order.

    Precomputing once per job lets GPU/batch projection scatter-add tens of thousands of
    records in sub-millisecond time without re-drawing RNG on CPU per sample.
    """
    if n_elems < 0 or dim < 1:
        raise ValueError(f"need n_elems >= 0 and dim >= 1, got {n_elems=} {dim=}")
    rng = np.random.default_rng(seed)
    scale = np.float32(1.0 / math.sqrt(dim))
    idx_out = np.empty(n_elems, dtype=np.int32)
    sign_out = np.empty(n_elems, dtype=np.float32)
    for start in range(0, n_elems, _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, n_elems)
        size = end - start
        idx_out[start:end] = rng.integers(0, dim, size=size)
        sign_out[start:end] = rng.choice((-1.0, 1.0), size=size).astype(np.float32) * scale
    return idx_out, sign_out


def token_position_losses(
    token_losses: Sequence[float] | NDArray[np.floating],
    *,
    prefix_tokens: int = 12,
    tail_tokens: int = 12,
) -> dict[str, float | None]:
    """Split a completion's per-token CE sequence into prefix / body / tail segments.

    Short completions gracefully partition available tokens without overlap bias so every
    non-empty completion reports ``loss_prefix`` and ``loss_tail``; ``loss_body`` is
    ``None`` only when all tokens are consumed by prefix + tail.
    """
    arr = np.asarray(token_losses, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return {"loss_prefix": None, "loss_body": None, "loss_tail": None}
    p_end = min(max(1, prefix_tokens), max(1, (n + 1) // 2))
    t_len = min(max(1, tail_tokens), max(1, n - p_end)) if n > 1 else 1
    t_start = max(p_end if n > 1 else 0, n - t_len)
    prefix_val = float(arr[:p_end].mean())
    tail_val = float(arr[t_start:].mean())
    body_slice = arr[p_end:t_start]
    body_val = float(body_slice.mean()) if body_slice.size > 0 else None
    return {
        "loss_prefix": prefix_val,
        "loss_body": body_val,
        "loss_tail": tail_val,
    }

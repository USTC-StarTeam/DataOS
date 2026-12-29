"""In-process batched model scoring bridge for offline model-aware operators.

Eliminates separate ``modeljob`` boilerplate and Arrow row-index misalignment when running
``DynamicsWindowSelector``, ``DynamicsAttributionSelector``, ``LessSelector``, ``IFDEvaluator``,
or ``PerplexityEvaluator`` inside ``build_data.py``.

``torch``, ``transformers``, and ``peft`` are imported lazily inside the scoring calls so
importing :mod:`dataos_operator` stays completely lightweight on CPU/login hosts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dataos_operator.core.chat_formats import (
    coerce_text,
    format_llamafactory_alpaca,
    normalize_chat_messages,
)
from dataos_operator.core.contracts import Record, set_field
from dataos_operator.dataset import Dataset
from dataos_operator.view import DatasetView

_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant", "system": "system"}
_LORA_CANDIDATES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_CHUNK_ROWS = 1 << 16
_SIGN_EPS = 1e-12


def resolve_model_path(model_path: str | None = None) -> str | None:
    """Resolve an explicit model path or fall back to ``DATAOS_PARENT_MODEL``."""
    candidate = (model_path or os.environ.get("DATAOS_PARENT_MODEL") or "").strip()
    return candidate or None


def extract_chat_messages(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """Convert any common DataOS record (messages / ShareGPT / Alpaca / QA) to chat turns."""
    if isinstance(record.get("messages"), Sequence) and not isinstance(
        record.get("messages"), str | bytes
    ):
        sys_msg, turns = normalize_chat_messages(record["messages"], strict=False)
        out: list[dict[str, str]] = []
        resolved_sys = record.get("system") if record.get("system") is not None else sys_msg
        if resolved_sys:
            out.append({"role": "system", "content": coerce_text(resolved_sys)})
        out.extend({"role": str(m["role"]), "content": coerce_text(m["content"])} for m in turns)
        if out and out[-1]["role"] == "assistant":
            return out

    if isinstance(record.get("conversations"), Sequence) and not isinstance(
        record.get("conversations"), str | bytes
    ):
        out = []
        if record.get("system"):
            out.append({"role": "system", "content": coerce_text(record["system"])})
        for turn in record["conversations"]:
            if not isinstance(turn, Mapping):
                continue
            role = _SHAREGPT_ROLES.get(
                str(turn.get("from", turn.get("role", "user"))).lower(),
                "user",
            )
            val = turn.get("value", turn.get("content", ""))
            out.append({"role": role, "content": coerce_text(val)})
        if out and out[-1]["role"] == "assistant":
            return out

    if isinstance(record.get("texts"), Sequence) and not isinstance(
        record.get("texts"), str | bytes
    ):
        out = []
        for item in record["texts"]:
            if not isinstance(item, Mapping):
                continue
            if "user" in item and "assistant" in item:
                out.append({"role": "user", "content": coerce_text(item["user"])})
                out.append({"role": "assistant", "content": coerce_text(item["assistant"])})
            elif "role" in item:
                out.append(
                    {"role": str(item["role"]), "content": coerce_text(item.get("content", ""))}
                )
        if out and out[-1]["role"] == "assistant":
            return out

    query_val = None
    for qk in ("instruction", "prompt", "query", "question", "text"):
        if record.get(qk) is not None:
            query_val = coerce_text(record[qk])
            break
    if query_val is None:
        query_val = ""
    if record.get("input"):
        inp = coerce_text(record["input"])
        query_val = f"{query_val}\n{inp}" if query_val else inp

    resp_val = None
    for ak in ("output", "response", "answer", "completion", "target"):
        if record.get(ak) is not None:
            resp_val = coerce_text(record[ak])
            break
    if resp_val is None:
        resp_val = ""

    out = []
    if record.get("system"):
        out.append({"role": "system", "content": coerce_text(record["system"])})
    out.append({"role": "user", "content": query_val})
    out.append({"role": "assistant", "content": resp_val})
    return out


def format_prompt_and_full(
    record: Mapping[str, Any], tokenizer: Any | None = None
) -> tuple[str, str, str]:
    """Return ``(prompt_text, full_text, response_text)`` aligned for completion masking."""
    msgs = extract_chat_messages(record)
    if not msgs or msgs[-1]["role"] != "assistant":
        return "Assistant: ", "Assistant: ", ""
    prompt_msgs = msgs[:-1]
    response_text = msgs[-1]["content"]

    has_template = bool(tokenizer is not None and getattr(tokenizer, "chat_template", None))
    if has_template:
        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            return prompt_text, full_text, response_text
        except Exception:  # noqa: BLE001 — fall back cleanly when template rejects empty system/etc.
            pass

    parts: list[str] = []
    for m in prompt_msgs:
        role = m["role"]
        if role == "system":
            parts.append(f"System: {m['content']}")
        elif role == "assistant":
            parts.append(f"Assistant: {m['content']}")
        else:
            parts.append(format_llamafactory_alpaca(m["content"]))
    prompt_text = ("\n\n".join(parts) + "\n\nAssistant: ") if parts else "Assistant: "
    return prompt_text, prompt_text + response_text, response_text


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def _iter_records(data: Any) -> list[Record]:
    if isinstance(data, DatasetView):
        return [data[i] for i in range(len(data))]
    if isinstance(data, Dataset):
        return data.to_records()
    return [dict(r) for r in data]


def _load_causal_lm(
    model_path: str, model_params: Mapping[str, Any] | None = None
) -> tuple[Any, Any, str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    params = dict(model_params or {})
    tok_kw = {
        k: v
        for k, v in params.items()
        if k in {"trust_remote_code", "revision", "use_fast", "token", "local_files_only"}
    }
    tok = AutoTokenizer.from_pretrained(model_path, **tok_kw)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kw = dict(params)
    if device == "cuda" and "torch_dtype" not in model_kw and "dtype" not in model_kw:
        model_kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kw)
    if "device_map" not in model_kw:
        model = model.to(device)
    model.eval()
    return model, tok, device, torch


def _batched_completion_losses(
    model: Any,
    tok: Any,
    torch_mod: Any,
    device: str,
    triples: Sequence[tuple[str, str]],
    *,
    batch_size: int = 16,
    max_length: int = 1024,
) -> list[float | None]:
    """Compute per-sample mean completion cross-entropy over ``(prompt_text, full_text)`` pairs."""
    out: list[float | None] = []
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        with torch_mod.no_grad():
            for start in range(0, len(triples), batch_size):
                chunk = triples[start : start + batch_size]
                prompts = [p for p, _ in chunk]
                fulls = [f for _, f in chunk]
                enc = tok(
                    fulls,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
                if input_ids.size(1) <= 1:
                    out.extend([None] * len(chunk))
                    continue
                per_tok = torch_mod.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    input_ids[:, 1:].reshape(-1),
                    reduction="none",
                ).view(input_ids.size(0), -1)
                valid_next = attn_mask[:, 1:].bool()
                for i, prompt_text in enumerate(prompts):
                    p_ids = tok(
                        prompt_text,
                        truncation=True,
                        max_length=max_length,
                        add_special_tokens=True,
                    )["input_ids"]
                    seq_len = int(attn_mask[i].sum().item())
                    f_ids = input_ids[i, :seq_len].tolist()
                    scored_from = max(_common_prefix_len(p_ids, f_ids) - 1, 0)
                    mask = torch_mod.zeros_like(per_tok[i], dtype=torch_mod.bool)
                    mask[scored_from:] = valid_next[i][scored_from:]
                    vals = per_tok[i][mask]
                    out.append(float(vals.mean().item()) if vals.numel() > 0 else None)
    finally:
        tok.padding_side = orig_side
    return out


def compute_loss_scores(
    data: Any,
    model_path: str | None = None,
    *,
    batch_size: int = 16,
    max_length: int = 1024,
    include_ifd: bool = False,
    model_params: Mapping[str, Any] | None = None,
    cache_jsonl_path: str | Path | None = None,
) -> tuple[list[float | None], list[float | None] | None]:
    """Return 0..N-1 aligned ``(losses, unconditional_losses_or_None)`` for ``data``."""
    resolved = resolve_model_path(model_path)
    if not resolved:
        raise ValueError(
            "model_path is required (pass model_path=... or set DATAOS_PARENT_MODEL)"
        )
    records = _iter_records(data)
    if not records:
        return [], ([] if include_ifd else None)

    model, tok, device, torch_mod = _load_causal_lm(resolved, model_params)
    cond_pairs: list[tuple[str, str]] = []
    uncond_pairs: list[tuple[str, str]] = []
    nonempty_flags: list[bool] = []
    for rec in records:
        p_txt, f_txt, r_txt = format_prompt_and_full(rec, tok)
        has_resp = bool(r_txt and r_txt.strip())
        nonempty_flags.append(has_resp)
        cond_pairs.append((p_txt, f_txt))
        if include_ifd:
            uncond_pairs.append(("Assistant: ", f"Assistant: {r_txt}"))

    losses = _batched_completion_losses(
        model, tok, torch_mod, device, cond_pairs, batch_size=batch_size, max_length=max_length
    )
    losses = [val if ok else None for val, ok in zip(losses, nonempty_flags, strict=True)]

    uncond_losses: list[float | None] | None = None
    if include_ifd:
        raw_uncond = _batched_completion_losses(
            model,
            tok,
            torch_mod,
            device,
            uncond_pairs,
            batch_size=batch_size,
            max_length=max_length,
        )
        uncond_losses = [
            val if ok else None for val, ok in zip(raw_uncond, nonempty_flags, strict=True)
        ]

    del model
    if device == "cuda":
        torch_mod.cuda.empty_cache()

    target_cache = cache_jsonl_path
    if target_cache is None and os.environ.get("DATAOS_SCORE_CACHE_DIR"):
        digest = hashlib.sha1(
            f"{resolved}:{len(records)}:{include_ifd}:{max_length}".encode()
        ).hexdigest()[:12]
        target_cache = Path(os.environ["DATAOS_SCORE_CACHE_DIR"]) / f"scores_{digest}.jsonl"
    if target_cache is not None:
        out_p = Path(target_cache)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for idx, loss_val in enumerate(losses):
            row: dict[str, Any] = {"index": idx, "loss": loss_val, "score": loss_val}
            if uncond_losses is not None:
                u_val = uncond_losses[idx]
                row["loss_without_query"] = u_val
                row["ifd"] = (
                    loss_val / max(u_val, 1e-8)
                    if (loss_val is not None and u_val is not None and u_val > 0)
                    else None
                )
            lines.append(json.dumps(row, ensure_ascii=False))
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return losses, uncond_losses


def score_loss(
    data: Any,
    model_path: str | None = None,
    *,
    batch_size: int = 16,
    max_length: int = 1024,
    score_key: str = "metadata.runtime.loss",
    include_ifd: bool = False,
    ifd_key: str = "metadata.ifd",
    cache_jsonl_path: str | Path | None = None,
) -> Any:
    """Score a ``Dataset`` or ``DatasetView`` in-place with exact 0..N-1 row alignment."""
    losses, uncond = compute_loss_scores(
        data,
        model_path=model_path,
        batch_size=batch_size,
        max_length=max_length,
        include_ifd=include_ifd,
        cache_jsonl_path=cache_jsonl_path,
    )
    ifd_vals = None
    if include_ifd and uncond is not None:
        ifd_vals = [
            (c / max(u, 1e-8)) if (c is not None and u is not None and u > 0) else None
            for c, u in zip(losses, uncond, strict=True)
        ]

    if isinstance(data, DatasetView):
        cols: dict[str, Sequence[Any]] = {score_key: losses}
        if ifd_vals is not None:
            cols[ifd_key] = ifd_vals
        return data.with_columns(cols)

    records = _iter_records(data)
    enriched: list[Record] = []
    for idx, rec in enumerate(records):
        updated: Record = set_field(rec, score_key, losses[idx])
        if ifd_vals is not None:
            updated = set_field(updated, ifd_key, ifd_vals[idx])
        enriched.append(updated)
    return Dataset.from_records(enriched)


def _sparse_jl_tables(
    n_elems: int, dim: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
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


def _detect_lora_targets(model: Any) -> list[str] | str:
    import torch.nn as nn

    found: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in _LORA_CANDIDATES:
                found.add(leaf)
    return sorted(found) if found else "all-linear"


def compute_gradient_features(
    datasets_to_project: Sequence[Any],
    model_path: str | None = None,
    *,
    projection_dim: int = 512,
    projection_seed: int = 42,
    lora_r: int = 8,
    max_length: int = 1024,
    model_params: Mapping[str, Any] | None = None,
) -> list[np.ndarray]:
    """Project one or more datasets into a shared-seed ``[N_k, projection_dim]`` gradient space."""
    resolved = resolve_model_path(model_path)
    if not resolved:
        raise ValueError(
            "model_path is required (pass model_path=... or set DATAOS_PARENT_MODEL)"
        )
    record_lists = [_iter_records(ds) for ds in datasets_to_project]
    if all(len(r) == 0 for r in record_lists):
        return [np.zeros((0, projection_dim), dtype=np.float32) for _ in record_lists]

    from peft import LoraConfig, get_peft_model

    base, tok, device, torch_mod = _load_causal_lm(resolved, model_params)
    base.requires_grad_(False)
    targets = _detect_lora_targets(base)
    peft_model = get_peft_model(
        base,
        LoraConfig(r=lora_r, target_modules=targets, task_type="CAUSAL_LM"),
    )
    peft_model.train()

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    total = sum(int(p.numel()) for p in lora_params)
    idx_np, sign_np = _sparse_jl_tables(total, projection_dim, projection_seed)
    slices: list[tuple[Any, Any]] = []
    offset = 0
    for p in lora_params:
        n = int(p.numel())
        idx_t = torch_mod.from_numpy(idx_np[offset : offset + n]).to(
            device=device, dtype=torch_mod.long
        )
        sign_t = torch_mod.from_numpy(sign_np[offset : offset + n]).to(
            device=device, dtype=torch_mod.float32
        )
        slices.append((idx_t, sign_t))
        offset += n

    def _project_one(rec: Record) -> np.ndarray | None:
        p_txt, f_txt, r_txt = format_prompt_and_full(rec, tok)
        if not r_txt or not r_txt.strip():
            return None
        enc = tok(f_txt, return_tensors="pt", truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        if ids.size(1) <= 1:
            return None
        logits = peft_model(input_ids=ids, attention_mask=attn).logits.float()
        per_tok = torch_mod.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            ids[:, 1:].reshape(-1),
            reduction="none",
        ).view(1, -1)
        p_ids = tok(
            p_txt, truncation=True, max_length=max_length, add_special_tokens=True
        )["input_ids"]
        seq_len = int(attn[0].sum().item())
        scored_from = max(_common_prefix_len(p_ids, ids[0, :seq_len].tolist()) - 1, 0)
        mask = torch_mod.zeros_like(per_tok[0], dtype=torch_mod.bool)
        mask[scored_from:] = attn[0, 1:].bool()[scored_from:]
        vals = per_tok[0][mask]
        if vals.numel() == 0:
            return None
        peft_model.zero_grad(set_to_none=True)
        vals.mean().backward()

        out = torch_mod.zeros(projection_dim, device=device, dtype=torch_mod.float32)
        has_grad = False
        for p, (idx_t, sign_t) in zip(lora_params, slices, strict=True):
            if p.grad is None:
                continue
            has_grad = True
            g = p.grad.detach().reshape(-1).float()
            normed = g / (g.abs() + _SIGN_EPS)
            out.index_add_(0, idx_t, normed * sign_t)
        return out.detach().cpu().numpy().astype(np.float32) if has_grad else None

    matrices: list[np.ndarray] = []
    for recs in record_lists:
        mat = np.zeros((len(recs), projection_dim), dtype=np.float32)
        for i, rec in enumerate(recs):
            vec = _project_one(rec)
            if vec is not None:
                mat[i] = vec
        matrices.append(mat)

    if device == "cuda":
        torch_mod.cuda.empty_cache()
    return matrices


def score_gradients(
    data: Any,
    model_path: str | None = None,
    *,
    target_data: Any | None = None,
    projection_dim: int = 512,
    projection_seed: int = 42,
    lora_r: int = 8,
    max_length: int = 1024,
    score_key: str = "metadata.less.score",
    cache_dir: str | Path | None = None,
) -> Any:
    """Compute LESS-style projected gradient scores on ``data`` (aligned 0..N-1)."""
    groups = [data] + ([target_data] if target_data is not None else [])
    mats = compute_gradient_features(
        groups,
        model_path=model_path,
        projection_dim=projection_dim,
        projection_seed=projection_seed,
        lora_r=lora_r,
        max_length=max_length,
    )
    cand_mat = mats[0]
    target_mat = mats[1] if len(mats) > 1 else None

    if cache_dir is not None or os.environ.get("DATAOS_SCORE_CACHE_DIR"):
        cdir = Path(cache_dir or os.environ["DATAOS_SCORE_CACHE_DIR"])
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "features.npy", cand_mat)
        if target_mat is not None:
            np.save(cdir / "target_features.npy", target_mat)

    norms = np.linalg.norm(cand_mat, axis=1)
    if target_mat is not None and len(target_mat) > 0:
        t_norms = np.linalg.norm(target_mat, axis=1, keepdims=True)
        t_valid = t_norms.ravel() > 1e-12
        if np.any(t_valid):
            t_dir = (target_mat[t_valid] / t_norms[t_valid]).mean(axis=0)
            d_norm = float(np.linalg.norm(t_dir))
            if d_norm > 1e-12:
                t_dir = t_dir / d_norm
            scores = [
                float(np.dot(cand_mat[i] / norms[i], t_dir)) if norms[i] > 1e-12 else 0.0
                for i in range(len(cand_mat))
            ]
        else:
            scores = [0.0] * len(cand_mat)
    else:
        scores = [float(v) for v in norms]

    if isinstance(data, DatasetView):
        return data.with_columns({score_key: scores})
    records = _iter_records(data)
    return Dataset.from_records(
        [set_field(rec, score_key, scores[idx]) for idx, rec in enumerate(records)]
    )

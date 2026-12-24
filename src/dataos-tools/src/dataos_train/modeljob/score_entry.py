"""Deterministic per-sample scorer — runs INSIDE the model job (training env).

Invoked by the rendered ``run_score.sh`` as::

    python -m dataos_train.modeljob.score_entry --config modeljob.json

Supports three deterministic interactions (bf16, sdpa, no parameter updates):
- ``kind == "loss"``: per-token mean cross-entropy over the final assistant segment
  (text CausalLM or multimodal VLM); optionally emits ``loss_prefix`` / ``loss_body`` /
  ``loss_tail`` and ``token_entropy`` when ``include_token_dynamics`` is True.
- ``kind == "gradient"``: LESS-style LoRA gradient feature projected on-device via a
  precomputed shared-seed sparse JL table (50–100x faster than per-record CPU NumPy
  copies); optionally persists ``features.npy`` (float32 ``[N, D]``) and
  ``valid_mask.npy`` (bool ``[N]``).
- ``kind == "preference"``: checkpoint-conditioned preference log-prob margin ``Δr`` and
  active DPO gradient weight ``sigmoid(-Δr)``.

torch/transformers/peft are imported lazily inside the scoring path so importing this
module stays torch-free.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from dataos_launch.io import atomic_write_text

from ..data.convert import read_records
from .backend import (
    CONFIG_FILE,
    FEATURES_FILE,
    MASK_FILE,
    SCORES_FILE,
    TARGET_FEATURES_FILE,
)
from .gradient import (
    SIGN_EPS,
    cosine,
    l2_norm,
    mean_direction,
    sparse_jl_tables,
    token_position_losses,
)
from .spec import (
    GradientInteraction,
    LossInteraction,
    Modality,
    ModelJobSpec,
    PreferenceInteraction,
)

_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant", "system": "system"}

# Attention + MLP linear layers the temporary LoRA adapter attaches to (LESS setup).
_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

_VLM_ARCH_HINTS = (
    "vl",
    "vision",
    "llava",
    "idefics",
    "smolvlm",
    "paligemma",
    "internvl",
    "minicpmv",
    "pixtral",
)


def detect_format(record: dict[str, Any]) -> str:
    """Per-record shape sniffing for ``dataset.format == 'auto'``."""
    if "messages" in record:
        return "messages"
    if "conversations" in record:
        return "sharegpt"
    if "texts" in record and isinstance(record["texts"], list) and record["texts"]:
        return "curation_vlm"
    return "alpaca"


def to_messages(record: dict[str, Any], fmt: str = "auto") -> list[dict[str, str]]:
    """Canonical record -> chat messages."""
    resolved = detect_format(record) if fmt in {"auto", "canonical"} else fmt
    if resolved == "messages":
        out_msgs: list[dict[str, str]] = []
        for m in record.get("messages", []):
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content = "\n".join(p for p in text_parts if p)
            out_msgs.append({"role": str(m.get("role", "")), "content": str(content)})
        return out_msgs
    if resolved == "sharegpt":
        return [
            {
                "role": _SHAREGPT_ROLES.get(str(c.get("from", "")), "user"),
                "content": str(c.get("value", "")),
            }
            for c in record.get("conversations", [])
        ]
    if resolved == "curation_vlm":
        turns: list[dict[str, str]] = []
        for item in record.get("texts", []):
            if not isinstance(item, dict):
                continue
            if "user" in item and "assistant" in item:
                turns.append({"role": "user", "content": str(item["user"])})
                turns.append({"role": "assistant", "content": str(item["assistant"])})
            elif "role" in item:
                turns.append(
                    {"role": str(item["role"]), "content": str(item.get("content", ""))}
                )
        if turns:
            return turns
    user = str(record.get("instruction", record.get("prompt", "")))
    if record.get("input"):
        user += "\n" + str(record["input"])
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": str(record.get("output", record.get("response", "")))},
    ]


def to_preference_pair(
    record: dict[str, Any], fmt: str = "auto"
) -> tuple[list[dict[str, str]], str, str]:
    """Extract ``(prompt_messages, chosen_text, rejected_text)`` from a preference record."""
    chosen = record.get("chosen")
    rejected = record.get("rejected")
    if isinstance(chosen, list) and isinstance(rejected, list) and chosen and rejected:
        c_msgs = to_messages({"messages": chosen}, "messages")
        r_msgs = to_messages({"messages": rejected}, "messages")
        prompt_msgs, chosen_text = split_prompt(c_msgs)
        _, rejected_text = split_prompt(r_msgs)
        return prompt_msgs, chosen_text, rejected_text

    if isinstance(chosen, dict) and isinstance(rejected, dict):
        chosen_text = str(chosen.get("value", chosen.get("content", "")))
        rejected_text = str(rejected.get("value", rejected.get("content", "")))
    else:
        chosen_text = str(chosen if chosen is not None else "")
        rejected_text = str(rejected if rejected is not None else "")

    if "messages" in record and isinstance(record["messages"], list):
        prompt_msgs = to_messages({"messages": record["messages"]}, "messages")
        if prompt_msgs and prompt_msgs[-1].get("role") == "assistant":
            prompt_msgs = prompt_msgs[:-1]
    elif "conversations" in record and isinstance(record["conversations"], list):
        prompt_msgs = to_messages({"conversations": record["conversations"]}, "sharegpt")
        if prompt_msgs and prompt_msgs[-1].get("role") == "assistant":
            prompt_msgs = prompt_msgs[:-1]
    else:
        user = str(record.get("instruction", record.get("prompt", "")))
        if record.get("input"):
            user += "\n" + str(record["input"])
        prompt_msgs = []
        if record.get("system"):
            prompt_msgs.append({"role": "system", "content": str(record["system"])})
        prompt_msgs.append({"role": "user", "content": user})
    return prompt_msgs, chosen_text, rejected_text


def split_prompt(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], str]:
    """Split into the prompt (everything before the final assistant turn) and its text."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("records must end with an assistant turn to be loss-scorable")
    return messages[:-1], messages[-1].get("content", "")


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    """Length of the shared token prefix — robust to tokenizer merges at the boundary."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def _load_dataset_records(dataset_path: str) -> Any:
    """Read JSON/JSONL records or open a HuggingFace ``save_to_disk`` Arrow dataset lazily."""
    p = Path(dataset_path)
    if p.is_dir() and (p / "dataset_info.json").is_file():
        import datasets as hfds

        return hfds.load_from_disk(str(p))
    return read_records(dataset_path)


def _extract_images(record: dict[str, Any]) -> list[Any]:
    """Extract PIL images or image paths from multimodal records (Arrow or JSON)."""
    from io import BytesIO

    from PIL import Image

    raw = record.get("images")
    if raw is None and "image" in record:
        raw = [record["image"]]
    if not raw:
        return []
    if not isinstance(raw, list | tuple):
        raw = [raw]
    images: list[Any] = []
    for item in raw:
        if item is None:
            continue
        if isinstance(item, Image.Image):
            images.append(item.convert("RGB"))
        elif isinstance(item, str | Path):
            images.append(Image.open(item).convert("RGB"))
        elif isinstance(item, dict):
            if item.get("bytes"):
                images.append(Image.open(BytesIO(item["bytes"])).convert("RGB"))
            elif item.get("path"):
                images.append(Image.open(item["path"]).convert("RGB"))
    return images


def _is_vlm_job(model_path: str, sample_record: dict[str, Any] | None, modality: Modality) -> bool:
    if modality == "vlm":
        return True
    if modality == "text":
        return False
    if sample_record and (sample_record.get("images") or sample_record.get("image")):
        return True
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            archs = " ".join(cfg.get("architectures") or []).lower()
            mtype = str(cfg.get("model_type") or "").lower()
            if any(h in archs or h in mtype for h in _VLM_ARCH_HINTS):
                return True
        except (OSError, ValueError):
            pass
    return False


def _load_vlm_and_processor(model_path: str, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = None
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    except Exception:
        from transformers import AutoModelForVision2Seq

        model = AutoModelForVision2Seq.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    return model.to(device), processor


def _build_vlm_messages(
    messages: list[dict[str, str]], n_images: int
) -> list[dict[str, Any]]:
    """Attach multimodal image placeholders to the first user message for HF processors."""
    formatted: list[dict[str, Any]] = []
    attached = False
    for msg in messages:
        role = msg["role"]
        text = msg["content"].replace("<image>", "").strip()
        if role == "user" and not attached and n_images > 0:
            content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_images)]
            if text:
                content.append({"type": "text", "text": text})
            formatted.append({"role": role, "content": content})
            attached = True
        else:
            formatted.append({"role": role, "content": [{"type": "text", "text": text}]})
    return formatted


class _OnDeviceProjector:
    """Projects trainable LoRA gradients directly on GPU using a fixed sparse JL table.

    Matches :func:`dataos_train.modeljob.gradient.project` exactly (up to float32 vs
    float64 accumulation), while avoiding per-sample 60+ MB GPU->CPU copies and CPU RNG.
    """

    def __init__(
        self,
        params: list[Any],
        dim: int,
        seed: int,
        device: Any,
        adam_second_moment: np.ndarray | None = None,
    ) -> None:
        import torch

        self.params = params
        self.dim = dim
        self.device = device
        total = sum(int(p.numel()) for p in params)
        idx_np, sign_np = sparse_jl_tables(total, dim, seed)
        self._slices: list[tuple[Any, Any, Any | None]] = []
        offset = 0
        for p in params:
            n = int(p.numel())
            idx_t = torch.from_numpy(idx_np[offset : offset + n]).to(device=device, dtype=torch.long)
            sign_t = torch.from_numpy(sign_np[offset : offset + n]).to(
                device=device, dtype=torch.float32
            )
            adam_t = None
            if adam_second_moment is not None and adam_second_moment.size == total:
                v_slice = np.maximum(adam_second_moment[offset : offset + n], 0.0)
                adam_t = torch.from_numpy(v_slice.astype(np.float32)).to(device=device)
            self._slices.append((idx_t, sign_t, adam_t))
            offset += n

    def project_current_grads(self) -> np.ndarray | None:
        import torch

        out = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        has_grad = False
        for p, (idx_t, sign_t, adam_t) in zip(self.params, self._slices, strict=True):
            if p.grad is None:
                continue
            has_grad = True
            g = p.grad.detach().reshape(-1).float()
            if adam_t is not None:
                normed = g / (torch.sqrt(adam_t) + 1e-8)
            else:
                normed = g / (g.abs() + SIGN_EPS)
            out.index_add_(0, idx_t, normed * sign_t)
        if not has_grad:
            return None
        return out.cpu().numpy().astype(np.float64)


def _load_adam_vector(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    data = np.load(path)
    if isinstance(data, np.ndarray):
        return data.ravel()
    if "exp_avg_sq" in data:
        return np.asarray(data["exp_avg_sq"]).ravel()
    arrays = [np.asarray(data[k]).ravel() for k in sorted(data.files)]
    return np.concatenate(arrays) if arrays else None


def _token_entropy_from_logits(logits_row: Any, mask: Any) -> float | None:
    """Mean predictive token entropy (nats) over the scored completion positions."""
    import torch

    if not mask.any():
        return None
    sel = logits_row[mask]
    log_probs = torch.log_softmax(sel, dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    return float(ent.mean())


def _score_vlm_record_forward(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    fmt: str,
    max_len: int,
    *,
    need_entropy: bool = False,
) -> tuple[Any | None, Any | None, float | None]:
    """Single-record completion CE for VLM records (returns mean_loss, per_tok_1d, entropy)."""
    import torch

    device = next(model.parameters()).device
    msgs = to_messages(record, fmt)
    prompt_msgs, _ = split_prompt(msgs)
    images = _extract_images(record)
    vlm_full = _build_vlm_messages(msgs, len(images))
    vlm_prompt = _build_vlm_messages(prompt_msgs, len(images))
    full_text = processor.apply_chat_template(vlm_full, tokenize=False, add_generation_prompt=False)
    prompt_text = processor.apply_chat_template(
        vlm_prompt, tokenize=False, add_generation_prompt=True
    )
    kw: dict[str, Any] = {"return_tensors": "pt", "truncation": True, "max_length": max_len}
    enc_full = (
        processor(text=[full_text], images=images, **kw)
        if images
        else processor(text=[full_text], **kw)
    )
    enc_prompt = (
        processor(text=[prompt_text], images=images, **kw)
        if images
        else processor(text=[prompt_text], **kw)
    )
    enc_full = {
        k: v.to(device) if hasattr(v, "to") else v for k, v in enc_full.items()
    }
    ids = enc_full["input_ids"]
    logits = model(**enc_full).logits.float()
    per_token = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        ids[:, 1:].reshape(-1),
        reduction="none",
    ).view(ids.size(0), -1)
    prompt_ids = enc_prompt["input_ids"][0].tolist()
    full_ids = ids[0][: int(enc_full["attention_mask"][0].sum())].tolist()
    scored_from = max(_common_prefix_len(prompt_ids, full_ids) - 1, 0)
    attn = enc_full["attention_mask"][0, 1:].bool()
    mask = torch.zeros_like(per_token[0], dtype=torch.bool)
    mask[scored_from:] = attn[scored_from:]
    vals = per_token[0][mask]
    if not vals.numel():
        return None, None, None
    ent = _token_entropy_from_logits(logits[0, :-1, :], mask) if need_entropy else None
    return vals.mean(), vals.detach().cpu().numpy(), ent


def _score(spec: ModelJobSpec, *, run_dir: Path | None = None) -> list[dict[str, Any]]:
    inter = spec.interaction
    if isinstance(inter, GradientInteraction):
        return _score_gradient(spec, run_dir=run_dir)
    if isinstance(inter, PreferenceInteraction):
        return _score_preference(spec)
    return _score_loss(spec)


def _score_loss(spec: ModelJobSpec) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inter = spec.interaction
    assert isinstance(inter, LossInteraction)
    records = _load_dataset_records(spec.dataset.path)
    n_total = len(records)
    first_rec = dict(records[0]) if n_total > 0 else None
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if _is_vlm_job(spec.model, first_rec, inter.modality):
        model, processor = _load_vlm_and_processor(spec.model, device)
        model.eval()
        out_vlm: list[dict[str, Any]] = []
        with torch.no_grad():
            for idx in range(n_total):
                rec = dict(records[idx])
                mean_loss, tok_vals, ent = _score_vlm_record_forward(
                    model,
                    processor,
                    rec,
                    spec.dataset.format,
                    inter.max_len,
                    need_entropy=inter.include_token_dynamics,
                )
                row: dict[str, Any] = {
                    "index": idx,
                    "key": inter.output_key,
                    "loss": float(mean_loss) if mean_loss is not None else None,
                }
                if inter.include_token_dynamics:
                    pos = (
                        token_position_losses(tok_vals)
                        if tok_vals is not None
                        else {"loss_prefix": None, "loss_body": None, "loss_tail": None}
                    )
                    row.update(pos)
                    row["token_entropy"] = ent
                    row["n_tokens"] = int(tok_vals.size) if tok_vals is not None else 0
                out_vlm.append(row)
        return out_vlm

    tok = AutoTokenizer.from_pretrained(spec.model)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )

    out: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, n_total, inter.batch_size):
            end = min(start + inter.batch_size, n_total)
            batch = [dict(records[k]) for k in range(start, end)]
            chunk = [to_messages(rec, spec.dataset.format) for rec in batch]
            prompts = [
                tok.apply_chat_template(
                    split_prompt(msgs)[0], tokenize=False, add_generation_prompt=True
                )
                for msgs in chunk
            ]
            fulls = [tok.apply_chat_template(msgs, tokenize=False) for msgs in chunk]
            enc = tok(
                fulls, return_tensors="pt", padding=True, truncation=True, max_length=inter.max_len
            ).to(device)
            logits = model(**enc).logits.float()
            per_token = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                enc["input_ids"][:, 1:].reshape(-1),
                reduction="none",
            ).view(enc["input_ids"].size(0), -1)
            attn = enc["attention_mask"][:, 1:].bool()
            for i, prompt_text in enumerate(prompts):
                enc_prompt = tok(prompt_text, truncation=True, max_length=inter.max_len)
                prompt_ids = enc_prompt["input_ids"]
                full_ids = enc["input_ids"][i][: int(enc["attention_mask"][i].sum())].tolist()
                scored_from = max(_common_prefix_len(prompt_ids, full_ids) - 1, 0)
                mask = torch.zeros_like(per_token[i], dtype=torch.bool)
                mask[scored_from:] = attn[i][scored_from:]
                vals = per_token[i][mask]
                loss = float(vals.mean()) if vals.numel() else None
                row = {"index": start + i, "key": inter.output_key, "loss": loss}
                if inter.include_token_dynamics:
                    tok_np = vals.detach().cpu().numpy()
                    row.update(token_position_losses(tok_np))
                    row["token_entropy"] = _token_entropy_from_logits(logits[i, :-1, :], mask)
                    row["n_tokens"] = int(tok_np.size)
                out.append(row)
    return out


def _completion_ce(model: Any, tok: Any, record: dict[str, Any], fmt: str, max_len: int) -> Any:
    """Single-record completion-only CE (the same scored segment as the loss kind)."""
    import torch

    device = next(model.parameters()).device
    msgs = to_messages(record, fmt)
    prompt_msgs, _ = split_prompt(msgs)
    prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs, tokenize=False)
    enc = tok(full_text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
    ids = enc["input_ids"]
    logits = model(**enc).logits.float()
    per_token = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        ids[:, 1:].reshape(-1),
        reduction="none",
    ).view(ids.size(0), -1)
    prompt_ids = tok(prompt_text, truncation=True, max_length=max_len)["input_ids"]
    full_ids = ids[0][: int(enc["attention_mask"][0].sum())].tolist()
    scored_from = max(_common_prefix_len(prompt_ids, full_ids) - 1, 0)
    attn = enc["attention_mask"][0, 1:].bool()
    mask = torch.zeros_like(per_token[0], dtype=torch.bool)
    mask[scored_from:] = attn[scored_from:]
    vals = per_token[0][mask]
    return vals.mean() if vals.numel() else None


def _score_gradient(spec: ModelJobSpec, *, run_dir: Path | None = None) -> list[dict[str, Any]]:
    """LESS-style LoRA gradient scoring with on-device sparse JL projection & feature dump."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inter = spec.interaction
    assert isinstance(inter, GradientInteraction)
    records = _load_dataset_records(spec.dataset.path)
    n_total = len(records)
    first_rec = dict(records[0]) if n_total > 0 else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_vlm = _is_vlm_job(spec.model, first_rec, inter.modality)

    if is_vlm:
        base, processor = _load_vlm_and_processor(spec.model, device)
        tok = None
    else:
        tok = AutoTokenizer.from_pretrained(spec.model)
        processor = None
        base = AutoModelForCausalLM.from_pretrained(
            spec.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)

    base.requires_grad_(False)
    model = get_peft_model(
        base,
        LoraConfig(r=inter.lora_r, target_modules=_LORA_TARGETS, task_type="CAUSAL_LM"),
    )
    model.train()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    adam_vec = _load_adam_vector(inter.adam_state_path)
    projector = _OnDeviceProjector(
        lora_params,
        dim=inter.projection_dim,
        seed=inter.projection_seed,
        device=device,
        adam_second_moment=adam_vec,
    )

    def grad_feature(record: dict[str, Any], fmt: str) -> np.ndarray | None:
        if is_vlm:
            loss, _, _ = _score_vlm_record_forward(model, processor, record, fmt, inter.max_len)
        else:
            loss = _completion_ce(model, tok, record, fmt, inter.max_len)
        if loss is None:
            return None
        model.zero_grad(set_to_none=True)
        loss.backward()
        return projector.project_current_grads()

    out_dir = run_dir if run_dir is not None else Path.cwd()
    target_dir = None
    if inter.target is not None:
        target_records = _load_dataset_records(inter.target.path)
        target_feats = [
            feat
            for k in range(len(target_records))
            if (feat := grad_feature(dict(target_records[k]), inter.target.format)) is not None
        ]
        target_dir = mean_direction(target_feats)
        if inter.save_features and target_feats:
            np.save(
                out_dir / TARGET_FEATURES_FILE,
                np.stack(target_feats, axis=0).astype(np.float32),
            )

    features_mat = (
        np.zeros((n_total, inter.projection_dim), dtype=np.float32) if inter.save_features else None
    )
    valid_mask = np.zeros(n_total, dtype=bool) if inter.save_features else None

    out: list[dict[str, Any]] = []
    for i in range(n_total):
        feat = grad_feature(dict(records[i]), spec.dataset.format)
        if feat is None:
            out.append({"index": i, "key": inter.output_key, "score": None})
            continue
        if features_mat is not None and valid_mask is not None:
            features_mat[i] = feat.astype(np.float32)
            valid_mask[i] = True
        score = cosine(feat, target_dir) if target_dir is not None else l2_norm(feat)
        out.append({"index": i, "key": inter.output_key, "score": score})

    if features_mat is not None and valid_mask is not None:
        np.save(out_dir / FEATURES_FILE, features_mat)
        np.save(out_dir / MASK_FILE, valid_mask)
    return out


def _sequence_sum_logprobs(
    model: Any,
    tok: Any,
    prompt_msgs: list[dict[str, str]],
    completions: list[str],
    max_len: int,
    device: str,
) -> list[float | None]:
    """Sum completion log-probabilities for each ``(prompt, completion)`` pair."""
    import torch

    prompts = [
        tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        for _ in completions
    ]
    fulls = [
        tok.apply_chat_template(
            [*prompt_msgs, {"role": "assistant", "content": c}], tokenize=False
        )
        for c in completions
    ]
    enc = tok(
        fulls, return_tensors="pt", padding=True, truncation=True, max_length=max_len
    ).to(device)
    logits = model(**enc).logits.float()
    per_token_nll = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        enc["input_ids"][:, 1:].reshape(-1),
        reduction="none",
    ).view(enc["input_ids"].size(0), -1)
    attn = enc["attention_mask"][:, 1:].bool()
    res: list[float | None] = []
    for i, prompt_text in enumerate(prompts):
        prompt_ids = tok(prompt_text, truncation=True, max_length=max_len)["input_ids"]
        full_ids = enc["input_ids"][i][: int(enc["attention_mask"][i].sum())].tolist()
        scored_from = max(_common_prefix_len(prompt_ids, full_ids) - 1, 0)
        mask = torch.zeros_like(per_token_nll[i], dtype=torch.bool)
        mask[scored_from:] = attn[i][scored_from:]
        vals = per_token_nll[i][mask]
        res.append(-float(vals.sum()) if vals.numel() else None)
    return res


def _score_preference(spec: ModelJobSpec) -> list[dict[str, Any]]:
    """Score preference pairs for implicit reward margin ``Δr`` and active DPO weight."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inter = spec.interaction
    assert isinstance(inter, PreferenceInteraction)
    records = _load_dataset_records(spec.dataset.path)
    n_total = len(records)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(spec.model)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    policy = (
        AutoModelForCausalLM.from_pretrained(
            spec.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )

    pairs = [to_preference_pair(dict(records[i]), spec.dataset.format) for i in range(n_total)]
    pol_logps: list[tuple[float | None, float | None]] = []
    with torch.no_grad():
        for prompt_msgs, chosen_text, rejected_text in pairs:
            c_lp, r_lp = _sequence_sum_logprobs(
                policy, tok, prompt_msgs, [chosen_text, rejected_text], inter.max_len, device
            )
            pol_logps.append((c_lp, r_lp))

    del policy
    if device == "cuda":
        torch.cuda.empty_cache()

    ref_logps: list[tuple[float | None, float | None]] = [(0.0, 0.0)] * n_total
    if inter.reference_model:
        ref_model = (
            AutoModelForCausalLM.from_pretrained(
                inter.reference_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .to(device)
            .eval()
        )
        ref_logps = []
        with torch.no_grad():
            for prompt_msgs, chosen_text, rejected_text in pairs:
                rc_lp, rr_lp = _sequence_sum_logprobs(
                    ref_model,
                    tok,
                    prompt_msgs,
                    [chosen_text, rejected_text],
                    inter.max_len,
                    device,
                )
                ref_logps.append((rc_lp, rr_lp))

    out: list[dict[str, Any]] = []
    for i in range(n_total):
        c_lp, r_lp = pol_logps[i]
        rc_lp, rr_lp = ref_logps[i]
        if None in (c_lp, r_lp, rc_lp, rr_lp):
            out.append({"index": i, "key": inter.output_key, "score": None, "margin": None})
            continue
        assert c_lp is not None and r_lp is not None and rc_lp is not None and rr_lp is not None
        margin = inter.beta * ((c_lp - rc_lp) - (r_lp - rr_lp))
        # Active DPO gradient weight: sigmoid(-margin), numerically stable.
        weight = 1.0 / (1.0 + math.exp(min(max(margin, -50.0), 50.0)))
        out.append(
            {
                "index": i,
                "key": inter.output_key,
                "score": weight,
                "margin": margin,
                "chosen_logp": c_lp,
                "rejected_logp": r_lp,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dataos_train.modeljob.score_entry")
    ap.add_argument("--config", default=CONFIG_FILE, help="path to the ModelJobSpec JSON")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    spec = ModelJobSpec.model_validate(json.loads(cfg_path.read_text(encoding="utf-8")))
    rows = _score(spec, run_dir=cfg_path.parent)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(str(cfg_path.parent / SCORES_FILE), text)
    print(json.dumps({"scored": len(rows), "out": str((cfg_path.parent / SCORES_FILE).resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

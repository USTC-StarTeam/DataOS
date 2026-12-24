"""Canonical on-disk schema and node resolver for training dynamics bundles.

Every completed experiment node (whether recorded live during SFT/DPO/RL training or
reconstructed post-train via cross-checkpoint differential scoring on Curation-Bench)
stores a uniform ``dynamics/`` bundle:

- ``meta.json``: node/method provenance, turning-point step, plasticity & drift summary,
  and GPU-second accounting.
- ``steps.jsonl``: per-step optimization curve (loss, grad_norm, segmented token loss,
  entropy, DPO margin/active ratio, RL reward mean/std/zero-var ratio, KL, length).
- ``samples.jsonl``: per-trained-sample dynamics (loss_start -> loss_end, delta_loss,
  mid-run regression flag, segmented prefix/body/tail losses, entropy, grad_norm,
  grad_align_overall, DPO margin/weight, RL reward/std).
- ``probes.jsonl``: per-probe evaluation on the isolated internal diagnostic probe set.
- ``grads.npz``: optional low-dimensional projected gradient matrices (``sample_grads``,
  ``source_grads``, ``probe_grads``) for pairwise source conflict and blame/prescribe
  queries in milliseconds on CPU.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from dataos_launch.io import atomic_write_text
from dataos_launch.model import Model
from pydantic import Field

DYNAMICS_DIRNAME = "dynamics"
META_FILE = "meta.json"
STEPS_FILE = "steps.jsonl"
SAMPLES_FILE = "samples.jsonl"
PROBES_FILE = "probes.jsonl"
GRADS_FILE = "grads.npz"


class PlasticitySummary(Model):
    """Checkpoint plasticity and base-model drift indicators."""

    entropy_start: float | None = None
    entropy_end: float | None = None
    entropy_ratio: float | None = None
    kl_drift: float | None = None
    learning_efficiency_ratio: float | None = None
    status: str = "healthy"  # "healthy" | "rigid_low_entropy" | "high_drift" | "overfitted"


class DynamicsMeta(Model):
    """Run-level metadata for one node's training dynamics archive."""

    node_id: str = ""
    parent_node_id: str | None = None
    experiment_name: str = ""
    method: str = "sft"
    capture_mode: str = "in_run"  # "in_run" | "differential" | "log_harvest"
    base_model: str | None = None
    final_model: str | None = None
    dataset_path: str | None = None
    n_samples: int = 0
    total_steps: int = 0
    turning_point_step: int | None = None
    turning_point_metric: str | None = None
    turning_point_value: float | None = None
    final_metric_value: float | None = None
    projection_dim: int = 0
    projection_seed: int = 42
    dynamics_gpu_seconds: float = 0.0
    plasticity: PlasticitySummary = Field(default_factory=PlasticitySummary)


class StepPoint(Model):
    """One optimization trajectory point along training steps."""

    step: int
    progress: float | None = None  # [0.0, 1.0]
    epoch: float | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    grad_norm: float | None = None
    learning_rate: float | None = None
    loss_prefix: float | None = None
    loss_body: float | None = None
    loss_tail: float | None = None
    token_entropy: float | None = None
    dpo_margin_mean: float | None = None
    dpo_active_ratio: float | None = None
    chosen_logp: float | None = None
    rejected_logp: float | None = None
    rl_reward_mean: float | None = None
    rl_reward_std: float | None = None
    rl_zero_var_ratio: float | None = None
    kl: float | None = None
    response_length: float | None = None


class SampleRecord(Model):
    """Per-sample dynamics over the course of training (or across parent -> child)."""

    index: int
    id: str = ""
    source: str = "default"
    domain: str = ""
    n_seen: int = 1
    loss_start: float | None = None
    loss_end: float | None = None
    delta_loss: float | None = None  # loss_end - loss_start (< 0 means improved)
    loss_min: float | None = None
    loss_var: float | None = None
    regressed_in_run: bool = False
    loss_prefix_start: float | None = None
    loss_prefix_end: float | None = None
    loss_body_start: float | None = None
    loss_body_end: float | None = None
    loss_tail_start: float | None = None
    loss_tail_end: float | None = None
    token_entropy_end: float | None = None
    grad_norm: float | None = None
    grad_align_overall: float | None = None
    dpo_margin_start: float | None = None
    dpo_margin_end: float | None = None
    dpo_active_weight: float | None = None
    rl_reward_mean: float | None = None
    rl_reward_std: float | None = None
    rl_zero_variance: bool | None = None
    prompt_preview: str = ""
    response_preview: str = ""


class ProbeRecord(Model):
    """Per-item evaluation on the isolated internal diagnostic probe set."""

    index: int
    id: str = ""
    domain: str = "general"
    loss: float | None = None
    loss_prefix: float | None = None
    loss_body: float | None = None
    loss_tail: float | None = None
    token_entropy: float | None = None
    reward: float | None = None
    prompt_preview: str = ""


@dataclass
class DynamicsBundle:
    """In-memory view of one node's ``dynamics/`` bundle."""

    meta: DynamicsMeta
    steps: list[StepPoint] = field(default_factory=list)
    samples: list[SampleRecord] = field(default_factory=list)
    probes: list[ProbeRecord] = field(default_factory=list)
    sample_grads: np.ndarray | None = None  # shape [N, D]
    sample_grad_valid: np.ndarray | None = None  # shape [N] bool
    source_names: list[str] = field(default_factory=list)
    source_grads: np.ndarray | None = None  # shape [K, D]
    probe_grads: np.ndarray | None = None  # shape [M, D]
    bundle_dir: Path | None = None
    raw_dataset_paths: list[Path] = field(default_factory=list)


def save_bundle(bundle: DynamicsBundle, out_dir: str | Path) -> Path:
    """Persist a :class:`DynamicsBundle` atomically into ``<out_dir>/``."""
    d = Path(out_dir)
    if d.name != DYNAMICS_DIRNAME:
        d = d / DYNAMICS_DIRNAME
    d.mkdir(parents=True, exist_ok=True)

    atomic_write_text(
        str(d / META_FILE),
        json.dumps(bundle.meta.model_dump(), indent=2, ensure_ascii=False) + "\n",
    )
    if bundle.steps:
        steps_txt = "".join(
            json.dumps(s.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
            for s in bundle.steps
        )
        atomic_write_text(str(d / STEPS_FILE), steps_txt)
    if bundle.samples:
        samples_txt = "".join(
            json.dumps(s.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
            for s in bundle.samples
        )
        atomic_write_text(str(d / SAMPLES_FILE), samples_txt)
    if bundle.probes:
        probes_txt = "".join(
            json.dumps(p.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
            for p in bundle.probes
        )
        atomic_write_text(str(d / PROBES_FILE), probes_txt)

    npz_payload: dict[str, Any] = {}
    if bundle.sample_grads is not None:
        npz_payload["sample_grads"] = np.asarray(bundle.sample_grads, dtype=np.float32)
    if bundle.sample_grad_valid is not None:
        npz_payload["sample_grad_valid"] = np.asarray(bundle.sample_grad_valid, dtype=bool)
    if bundle.source_grads is not None and bundle.source_names:
        npz_payload["source_grads"] = np.asarray(bundle.source_grads, dtype=np.float32)
        npz_payload["source_names"] = np.asarray(bundle.source_names, dtype="U128")
    if bundle.probe_grads is not None:
        npz_payload["probe_grads"] = np.asarray(bundle.probe_grads, dtype=np.float32)
    if npz_payload:
        np.savez_compressed(d / GRADS_FILE, **npz_payload)

    bundle.bundle_dir = d
    return d


def _read_jsonl(path: Path, model_cls: type[Model]) -> list[Any]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(model_cls.model_validate(json.loads(line)))
    return out


def _candidate_raw_datasets(base_dir: Path, meta: DynamicsMeta) -> list[Path]:
    candidates: list[Path] = []
    if meta.dataset_path:
        p = Path(meta.dataset_path)
        if p.exists():
            candidates.append(p)
    run_root = base_dir.parent if base_dir.name == DYNAMICS_DIRNAME else base_dir
    for sub in ("sft", "dpo", "orpo", "kto", "ppo"):
        tj = run_root / "data" / sub / "train.json"
        if tj.is_file():
            candidates.append(tj)
    for name in ("train.jsonl", "data.jsonl", "train.json"):
        cand = run_root / name
        if cand.is_file():
            candidates.append(cand)
    return candidates


def load_bundle_from_dir(dyn_dir: Path) -> DynamicsBundle:
    """Load an existing ``dynamics/`` folder."""
    meta_path = dyn_dir / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"dynamics meta.json not found in {dyn_dir}")
    meta = DynamicsMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    steps = _read_jsonl(dyn_dir / STEPS_FILE, StepPoint)
    samples = _read_jsonl(dyn_dir / SAMPLES_FILE, SampleRecord)
    probes = _read_jsonl(dyn_dir / PROBES_FILE, ProbeRecord)

    sample_grads = None
    sample_grad_valid = None
    source_names: list[str] = []
    source_grads = None
    probe_grads = None
    grads_path = dyn_dir / GRADS_FILE
    if grads_path.is_file():
        with np.load(grads_path, allow_pickle=False) as npz:
            if "sample_grads" in npz:
                sample_grads = np.asarray(npz["sample_grads"], dtype=np.float32)
            if "sample_grad_valid" in npz:
                sample_grad_valid = np.asarray(npz["sample_grad_valid"], dtype=bool)
            if "source_grads" in npz and "source_names" in npz:
                source_grads = np.asarray(npz["source_grads"], dtype=np.float32)
                source_names = [str(s) for s in npz["source_names"].tolist()]
            if "probe_grads" in npz:
                probe_grads = np.asarray(npz["probe_grads"], dtype=np.float32)

    return DynamicsBundle(
        meta=meta,
        steps=steps,
        samples=samples,
        probes=probes,
        sample_grads=sample_grads,
        sample_grad_valid=sample_grad_valid,
        source_names=source_names,
        source_grads=source_grads,
        probe_grads=probe_grads,
        bundle_dir=dyn_dir,
        raw_dataset_paths=_candidate_raw_datasets(dyn_dir, meta),
    )


def _find_project_dir(project_dir: str | Path | None = None) -> Path | None:
    if project_dir:
        p = Path(project_dir).expanduser().resolve()
        if (p / "tree.json").is_file():
            return p
        return p
    env_dir = os.environ.get("DATAOS_PROJECT_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if (p / "tree.json").is_file():
            return p
    cwd = Path.cwd().resolve()
    for anc in (cwd, *cwd.parents):
        if (anc / "tree.json").is_file():
            return anc
    return None


def resolve_bundle(
    target: str | Path,
    *,
    project_dir: str | Path | None = None,
) -> DynamicsBundle:
    """Resolve ``target`` (node ID like ``n0002`` or directory path) into a bundle."""
    raw = str(target).strip()
    path = Path(raw).expanduser()
    if path.is_dir():
        if (path / META_FILE).is_file():
            return load_bundle_from_dir(path)
        if (path / DYNAMICS_DIRNAME / META_FILE).is_file():
            return load_bundle_from_dir(path / DYNAMICS_DIRNAME)
    if path.is_file() and path.name == META_FILE:
        return load_bundle_from_dir(path.parent)

    proj = _find_project_dir(project_dir)
    if proj is None or not (proj / "tree.json").is_file():
        raise FileNotFoundError(
            f"cannot resolve node {raw!r}: pass --project <dir containing tree.json> or a "
            f"direct path to a run/dynamics directory"
        )
    tree = json.loads((proj / "tree.json").read_text(encoding="utf-8"))
    nodes = tree.get("nodes") or []
    matched = next(
        (
            n
            for n in nodes
            if n.get("id") == raw or n.get("experiment_name") == raw
        ),
        None,
    )
    if matched is None:
        known = [n.get("id") for n in nodes]
        raise KeyError(f"node {raw!r} not found in {proj / 'tree.json'}; available: {known}")

    search_dirs: list[Path] = []
    report_path_str = matched.get("report_path")
    report_data: dict[str, Any] = {}
    if report_path_str:
        rp = Path(report_path_str)
        if not rp.is_absolute():
            rp = proj / rp
        search_dirs.append(rp.parent)
        if rp.is_file():
            try:
                report_data = json.loads(rp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                report_data = {}

    model_path_str = matched.get("model_path") or (
        (report_data.get("model") or {}).get("path")
    )
    if model_path_str:
        mp = Path(model_path_str)
        search_dirs.append(mp.parent)
        search_dirs.append(mp)

    dyn_path_str = matched.get("dynamics_path") or (
        ((report_data.get("stages") or {}).get("train") or {}).get("dynamics_path")
    )
    if dyn_path_str:
        search_dirs.insert(0, Path(dyn_path_str))

    round_idx = matched.get("round")
    exp_name = matched.get("experiment_name")
    if isinstance(round_idx, int) and round_idx >= 0 and exp_name:
        slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in exp_name).strip("-")
        search_dirs.append(proj / f"round-{round_idx:04d}" / "experiments" / slug)
        search_dirs.append(proj / f"round-{round_idx:04d}" / "experiments" / exp_name)

    for cand in search_dirs:
        if (cand / META_FILE).is_file():
            bundle = load_bundle_from_dir(cand)
            if not bundle.meta.node_id:
                bundle.meta.node_id = str(matched.get("id") or "")
            if not bundle.meta.parent_node_id and matched.get("parent"):
                bundle.meta.parent_node_id = str(matched["parent"])
            return bundle
        if (cand / DYNAMICS_DIRNAME / META_FILE).is_file():
            bundle = load_bundle_from_dir(cand / DYNAMICS_DIRNAME)
            if not bundle.meta.node_id:
                bundle.meta.node_id = str(matched.get("id") or "")
            if not bundle.meta.parent_node_id and matched.get("parent"):
                bundle.meta.parent_node_id = str(matched["parent"])
            return bundle

    raise FileNotFoundError(
        f"node {raw!r} exists in tree.json, but no dynamics/ archive was found in "
        f"{[str(d) for d in search_dirs]}"
    )


def fetch_sample_full_text(bundle: DynamicsBundle, row_index: int) -> dict[str, Any]:
    """Retrieve the full raw prompt/completion text for ``row_index`` when on disk."""
    from dataos_train.data.convert import read_records

    for ds_path in bundle.raw_dataset_paths:
        try:
            records = read_records(str(ds_path))
            if 0 <= row_index < len(records):
                rec = records[row_index]
                if "chosen" in rec and "rejected" in rec:
                    return {
                        "prompt": str(rec.get("instruction", rec.get("prompt", ""))),
                        "chosen": str(rec.get("chosen", "")),
                        "rejected": str(rec.get("rejected", "")),
                    }
                if "messages" in rec:
                    return {"messages": rec["messages"]}
                return {
                    "prompt": str(rec.get("instruction", rec.get("prompt", ""))),
                    "input": str(rec.get("input", "")),
                    "response": str(rec.get("output", rec.get("response", ""))),
                }
        except Exception:
            continue
    sample = next((s for s in bundle.samples if s.index == row_index), None)
    if sample is not None:
        return {
            "prompt": sample.prompt_preview,
            "response": sample.response_preview,
        }
    return {}

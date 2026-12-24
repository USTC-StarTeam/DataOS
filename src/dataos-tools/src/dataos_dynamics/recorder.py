"""Training dynamics capture: live in-run hooks, log harvesters, and checkpoint diffs.

Three producers all emit the exact same :class:`~dataos_dynamics.schema.DynamicsBundle`:
1. :class:`InRunDynamicsRecorder` — zero-extra-forward live observer wired into
   ``OnlineOpsTrainer`` during SFT/DPO training.
2. :func:`collect_llamafactory_dynamics` / :func:`collect_verl_dynamics` — post-train
   harvesters turning ``trainer_state.json`` and full ``verl/metrics.jsonl`` trajectories
   into step curves & signal health summaries.
3. :func:`build_differential_dynamics` — cross-checkpoint differential builder
   (``C_ref -> C_trained``) using ``modeljob`` outputs (loss + token dynamics + projected
   gradients), supporting frozen external trainers such as Curation-Bench.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    DYNAMICS_DIRNAME,
     META_FILE,
    DynamicsBundle,
    DynamicsMeta,
    PlasticitySummary,
    ProbeRecord,
    SampleRecord,
    StepPoint,
    load_bundle_from_dir,
    save_bundle,
)

_NUM = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_PAIR = re.compile(r"['\"]?([\w/]+)['\"]?\s*[:=]\s*(" + _NUM + r")")


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int | float) and math.isfinite(float(val)):
        return float(val)
    return None


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _load_row_meta_map(run_dir: Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    for sub in ("sft", "dpo", "orpo", "kto", "ppo"):
        rm = run_dir / "data" / sub / "row_meta.jsonl"
        if rm.is_file():
            for line in rm.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    out[int(row["index"])] = {
                        "id": str(row.get("id", "")),
                        "source": str(row.get("source", "default")),
                        "domain": str(row.get("domain", "")),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
            if out:
                break
    return out


def _load_train_previews(run_dir: Path) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    for sub in ("sft", "dpo", "orpo", "kto", "ppo"):
        tj = run_dir / "data" / sub / "train.json"
        if tj.is_file():
            try:
                rows = json.loads(tj.read_text(encoding="utf-8"))
                if isinstance(rows, list):
                    for idx, rec in enumerate(rows):
                        if not isinstance(rec, dict):
                            continue
                        p = str(rec.get("instruction", rec.get("prompt", "")))[:240]
                        r = str(
                            rec.get("output", rec.get("chosen", rec.get("response", "")))
                        )[:240]
                        out[idx] = (p, r)
                break
            except (OSError, ValueError):
                continue
    return out


def _compute_turning_point(
    steps: Sequence[StepPoint],
) -> tuple[int | None, str | None, float | None, float | None]:
    """Identify the best intermediate step along ``val_loss`` (min) or ``rl_reward_mean`` (max)."""
    val_pts = [(s.step, s.val_loss) for s in steps if s.val_loss is not None]
    if len(val_pts) >= 2:
        best_step, best_val = min(val_pts, key=lambda x: x[1])
        return best_step, "val_loss", best_val, val_pts[-1][1]

    rl_pts = [(s.step, s.rl_reward_mean) for s in steps if s.rl_reward_mean is not None]
    if len(rl_pts) >= 2:
        best_step, best_val = max(rl_pts, key=lambda x: x[1])
        return best_step, "rl_reward_mean", best_val, rl_pts[-1][1]

    loss_pts = [(s.step, s.train_loss) for s in steps if s.train_loss is not None]
    if len(loss_pts) >= 2:
        best_step, best_val = min(loss_pts, key=lambda x: x[1])
        return best_step, "train_loss", best_val, loss_pts[-1][1]

    return None, None, None, None


def _compute_plasticity(steps: Sequence[StepPoint]) -> PlasticitySummary:
    ent_pts = [s.token_entropy for s in steps if s.token_entropy is not None]
    kl_pts = [s.kl for s in steps if s.kl is not None]
    loss_pts = [s.train_loss for s in steps if s.train_loss is not None]

    ent_start = ent_pts[0] if ent_pts else None
    ent_end = ent_pts[-1] if ent_pts else None
    ent_ratio = (
        (ent_end / ent_start)
        if (ent_start is not None and ent_end is not None and ent_start > 1e-6)
        else None
    )
    kl_drift = kl_pts[-1] if kl_pts else None

    eff_ratio = None
    if len(loss_pts) >= 4:
        mid = len(loss_pts) // 2
        early_drop = max(0.0, loss_pts[0] - loss_pts[mid])
        late_drop = max(0.0, loss_pts[mid] - loss_pts[-1])
        if early_drop > 1e-4:
            eff_ratio = late_drop / early_drop

    status = "healthy"
    val_pts = [s.val_loss for s in steps if s.val_loss is not None]
    if val_pts and len(val_pts) >= 2 and val_pts[-1] > min(val_pts) * 1.08:
        status = "overfitted"
    elif ent_ratio is not None and ent_ratio < 0.25:
        status = "rigid_low_entropy"
    elif kl_drift is not None and kl_drift > 0.25:
        status = "high_drift"

    return PlasticitySummary(
        entropy_start=ent_start,
        entropy_end=ent_end,
        entropy_ratio=ent_ratio,
        kl_drift=kl_drift,
        learning_efficiency_ratio=eff_ratio,
        status=status,
    )


class InRunDynamicsRecorder:
    """Streaming O(N) NumPy accumulator for per-sample and per-step training dynamics."""

    def __init__(
        self,
        *,
        method: str = "sft",
        projection_dim: int = 0,
        projection_seed: int = 42,
        regression_tol: float = 0.25,
    ) -> None:
        self.method = method
        self.projection_dim = projection_dim
        self.projection_seed = projection_seed
        self.regression_tol = regression_tol

        self._samples: dict[int, dict[str, Any]] = {}
        self._steps: dict[int, dict[str, Any]] = {}
        self._sample_grads: dict[int, np.ndarray] = {}
        self._source_grad_sums: dict[str, np.ndarray] = {}
        self._overall_grad_sum: np.ndarray | None = None

    def observe_batch(self, batch: dict[str, Any]) -> None:
        """Record per-sample signals from one training forward/backward batch."""
        indices = batch.get("row_indices")
        losses = batch.get("losses") or []
        step = int(batch.get("step", 0) or 0)
        epoch = _safe_float(batch.get("epoch"))

        p_losses = batch.get("prefix_losses") or []
        b_losses = batch.get("body_losses") or []
        t_losses = batch.get("tail_losses") or []
        entropies = batch.get("token_entropies") or []
        margins = batch.get("dpo_margins") or []
        grad_norms = batch.get("sample_grad_norms") or []
        sample_grads = batch.get("sample_grads")
        sources = batch.get("sources") or []

        # Aggregate batch-level step point even when row_indices are absent.
        finite_losses = [float(x) for x in losses if _safe_float(x) is not None]
        pt = self._steps.setdefault(step, {"step": step})
        if epoch is not None:
            pt["epoch"] = epoch
        if finite_losses:
            pt["train_loss"] = float(np.mean(finite_losses))
        if p_losses:
            vals = [float(x) for x in p_losses if _safe_float(x) is not None]
            if vals:
                pt["loss_prefix"] = float(np.mean(vals))
        if b_losses:
            vals = [float(x) for x in b_losses if _safe_float(x) is not None]
            if vals:
                pt["loss_body"] = float(np.mean(vals))
        if t_losses:
            vals = [float(x) for x in t_losses if _safe_float(x) is not None]
            if vals:
                pt["loss_tail"] = float(np.mean(vals))
        if entropies:
            vals = [float(x) for x in entropies if _safe_float(x) is not None]
            if vals:
                pt["token_entropy"] = float(np.mean(vals))
        if margins:
            m_vals = [float(x) for x in margins if _safe_float(x) is not None]
            if m_vals:
                pt["dpo_margin_mean"] = float(np.mean(m_vals))
                active = [1.0 / (1.0 + math.exp(min(max(m, -50.0), 50.0))) for m in m_vals]
                pt["dpo_active_ratio"] = float(sum(1 for w in active if w >= 0.15) / len(active))
        if _safe_float(batch.get("grad_norm")) is not None:
            pt["grad_norm"] = float(batch["grad_norm"])

        if not indices:
            return

        for pos, raw_idx in enumerate(indices):
            if raw_idx is None or int(raw_idx) < 0:
                continue
            idx = int(raw_idx)
            rec = self._samples.get(idx)
            if rec is None:
                rec = {
                    "n_seen": 0,
                    "loss_sum": 0.0,
                    "loss_sq_sum": 0.0,
                    "regressed": False,
                }
                self._samples[idx] = rec

            if pos < len(sources) and sources[pos]:
                rec["source"] = str(sources[pos])

            loss_val = _safe_float(losses[pos]) if pos < len(losses) else None
            if loss_val is not None:
                rec["n_seen"] += 1
                rec["loss_sum"] += loss_val
                rec["loss_sq_sum"] += loss_val * loss_val
                if "loss_start" not in rec:
                    rec["loss_start"] = loss_val
                    rec["loss_min"] = loss_val
                else:
                    if loss_val < rec["loss_min"]:
                        rec["loss_min"] = loss_val
                    elif loss_val - rec["loss_min"] >= self.regression_tol:
                        rec["regressed"] = True
                rec["loss_end"] = loss_val

            for key, arr in (
                ("loss_prefix", p_losses),
                ("loss_body", b_losses),
                ("loss_tail", t_losses),
            ):
                val = _safe_float(arr[pos]) if pos < len(arr) else None
                if val is not None:
                    if f"{key}_start" not in rec:
                        rec[f"{key}_start"] = val
                    rec[f"{key}_end"] = val

            ent_val = _safe_float(entropies[pos]) if pos < len(entropies) else None
            if ent_val is not None:
                rec["token_entropy_end"] = ent_val

            m_val = _safe_float(margins[pos]) if pos < len(margins) else None
            if m_val is not None:
                if "dpo_margin_start" not in rec:
                    rec["dpo_margin_start"] = m_val
                rec["dpo_margin_end"] = m_val
                rec["dpo_active_weight"] = 1.0 / (1.0 + math.exp(min(max(m_val, -50.0), 50.0)))

            gn_val = _safe_float(grad_norms[pos]) if pos < len(grad_norms) else None
            if gn_val is not None:
                rec["grad_norm"] = gn_val

            if sample_grads is not None and pos < len(sample_grads):
                g_vec = np.asarray(sample_grads[pos], dtype=np.float32).ravel()
                if g_vec.size > 0:
                    self.projection_dim = int(g_vec.size)
                    self._sample_grads[idx] = g_vec
                    rec["grad_norm"] = float(np.linalg.norm(g_vec))
                    if self._overall_grad_sum is None:
                        self._overall_grad_sum = g_vec.astype(np.float64).copy()
                    else:
                        self._overall_grad_sum += g_vec.astype(np.float64)
                    src_name = str(rec.get("source", "default"))
                    if src_name not in self._source_grad_sums:
                        self._source_grad_sums[src_name] = g_vec.astype(np.float64).copy()
                    else:
                        self._source_grad_sums[src_name] += g_vec.astype(np.float64)

    def observe_step(self, info: dict[str, Any]) -> None:
        """Record optimizer-step scalar telemetry (e.g. TrainerCallback ``log_history``)."""
        step = int(info.get("step", 0) or 0)
        metrics = info.get("metrics")
        latest: dict[str, Any] = {}
        if isinstance(metrics, list) and metrics:
            latest = metrics[-1] if isinstance(metrics[-1], dict) else {}
        elif isinstance(metrics, dict):
            latest = metrics
        else:
            latest = info

        pt = self._steps.setdefault(step, {"step": step})
        mapping = {
            "loss": "train_loss",
            "train_loss": "train_loss",
            "eval_loss": "val_loss",
            "val_loss": "val_loss",
            "grad_norm": "grad_norm",
            "learning_rate": "learning_rate",
            "epoch": "epoch",
            "rewards/margins": "dpo_margin_mean",
            "dpo_margin_mean": "dpo_margin_mean",
            "logps/chosen": "chosen_logp",
            "logps/rejected": "rejected_logp",
            "rl_reward_mean": "rl_reward_mean",
            "rl_reward_std": "rl_reward_std",
            "rl_zero_var_ratio": "rl_zero_var_ratio",
            "kl": "kl",
            "response_length": "response_length",
        }
        for src_k, dst_k in mapping.items():
            val = _safe_float(latest.get(src_k))
            if val is not None:
                pt[dst_k] = val

    def build_bundle(
        self,
        *,
        run_dir: Path | None = None,
        node_id: str = "",
        parent_node_id: str | None = None,
        experiment_name: str = "",
        base_model: str | None = None,
        final_model: str | None = None,
        dataset_path: str | None = None,
        dynamics_gpu_seconds: float = 0.0,
    ) -> DynamicsBundle:
        row_meta = _load_row_meta_map(run_dir) if run_dir else {}
        previews = _load_train_previews(run_dir) if run_dir else {}

        ordered_steps = [self._steps[k] for k in sorted(self._steps)]
        max_step = max((s["step"] for s in ordered_steps), default=0)
        step_models = [
            StepPoint(
                progress=(s["step"] / max_step) if max_step > 0 else 1.0,
                **s,
            )
            for s in ordered_steps
        ]

        max_idx = max(
            [
                *(self._samples.keys()),
                *(row_meta.keys()),
            ],
            default=-1,
        )
        n_total = max_idx + 1 if max_idx >= 0 else 0

        sample_grads_mat = None
        sample_grad_valid = None
        overall_dir = None
        if self._sample_grads and self.projection_dim > 0 and n_total > 0:
            sample_grads_mat = np.zeros((n_total, self.projection_dim), dtype=np.float32)
            sample_grad_valid = np.zeros(n_total, dtype=bool)
            for idx, g_vec in self._sample_grads.items():
                if 0 <= idx < n_total:
                    sample_grads_mat[idx] = g_vec
                    sample_grad_valid[idx] = True
            if self._overall_grad_sum is not None:
                norm = float(np.linalg.norm(self._overall_grad_sum))
                if norm > 0:
                    overall_dir = (self._overall_grad_sum / norm).astype(np.float32)

        # Rebuild source_grads using final resolved row_meta source labels if sample_grads exist.
        source_sums: dict[str, np.ndarray] = {}
        if sample_grads_mat is not None and sample_grad_valid is not None:
            for idx in np.flatnonzero(sample_grad_valid):
                i = int(idx)
                src = (
                    self._samples.get(i, {}).get("source")
                    or row_meta.get(i, {}).get("source")
                    or "default"
                )
                if src not in source_sums:
                    source_sums[src] = sample_grads_mat[i].astype(np.float64).copy()
                else:
                    source_sums[src] += sample_grads_mat[i].astype(np.float64)
        else:
            source_sums = dict(self._source_grad_sums)

        source_names = sorted(source_sums)
        source_grads_mat = (
            np.stack([source_sums[s].astype(np.float32) for s in source_names], axis=0)
            if source_names
            else None
        )

        sample_records: list[SampleRecord] = []
        for idx in sorted(self._samples):
            raw = self._samples[idx]
            rm = row_meta.get(idx, {})
            pv = previews.get(idx, ("", ""))
            n_seen = int(raw.get("n_seen", 0))
            loss_start = raw.get("loss_start")
            loss_end = raw.get("loss_end")
            delta = (
                (loss_end - loss_start)
                if (loss_start is not None and loss_end is not None)
                else None
            )
            loss_var = None
            if n_seen >= 2:
                mean_l = raw["loss_sum"] / n_seen
                loss_var = max(0.0, raw["loss_sq_sum"] / n_seen - mean_l * mean_l)

            align = None
            if (
                overall_dir is not None
                and sample_grads_mat is not None
                and sample_grad_valid is not None
                and idx < n_total
                and sample_grad_valid[idx]
            ):
                align = _cosine_np(sample_grads_mat[idx], overall_dir)

            sample_records.append(
                SampleRecord(
                    index=idx,
                    id=rm.get("id") or f"row-{idx}",
                    source=str(raw.get("source") or rm.get("source") or "default"),
                    domain=str(rm.get("domain") or ""),
                    n_seen=max(1, n_seen),
                    loss_start=loss_start,
                    loss_end=loss_end,
                    delta_loss=delta,
                    loss_min=raw.get("loss_min"),
                    loss_var=loss_var,
                    regressed_in_run=bool(raw.get("regressed", False)),
                    loss_prefix_start=raw.get("loss_prefix_start"),
                    loss_prefix_end=raw.get("loss_prefix_end"),
                    loss_body_start=raw.get("loss_body_start"),
                    loss_body_end=raw.get("loss_body_end"),
                    loss_tail_start=raw.get("loss_tail_start"),
                    loss_tail_end=raw.get("loss_tail_end"),
                    token_entropy_end=raw.get("token_entropy_end"),
                    grad_norm=raw.get("grad_norm"),
                    grad_align_overall=align,
                    dpo_margin_start=raw.get("dpo_margin_start"),
                    dpo_margin_end=raw.get("dpo_margin_end"),
                    dpo_active_weight=raw.get("dpo_active_weight"),
                    prompt_preview=pv[0],
                    response_preview=pv[1],
                )
            )

        tp_step, tp_metric, tp_val, final_val = _compute_turning_point(step_models)
        plasticity = _compute_plasticity(step_models)
        meta = DynamicsMeta(
            node_id=node_id,
            parent_node_id=parent_node_id,
            experiment_name=experiment_name,
            method=self.method,
            capture_mode="in_run",
            base_model=base_model,
            final_model=final_model,
            dataset_path=dataset_path,
            n_samples=len(sample_records) or n_total,
            total_steps=max_step,
            turning_point_step=tp_step,
            turning_point_metric=tp_metric,
            turning_point_value=tp_val,
            final_metric_value=final_val,
            projection_dim=self.projection_dim,
            projection_seed=self.projection_seed,
            dynamics_gpu_seconds=dynamics_gpu_seconds,
            plasticity=plasticity,
        )
        return DynamicsBundle(
            meta=meta,
            steps=step_models,
            samples=sample_records,
            sample_grads=sample_grads_mat,
            sample_grad_valid=sample_grad_valid,
            source_names=source_names,
            source_grads=source_grads_mat,
        )

    def save(self, run_dir: str | Path, **meta_kwargs: Any) -> Path:
        rd = Path(run_dir)
        bundle = self.build_bundle(run_dir=rd, **meta_kwargs)
        return save_bundle(bundle, rd / DYNAMICS_DIRNAME)


class DynamicsRecorderHook:
    """``dataos_train.online`` non-mutating select/step observer that persists dynamics."""

    name = "dynamics_recorder"

    def __init__(
        self,
        hook: str | None = None,
        run_dir: str | None = None,
        method: str = "sft",
    ) -> None:
        hook_point = hook or "select"
        if hook_point not in {"select", "step"}:
            raise ValueError(f"{self.name} supports hook 'select' or 'step', got {hook!r}")
        self.hook_point = hook_point
        self.run_dir = run_dir
        self.recorder = InRunDynamicsRecorder(method=method)

    def setup(self, ctx: Any) -> None:
        del ctx

    def observe(self, batch: dict[str, Any]) -> None:
        self.recorder.observe_batch(batch)

    def decide(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        del ctx
        return None  # Pure observer: never alters the training sampler.

    def __call__(self, info: dict[str, Any]) -> None:
        self.recorder.observe_step(info)

    def flush(self, out_dir: str | Path | None = None, **meta_kwargs: Any) -> Path | None:
        target = out_dir or self.run_dir
        if not target:
            return None
        return self.recorder.save(target, **meta_kwargs)


def collect_llamafactory_dynamics(run_dir: str | Path) -> Path | None:
    """Harvest ``trainer_state.json`` into ``<run_dir>/dynamics/`` (merging live data if any)."""
    rd = Path(run_dir)
    dyn_dir = rd / DYNAMICS_DIRNAME
    existing = load_bundle_from_dir(dyn_dir) if (dyn_dir / META_FILE).is_file() else None

    meta_raw: dict[str, Any] = {}
    meta_file = rd / "dataos_meta.json"
    if meta_file.is_file():
        try:
            meta_raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta_raw = {}

    log_history: list[dict[str, Any]] = []
    for sub in ("adapter", "final_model"):
        ts = rd / sub / "trainer_state.json"
        if ts.is_file():
            try:
                data = json.loads(ts.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("log_history"), list):
                    log_history = [x for x in data["log_history"] if isinstance(x, dict)]
                    break
            except (OSError, ValueError):
                continue

    if existing is None and not log_history:
        return None

    step_map: dict[int, dict[str, Any]] = {}
    if existing is not None:
        for s in existing.steps:
            step_map[s.step] = s.model_dump(exclude_none=True)

    for entry in log_history:
        step = int(entry.get("step", 0) or 0)
        pt = step_map.setdefault(step, {"step": step})
        for src_k, dst_k in (
            ("loss", "train_loss"),
            ("eval_loss", "val_loss"),
            ("grad_norm", "grad_norm"),
            ("learning_rate", "learning_rate"),
            ("epoch", "epoch"),
            ("rewards/margins", "dpo_margin_mean"),
            ("logps/chosen", "chosen_logp"),
            ("logps/rejected", "rejected_logp"),
        ):
            val = _safe_float(entry.get(src_k))
            if val is not None:
                pt[dst_k] = val
        if "dpo_margin_mean" in pt and "dpo_active_ratio" not in pt:
            m_val = float(pt["dpo_margin_mean"])
            w = 1.0 / (1.0 + math.exp(min(max(m_val, -50.0), 50.0)))
            pt["dpo_active_ratio"] = w

    ordered = [step_map[k] for k in sorted(step_map)]
    max_step = max((s["step"] for s in ordered), default=0)
    steps = [
        StepPoint(
            **{
                **s,
                "progress": (s["step"] / max_step) if max_step > 0 else 1.0,
            }
        )
        for s in ordered
    ]

    tp_step, tp_metric, tp_val, final_val = _compute_turning_point(steps)
    plasticity = _compute_plasticity(steps)
    method = str(meta_raw.get("method", meta_raw.get("mode", "sft")))

    if existing is not None:
        existing.steps = steps
        existing.meta.method = method
        existing.meta.base_model = existing.meta.base_model or meta_raw.get("base_model")
        existing.meta.final_model = existing.meta.final_model or str(rd / "final_model")
        existing.meta.total_steps = max(existing.meta.total_steps, max_step)
        existing.meta.turning_point_step = tp_step
        existing.meta.turning_point_metric = tp_metric
        existing.meta.turning_point_value = tp_val
        existing.meta.final_metric_value = final_val
        existing.meta.plasticity = plasticity
        return save_bundle(existing, dyn_dir)

    row_meta = _load_row_meta_map(rd)
    meta = DynamicsMeta(
        method=method,
        capture_mode="log_harvest",
        base_model=meta_raw.get("base_model"),
        final_model=str(rd / "final_model"),
        n_samples=len(row_meta),
        total_steps=max_step,
        turning_point_step=tp_step,
        turning_point_metric=tp_metric,
        turning_point_value=tp_val,
        final_metric_value=final_val,
        plasticity=plasticity,
    )
    return save_bundle(DynamicsBundle(meta=meta, steps=steps), dyn_dir)


def _extract_verl_step_dict(raw: dict[str, Any], default_step: int) -> dict[str, Any]:
    step = int(
        raw.get("global_step")
        or raw.get("step")
        or raw.get("training/global_step")
        or default_step
    )
    pt: dict[str, Any] = {"step": step}

    def _pick(*candidates: str) -> float | None:
        for key in candidates:
            if key in raw and _safe_float(raw[key]) is not None:
                return float(raw[key])
        for k, v in raw.items():
            kl = k.lower()
            if any(c in kl for c in candidates) and _safe_float(v) is not None:
                return float(v)
        return None

    reward_mean = _pick("critic/rewards/mean", "critic/score/mean", "reward_mean", "reward")
    reward_std = _pick("critic/rewards/std", "reward_std", "advantages/std")
    zero_var = _pick("zero_var_ratio", "zero_std_ratio", "dead_group_ratio")
    kl_val = _pick("actor/kl_loss", "actor/ppo_kl", "kl_loss", "kl")
    resp_len = _pick("response_length/mean", "response_length")
    loss_val = _pick("actor/pg_loss", "actor/loss", "train_loss", "loss")
    grad_norm = _pick("actor/grad_norm", "grad_norm")

    if reward_mean is not None:
        pt["rl_reward_mean"] = reward_mean
    if reward_std is not None:
        pt["rl_reward_std"] = reward_std
    if zero_var is not None:
        pt["rl_zero_var_ratio"] = zero_var
    elif reward_std is not None and reward_std < 1e-4:
        pt["rl_zero_var_ratio"] = 1.0
    if kl_val is not None:
        pt["kl"] = kl_val
    if resp_len is not None:
        pt["response_length"] = resp_len
    if loss_val is not None:
        pt["train_loss"] = loss_val
    if grad_norm is not None:
        pt["grad_norm"] = grad_norm
    return pt


def collect_verl_dynamics(run_dir: str | Path) -> Path | None:
    """Harvest the FULL RL step trajectory from ``verl/metrics.jsonl`` or Slurm logs."""
    rd = Path(run_dir)
    meta_raw: dict[str, Any] = {}
    meta_file = rd / "dataos_meta.json"
    if meta_file.is_file():
        try:
            meta_raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta_raw = {}

    step_map: dict[int, dict[str, Any]] = {}
    mj = rd / "verl" / "metrics.jsonl"
    if mj.is_file():
        for idx, line in enumerate(mj.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    pt = _extract_verl_step_dict(data, idx)
                    step_map[pt["step"]] = {**step_map.get(pt["step"], {}), **pt}
            except (ValueError, TypeError):
                continue

    if not step_map:
        logs = sorted(rd.glob("slurm-*.out"))
        if (rd / "logs").is_dir():
            logs += sorted((rd / "logs").glob("*.out"))
        auto_step = 1
        for log_file in logs:
            for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
                pairs = {k: float(v) for k, v in _PAIR.findall(line)}
                if any(
                    any(tok in k.lower() for tok in ("reward", "kl", "response_length", "pg_loss"))
                    for k in pairs
                ):
                    pt = _extract_verl_step_dict(pairs, auto_step)
                    step_map[pt["step"]] = {**step_map.get(pt["step"], {}), **pt}
                    auto_step += 1

    if not step_map:
        return None

    ordered = [step_map[k] for k in sorted(step_map)]
    max_step = max((s["step"] for s in ordered), default=0)
    steps = [
        StepPoint(
            **{
                **s,
                "progress": (s["step"] / max_step) if max_step > 0 else 1.0,
            }
        )
        for s in ordered
    ]

    n_rows = 0
    count_file = rd / "data" / "rl" / "_count.json"
    if count_file.is_file():
        try:
            n_rows = int(json.loads(count_file.read_text(encoding="utf-8")).get("rows") or 0)
        except (OSError, ValueError, TypeError):
            n_rows = 0

    tp_step, tp_metric, tp_val, final_val = _compute_turning_point(steps)
    plasticity = _compute_plasticity(steps)
    meta = DynamicsMeta(
        method=str(meta_raw.get("mode", "grpo")),
        capture_mode="log_harvest",
        base_model=meta_raw.get("base_model"),
        final_model=str(rd / "final_model"),
        n_samples=n_rows,
        total_steps=max_step,
        turning_point_step=tp_step,
        turning_point_metric=tp_metric,
        turning_point_value=tp_val,
        final_metric_value=final_val,
        plasticity=plasticity,
    )
    return save_bundle(DynamicsBundle(meta=meta, steps=steps), rd / DYNAMICS_DIRNAME)


def _read_scores_jsonl(path: str | Path) -> dict[int, dict[str, Any]]:
    p = Path(path)
    if p.is_dir():
        p = p / "scores.jsonl"
    rows: dict[int, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[int(rec["index"])] = rec
    return rows


def build_differential_dynamics(
    *,
    out_dir: str | Path,
    trained_loss_scores: str | Path,
    ref_loss_scores: str | Path | None = None,
    trained_grad_dir: str | Path | None = None,
    dataset_records: Sequence[dict[str, Any]] | None = None,
    dataset_path: str | None = None,
    probe_scores: str | Path | None = None,
    probe_grad_dir: str | Path | None = None,
    probe_records: Sequence[dict[str, Any]] | None = None,
    node_id: str = "",
    parent_node_id: str | None = None,
    experiment_name: str = "",
    method: str = "curation_reset",
    base_model: str | None = None,
    final_model: str | None = None,
    projection_seed: int = 42,
    dynamics_gpu_seconds: float = 0.0,
) -> Path:
    """Reconstruct a full ``dynamics/`` bundle from cross-checkpoint ``modeljob`` outputs.

    Designed for frozen external trainers (Curation-Bench ``C_0 -> C_t``) and post-train
    differential diagnostics without requiring in-trainer monkeypatching.
    """
    end_rows = _read_scores_jsonl(trained_loss_scores)
    start_rows = _read_scores_jsonl(ref_loss_scores) if ref_loss_scores else {}

    if dataset_records is None and dataset_path:
        from dataos_train.data.convert import read_records

        dataset_records = read_records(dataset_path)

    sample_grads: np.ndarray | None = None
    sample_grad_valid: np.ndarray | None = None
    proj_dim = 0
    if trained_grad_dir is not None:
        gdir = Path(trained_grad_dir)
        feat_file = gdir / "features.npy" if gdir.is_dir() else gdir
        mask_file = feat_file.parent / "valid_mask.npy"
        if feat_file.is_file():
            sample_grads = np.asarray(np.load(feat_file), dtype=np.float32)
            proj_dim = int(sample_grads.shape[1]) if sample_grads.ndim == 2 else 0
            if mask_file.is_file():
                sample_grad_valid = np.asarray(np.load(mask_file), dtype=bool)
            else:
                sample_grad_valid = np.linalg.norm(sample_grads, axis=1) > 0

    overall_dir = None
    if (
        sample_grads is not None
        and sample_grad_valid is not None
        and np.any(sample_grad_valid)
    ):
        mean_g = sample_grads[sample_grad_valid].astype(np.float64).mean(axis=0)
        nrm = float(np.linalg.norm(mean_g))
        if nrm > 0:
            overall_dir = (mean_g / nrm).astype(np.float32)

    source_sums: dict[str, np.ndarray] = defaultdict(
        lambda: np.zeros(proj_dim, dtype=np.float64)
    )
    samples: list[SampleRecord] = []
    all_indices = sorted(set(end_rows) | set(start_rows))
    for idx in all_indices:
        er = end_rows.get(idx, {})
        sr = start_rows.get(idx, {})
        raw_rec = (
            dict(dataset_records[idx])
            if (dataset_records is not None and idx < len(dataset_records))
            else {}
        )
        meta_d = raw_rec.get("metadata") if isinstance(raw_rec.get("metadata"), dict) else {}
        source = str(
            raw_rec.get("source")
            or meta_d.get("source")
            or raw_rec.get("dataset")
            or raw_rec.get("data_source")
            or "default"
        )
        domain = str(
            raw_rec.get("domain")
            or meta_d.get("domain")
            or raw_rec.get("category")
            or ""
        )
        rid = str(raw_rec.get("dataos_id", raw_rec.get("id", f"row-{idx}")))
        prompt_pv = str(raw_rec.get("instruction", raw_rec.get("prompt", "")))[:240]
        resp_pv = str(raw_rec.get("output", raw_rec.get("response", "")))[:240]
        if not prompt_pv and isinstance(raw_rec.get("texts"), list) and raw_rec["texts"]:
            first_t = raw_rec["texts"][0]
            if isinstance(first_t, dict):
                prompt_pv = str(first_t.get("user", first_t.get("content", "")))[:240]
                resp_pv = str(first_t.get("assistant", ""))[:240]

        l_start = _safe_float(sr.get("loss"))
        l_end = _safe_float(er.get("loss"))
        delta = (l_end - l_start) if (l_start is not None and l_end is not None) else None

        gn = None
        align = None
        if (
            sample_grads is not None
            and sample_grad_valid is not None
            and idx < len(sample_grads)
            and sample_grad_valid[idx]
        ):
            g_vec = sample_grads[idx]
            gn = float(np.linalg.norm(g_vec))
            source_sums[source] += g_vec.astype(np.float64)
            if overall_dir is not None:
                align = _cosine_np(g_vec, overall_dir)

        samples.append(
            SampleRecord(
                index=idx,
                id=rid,
                source=source,
                domain=domain,
                n_seen=1,
                loss_start=l_start,
                loss_end=l_end,
                delta_loss=delta,
                regressed_in_run=bool(delta is not None and delta > 0.25),
                loss_prefix_start=_safe_float(sr.get("loss_prefix")),
                loss_prefix_end=_safe_float(er.get("loss_prefix")),
                loss_body_start=_safe_float(sr.get("loss_body")),
                loss_body_end=_safe_float(er.get("loss_body")),
                loss_tail_start=_safe_float(sr.get("loss_tail")),
                loss_tail_end=_safe_float(er.get("loss_tail")),
                token_entropy_end=_safe_float(er.get("token_entropy")),
                grad_norm=gn,
                grad_align_overall=align,
                prompt_preview=prompt_pv,
                response_preview=resp_pv,
            )
        )

    source_names = sorted(source_sums)
    source_grads = (
        np.stack([source_sums[s].astype(np.float32) for s in source_names], axis=0)
        if source_names and proj_dim > 0
        else None
    )

    probes: list[ProbeRecord] = []
    probe_grads: np.ndarray | None = None
    if probe_scores is not None:
        p_rows = _read_scores_jsonl(probe_scores)
        for pidx in sorted(p_rows):
            pr = p_rows[pidx]
            prec = (
                dict(probe_records[pidx])
                if (probe_records is not None and pidx < len(probe_records))
                else {}
            )
            pmeta = prec.get("metadata") if isinstance(prec.get("metadata"), dict) else {}
            probes.append(
                ProbeRecord(
                    index=pidx,
                    id=str(prec.get("id", f"probe-{pidx}")),
                    domain=str(
                        prec.get("domain")
                        or pmeta.get("domain")
                        or prec.get("category")
                        or prec.get("task")
                        or "general"
                    ),
                    loss=_safe_float(pr.get("loss")),
                    loss_prefix=_safe_float(pr.get("loss_prefix")),
                    loss_body=_safe_float(pr.get("loss_body")),
                    loss_tail=_safe_float(pr.get("loss_tail")),
                    token_entropy=_safe_float(pr.get("token_entropy")),
                    prompt_preview=str(prec.get("instruction", prec.get("prompt", "")))[:200],
                )
            )
    if probe_grad_dir is not None:
        pgdir = Path(probe_grad_dir)
        pfeat = pgdir / "features.npy" if pgdir.is_dir() else pgdir
        if pfeat.is_file():
            probe_grads = np.asarray(np.load(pfeat), dtype=np.float32)

    steps: list[StepPoint] = []
    starts = [s.loss_start for s in samples if s.loss_start is not None]
    ends = [s.loss_end for s in samples if s.loss_end is not None]
    ents_start = [
        _safe_float(start_rows[i].get("token_entropy"))
        for i in start_rows
        if _safe_float(start_rows[i].get("token_entropy")) is not None
    ]
    ents_end = [s.token_entropy_end for s in samples if s.token_entropy_end is not None]
    if starts:
        steps.append(
            StepPoint(
                step=0,
                progress=0.0,
                epoch=0.0,
                train_loss=float(np.mean(starts)),
                token_entropy=float(np.mean(ents_start)) if ents_start else None,
            )
        )
    if ends:
        steps.append(
            StepPoint(
                step=1,
                progress=1.0,
                epoch=1.0,
                train_loss=float(np.mean(ends)),
                token_entropy=float(np.mean(ents_end)) if ents_end else None,
            )
        )

    plasticity = _compute_plasticity(steps)
    meta = DynamicsMeta(
        node_id=node_id,
        parent_node_id=parent_node_id,
        experiment_name=experiment_name,
        method=method,
        capture_mode="differential",
        base_model=base_model,
        final_model=final_model,
        dataset_path=dataset_path,
        n_samples=len(samples),
        total_steps=len(steps),
        projection_dim=proj_dim,
        projection_seed=projection_seed,
        dynamics_gpu_seconds=dynamics_gpu_seconds,
        plasticity=plasticity,
    )
    bundle = DynamicsBundle(
        meta=meta,
        steps=steps,
        samples=samples,
        probes=probes,
        sample_grads=sample_grads,
        sample_grad_valid=sample_grad_valid,
        source_names=source_names,
        source_grads=source_grads,
        probe_grads=probe_grads,
    )
    return save_bundle(bundle, out_dir)

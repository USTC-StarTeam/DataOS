"""Read-only training dynamics analyzers for the 6 Leader diagnostic tools.

1. ``analyze_curve``     -> ``dataos-dynamics curve <node>``
2. ``analyze_sources``   -> ``dataos-dynamics sources <node>``
3. ``analyze_token_pos`` -> ``dataos-dynamics token-pos <node>``
4. ``analyze_signal``    -> ``dataos-dynamics signal <node>``
5. ``inspect_samples``   -> ``dataos-dynamics samples <node>``
6. ``analyze_trace``     -> ``dataos-dynamics trace <node>``

All six functions are pure CPU read-only queries over :class:`DynamicsBundle` (zero GPU
required, millisecond latency).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .schema import DynamicsBundle, SampleRecord, fetch_sample_full_text


def _mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def _unit(vec: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm) if nrm > 0.0 else np.zeros_like(vec)


# ---------------------------------------------------------------------------
# 1. curve: step trajectory + turning-point detection
# ---------------------------------------------------------------------------


def analyze_curve(bundle: DynamicsBundle, *, max_points: int = 12) -> dict[str, Any]:
    """Summarize step-by-step optimization trajectory and detect under/over-fitting."""
    steps = bundle.steps
    if not steps:
        return {
            "node_id": bundle.meta.node_id,
            "method": bundle.meta.method,
            "total_steps": bundle.meta.total_steps,
            "regime": "no_step_trace",
            "turning_point": None,
            "points": [],
        }

    if len(steps) <= max_points:
        chosen = list(steps)
    else:
        idxs = np.linspace(0, len(steps) - 1, num=max_points, dtype=int)
        chosen = [steps[int(i)] for i in sorted(set(idxs))]

    points = [p.model_dump(exclude_none=True) for p in chosen]

    # Diagnose training regime from curve shape.
    regime = "converging"
    val_losses = [s.val_loss for s in steps if s.val_loss is not None]
    train_losses = [s.train_loss for s in steps if s.train_loss is not None]
    rl_rewards = [s.rl_reward_mean for s in steps if s.rl_reward_mean is not None]

    if len(val_losses) >= 2 and val_losses[-1] > min(val_losses) * 1.05:
        regime = "overfitted_past_turning_point"
    elif len(rl_rewards) >= 3 and rl_rewards[-1] < max(rl_rewards) * 0.90 and max(rl_rewards) > 0:
        regime = "collapsed_past_turning_point"
    elif len(train_losses) >= 4:
        q = max(1, len(train_losses) // 4)
        total_drop = train_losses[0] - train_losses[-1]
        tail_drop = train_losses[-q - 1] - train_losses[-1]
        if total_drop > 0.05 and tail_drop > 0.35 * total_drop:
            regime = "underfitting_still_descending"
        elif abs(tail_drop) < 0.015 and train_losses[-1] < 0.20:
            regime = "saturated_plateau"
        elif abs(tail_drop) < 0.015:
            regime = "stalled_high_loss_plateau"

    tp = None
    if bundle.meta.turning_point_step is not None:
        tp = {
            "step": bundle.meta.turning_point_step,
            "metric": bundle.meta.turning_point_metric,
            "best_value": bundle.meta.turning_point_value,
            "final_value": bundle.meta.final_metric_value,
        }

    return {
        "node_id": bundle.meta.node_id,
        "method": bundle.meta.method,
        "total_steps": bundle.meta.total_steps,
        "regime": regime,
        "turning_point": tp,
        "points": points,
    }


# ---------------------------------------------------------------------------
# 2. sources: per-source absorption + K x K pairwise gradient tug-of-war matrix
# ---------------------------------------------------------------------------


def analyze_sources(
    bundle: DynamicsBundle,
    *,
    group_by: str = "source",
    easy_threshold: float = 0.15,
    hard_threshold: float = 1.50,
) -> dict[str, Any]:
    """Per-source learning absorption stats and K x K gradient cosine conflict table."""
    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for s in bundle.samples:
        key = (s.domain or "unlabeled") if group_by == "domain" else (s.source or "default")
        groups[key].append(s)

    rows: list[dict[str, Any]] = []
    for name in sorted(groups):
        items = groups[name]
        n = len(items)
        l_starts = [x.loss_start for x in items if x.loss_start is not None]
        l_ends = [x.loss_end for x in items if x.loss_end is not None]
        deltas = [x.delta_loss for x in items if x.delta_loss is not None]

        easy_cnt = sum(
            1
            for x in items
            if (x.loss_start is not None and x.loss_start <= easy_threshold)
            or (x.rl_zero_variance is True and (x.rl_reward_mean or 0.0) >= 0.95)
        )
        hard_cnt = sum(
            1
            for x in items
            if x.loss_end is not None
            and x.loss_end >= hard_threshold
            and (x.delta_loss is None or x.delta_loss >= -0.05)
        )
        reg_cnt = sum(1 for x in items if x.regressed_in_run)
        aligns = [x.grad_align_overall for x in items if x.grad_align_overall is not None]
        conflict_cnt = sum(1 for a in aligns if a < 0.0)

        rows.append(
            {
                "group": name,
                "count": n,
                "loss_start": _mean(l_starts),
                "loss_end": _mean(l_ends),
                "delta_loss": _mean(deltas),
                "already_easy_ratio": easy_cnt / n if n else 0.0,
                "unlearned_hard_ratio": hard_cnt / n if n else 0.0,
                "regressed_fragile_ratio": reg_cnt / n if n else 0.0,
                "grad_conflict_ratio": (conflict_cnt / len(aligns)) if aligns else None,
            }
        )

    # Build K x K pairwise gradient cosine matrix across groups.
    grad_vecs: dict[str, np.ndarray] = {}
    if (
        group_by == "source"
        and bundle.source_grads is not None
        and len(bundle.source_names) == len(bundle.source_grads)
    ):
        for s_name, vec in zip(bundle.source_names, bundle.source_grads, strict=True):
            if float(np.linalg.norm(vec)) > 0:
                grad_vecs[s_name] = _unit(vec.astype(np.float64))
    elif bundle.sample_grads is not None and bundle.sample_grad_valid is not None:
        sums: dict[str, np.ndarray] = {}
        for s in bundle.samples:
            if s.index < len(bundle.sample_grads) and bundle.sample_grad_valid[s.index]:
                key = (s.domain or "unlabeled") if group_by == "domain" else (s.source or "default")
                v = bundle.sample_grads[s.index].astype(np.float64)
                sums[key] = v.copy() if key not in sums else (sums[key] + v)
        for k, v in sums.items():
            if float(np.linalg.norm(v)) > 0:
                grad_vecs[k] = _unit(v)

    names = sorted(grad_vecs)
    matrix: dict[str, dict[str, float]] = {}
    conflicting_pairs: list[dict[str, Any]] = []
    synergistic_pairs: list[dict[str, Any]] = []
    for i, na in enumerate(names):
        matrix[na] = {}
        for j, nb in enumerate(names):
            sim = float(np.dot(grad_vecs[na], grad_vecs[nb]))
            matrix[na][nb] = round(sim, 4)
            if i < j:
                if sim <= -0.10:
                    conflicting_pairs.append({"pair": [na, nb], "cosine": round(sim, 4)})
                elif sim >= 0.20:
                    synergistic_pairs.append({"pair": [na, nb], "cosine": round(sim, 4)})

    conflicting_pairs.sort(key=lambda x: x["cosine"])
    synergistic_pairs.sort(key=lambda x: x["cosine"], reverse=True)

    return {
        "node_id": bundle.meta.node_id,
        "group_by": group_by,
        "groups": rows,
        "pairwise_gradient_cosine": matrix,
        "conflicting_pairs": conflicting_pairs,
        "synergistic_pairs": synergistic_pairs,
    }


# ---------------------------------------------------------------------------
# 3. token-pos: prefix (opening/format) vs body (reasoning) vs tail (EOS/answer)
# ---------------------------------------------------------------------------


def _diagnose_segment_bottleneck(
    prefix: float | None, body: float | None, tail: float | None
) -> str:
    vals = [v for v in (prefix, body, tail) if v is not None]
    if not vals:
        return "no_token_segment_data"
    avg = float(np.mean(vals))
    if avg <= 1e-6:
        return "all_segments_saturated"
    p = prefix if prefix is not None else 0.0
    b = body if body is not None else 0.0
    t = tail if tail is not None else 0.0
    if p >= max(b, t) * 1.25 and p > avg * 1.15:
        return "prefix_format_bottleneck"
    if t >= max(p, b) * 1.25 and t > avg * 1.15:
        return "tail_termination_bottleneck"
    if b >= max(p, t) * 1.15:
        return "body_reasoning_bottleneck"
    return "balanced_across_positions"


def analyze_token_pos(bundle: DynamicsBundle, *, group_by: str = "source") -> dict[str, Any]:
    """Compare opening/format vs reasoning-body vs closing/EOS token losses."""
    p_s = [s.loss_prefix_start for s in bundle.samples if s.loss_prefix_start is not None]
    p_e = [s.loss_prefix_end for s in bundle.samples if s.loss_prefix_end is not None]
    b_s = [s.loss_body_start for s in bundle.samples if s.loss_body_start is not None]
    b_e = [s.loss_body_end for s in bundle.samples if s.loss_body_end is not None]
    t_s = [s.loss_tail_start for s in bundle.samples if s.loss_tail_start is not None]
    t_e = [s.loss_tail_end for s in bundle.samples if s.loss_tail_end is not None]

    # Fall back to probes or steps if sample-level segments were not captured.
    if not p_e and bundle.probes:
        p_e = [p.loss_prefix for p in bundle.probes if p.loss_prefix is not None]
        b_e = [p.loss_body for p in bundle.probes if p.loss_body is not None]
        t_e = [p.loss_tail for p in bundle.probes if p.loss_tail is not None]
    if not p_e and bundle.steps:
        p_e = [s.loss_prefix for s in bundle.steps if s.loss_prefix is not None][-3:]
        b_e = [s.loss_body for s in bundle.steps if s.loss_body is not None][-3:]
        t_e = [s.loss_tail for s in bundle.steps if s.loss_tail is not None][-3:]

    overall_end = {
        "prefix_loss": _mean(p_e),
        "body_loss": _mean(b_e),
        "tail_loss": _mean(t_e),
    }
    overall_start = {
        "prefix_loss": _mean(p_s),
        "body_loss": _mean(b_s),
        "tail_loss": _mean(t_s),
    }
    bottleneck = _diagnose_segment_bottleneck(
        overall_end["prefix_loss"], overall_end["body_loss"], overall_end["tail_loss"]
    )

    by_group: list[dict[str, Any]] = []
    buckets: dict[str, list[SampleRecord]] = defaultdict(list)
    for s in bundle.samples:
        if any(v is not None for v in (s.loss_prefix_end, s.loss_body_end, s.loss_tail_end)):
            k = (s.domain or "unlabeled") if group_by == "domain" else (s.source or "default")
            buckets[k].append(s)
    for gname in sorted(buckets):
        items = buckets[gname]
        gp = _mean([x.loss_prefix_end for x in items if x.loss_prefix_end is not None])
        gb = _mean([x.loss_body_end for x in items if x.loss_body_end is not None])
        gt = _mean([x.loss_tail_end for x in items if x.loss_tail_end is not None])
        by_group.append(
            {
                "group": gname,
                "count": len(items),
                "prefix_loss": gp,
                "body_loss": gb,
                "tail_loss": gt,
                "bottleneck": _diagnose_segment_bottleneck(gp, gb, gt),
            }
        )

    return {
        "node_id": bundle.meta.node_id,
        "bottleneck": bottleneck,
        "start": overall_start,
        "end": overall_end,
        "by_group": by_group,
    }


# ---------------------------------------------------------------------------
# 4. signal: dead/zero-gradient waste ratio + node plasticity / drift health
# ---------------------------------------------------------------------------


def analyze_signal(
    bundle: DynamicsBundle,
    *,
    dpo_dead_margin: float = 2.5,
    sft_dead_loss: float = 0.08,
) -> dict[str, Any]:
    """Measure non-zero effective gradient ratio and checkpoint plasticity/rigidity."""
    method = bundle.meta.method.lower()
    signal_stats: dict[str, Any] = {"method": method}

    dpo_margins = [s.dpo_margin_end for s in bundle.samples if s.dpo_margin_end is not None]
    rl_stds = [s.rl_reward_std for s in bundle.samples if s.rl_reward_std is not None]
    rl_step_zeros = [s.rl_zero_var_ratio for s in bundle.steps if s.rl_zero_var_ratio is not None]
    sft_ends = [s.loss_end for s in bundle.samples if s.loss_end is not None]

    if dpo_margins or method in {"dpo", "orpo"}:
        if dpo_margins:
            n = len(dpo_margins)
            dead_sat = sum(1 for m in dpo_margins if m >= dpo_dead_margin) / n
            toxic_flip = sum(1 for m in dpo_margins if m <= -dpo_dead_margin) / n
            active = max(0.0, 1.0 - dead_sat - toxic_flip)
            signal_stats.update(
                {
                    "active_gradient_ratio": round(active, 4),
                    "dead_saturated_ratio": round(dead_sat, 4),
                    "toxic_flipped_ratio": round(toxic_flip, 4),
                    "margin_mean": _mean(dpo_margins),
                }
            )
        else:
            step_act = [s.dpo_active_ratio for s in bundle.steps if s.dpo_active_ratio is not None]
            step_mar = [s.dpo_margin_mean for s in bundle.steps if s.dpo_margin_mean is not None]
            act = float(step_act[-1]) if step_act else None
            signal_stats.update(
                {
                    "active_gradient_ratio": act,
                    "dead_saturated_ratio": (1.0 - act) if act is not None else None,
                    "margin_mean": float(step_mar[-1]) if step_mar else None,
                }
            )
    elif rl_stds or rl_step_zeros or method in {"grpo", "verl_ppo", "ppo"}:
        if rl_stds:
            n = len(rl_stds)
            zero_ratio = sum(1 for sd in rl_stds if sd < 1e-4) / n
        elif rl_step_zeros:
            zero_ratio = float(np.mean(rl_step_zeros[-max(1, len(rl_step_zeros) // 3) :]))
        else:
            zero_ratio = 0.0
        step_stds = [s.rl_reward_std for s in bundle.steps if s.rl_reward_std is not None]
        signal_stats.update(
            {
                "active_gradient_ratio": round(1.0 - zero_ratio, 4),
                "zero_variance_dead_ratio": round(zero_ratio, 4),
                "reward_std_mean": _mean(rl_stds or step_stds),
            }
        )
    elif sft_ends:
        n = len(sft_ends)
        dead = sum(1 for l_val in sft_ends if l_val <= sft_dead_loss) / n
        stalled = (
            sum(
                1
                for s in bundle.samples
                if (s.loss_end or 0.0) >= 1.5 and (s.delta_loss or 0.0) >= -0.05
            )
            / n
        )
        active = max(0.0, 1.0 - dead - stalled)
        signal_stats.update(
            {
                "active_gradient_ratio": round(active, 4),
                "dead_trivial_ratio": round(dead, 4),
                "stalled_unlearned_ratio": round(stalled, 4),
            }
        )
    else:
        signal_stats["active_gradient_ratio"] = None

    plast = bundle.meta.plasticity
    growable_advice = "safe_to_continue"
    if plast.status in {"rigid_low_entropy", "high_drift", "overfitted"}:
        growable_advice = f"branch_from_earlier_parent ({plast.status})"

    return {
        "node_id": bundle.meta.node_id,
        "signal": signal_stats,
        "branch_health": {
            **plast.model_dump(),
            "parent_selection_advice": growable_advice,
        },
    }


# ---------------------------------------------------------------------------
# 5. samples: inspect extreme trained samples with full raw text
# ---------------------------------------------------------------------------


def inspect_samples(
    bundle: DynamicsBundle,
    *,
    filter_by: str = "hardest",
    source: str | None = None,
    limit: int = 10,
    max_chars: int = 600,
) -> dict[str, Any]:
    """Retrieve the most extreme training samples alongside their raw text."""
    pool = [
        s
        for s in bundle.samples
        if (source is None or s.source == source or s.domain == source)
    ]

    if filter_by == "conflict":
        ranked = sorted(
            [s for s in pool if s.grad_align_overall is not None],
            key=lambda s: float(s.grad_align_overall or 0.0),
        )
    elif filter_by == "easiest":
        ranked = sorted(
            [s for s in pool if s.loss_end is not None],
            key=lambda s: (float(s.loss_start if s.loss_start is not None else s.loss_end), float(s.loss_end)),
        )
    elif filter_by == "regressed":
        ranked = sorted(
            pool,
            key=lambda s: (
                1 if s.regressed_in_run else 0,
                float((s.loss_end or 0.0) - (s.loss_min if s.loss_min is not None else (s.loss_start or 0.0))),
            ),
            reverse=True,
        )
    elif filter_by == "tail_stuck":
        ranked = sorted(
            [s for s in pool if s.loss_tail_end is not None],
            key=lambda s: float((s.loss_tail_end or 0.0) - (s.loss_body_end or 0.0)),
            reverse=True,
        )
    else:  # "hardest" (default)
        ranked = sorted(
            [s for s in pool if s.loss_end is not None],
            key=lambda s: (float(s.loss_end or 0.0), float(s.delta_loss or 0.0)),
            reverse=True,
        )

    picked = ranked[: max(1, limit)]
    out_items: list[dict[str, Any]] = []
    for s in picked:
        raw_txt = fetch_sample_full_text(bundle, s.index)
        trimmed_txt = {
            k: (str(v)[:max_chars] + ("..." if len(str(v)) > max_chars else ""))
            for k, v in raw_txt.items()
            if v
        }
        out_items.append(
            {
                "index": s.index,
                "id": s.id,
                "source": s.source,
                "domain": s.domain,
                "loss_start": s.loss_start,
                "loss_end": s.loss_end,
                "delta_loss": s.delta_loss,
                "regressed_in_run": s.regressed_in_run,
                "loss_prefix_end": s.loss_prefix_end,
                "loss_body_end": s.loss_body_end,
                "loss_tail_end": s.loss_tail_end,
                "grad_norm": s.grad_norm,
                "grad_align_overall": s.grad_align_overall,
                "dpo_margin_end": s.dpo_margin_end,
                "text": trimmed_txt,
            }
        )

    return {
        "node_id": bundle.meta.node_id,
        "filter": filter_by,
        "source_filter": source,
        "count": len(out_items),
        "samples": out_items,
    }


# ---------------------------------------------------------------------------
# 6. trace: parent-vs-child diff + gradient blame (who broke it) & prescribe (what fixes it)
# ---------------------------------------------------------------------------


def _target_and_anchor_directions(
    bundle: DynamicsBundle,
    parent_bundle: DynamicsBundle | None,
    target_domain: str | None,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Build normalized ``(target_failure_dir, mastered_anchor_dir, target_reason)``."""
    # 1. Prefer isolated probes if probe_grads exist.
    if bundle.probe_grads is not None and len(bundle.probes) == len(bundle.probe_grads):
        parent_probe_loss = (
            {p.index: p.loss for p in parent_bundle.probes if p.loss is not None}
            if parent_bundle
            else {}
        )
        fail_vecs: list[np.ndarray] = []
        anchor_vecs: list[np.ndarray] = []
        for p in bundle.probes:
            g = bundle.probe_grads[p.index].astype(np.float64)
            if float(np.linalg.norm(g)) == 0.0:
                continue
            p_prev = parent_probe_loss.get(p.index)
            regressed = (
                p_prev is not None and p.loss is not None and (p.loss - p_prev) > 0.10
            )
            if target_domain:
                if p.domain == target_domain:
                    fail_vecs.append(g)
                elif p.loss is not None and p.loss < 0.6:
                    anchor_vecs.append(g)
            else:
                if regressed or (p.loss is not None and p.loss >= 1.0):
                    fail_vecs.append(g)
                elif p.loss is not None and p.loss <= 0.5:
                    anchor_vecs.append(g)
        if fail_vecs:
            t_dir = _unit(np.mean(np.stack(fail_vecs, axis=0), axis=0))
            a_dir = (
                _unit(np.mean(np.stack(anchor_vecs, axis=0), axis=0))
                if anchor_vecs
                else None
            )
            reason = f"probes:{target_domain or 'regressed_and_high_loss'} (n={len(fail_vecs)})"
            return t_dir, a_dir, reason

    # 2. Fall back to high-loss / regressed samples in sample_grads.
    if bundle.sample_grads is not None and bundle.sample_grad_valid is not None:
        fail_vecs = []
        anchor_vecs = []
        for s in bundle.samples:
            if s.index >= len(bundle.sample_grads) or not bundle.sample_grad_valid[s.index]:
                continue
            g = bundle.sample_grads[s.index].astype(np.float64)
            if target_domain and (s.domain == target_domain or s.source == target_domain):
                if (s.loss_end or 0.0) >= 0.5:
                    fail_vecs.append(g)
            elif not target_domain and (s.regressed_in_run or (s.loss_end or 0.0) >= 1.2):
                fail_vecs.append(g)
            elif (s.loss_end is not None and s.loss_end <= 0.4) and not s.regressed_in_run:
                anchor_vecs.append(g)
        if fail_vecs:
            t_dir = _unit(np.mean(np.stack(fail_vecs, axis=0), axis=0))
            a_dir = (
                _unit(np.mean(np.stack(anchor_vecs, axis=0), axis=0))
                if anchor_vecs
                else None
            )
            reason = f"samples:{target_domain or 'unlearned_and_regressed'} (n={len(fail_vecs)})"
            return t_dir, a_dir, reason

    return None, None, "no_gradient_features_available"


def analyze_trace(
    bundle: DynamicsBundle,
    *,
    parent_bundle: DynamicsBundle | None = None,
    target_domain: str | None = None,
    candidate_features: dict[str, str | Path] | None = None,
    anchor_penalty: float = 0.5,
    top_k: int = 5,
) -> dict[str, Any]:
    """Parent-vs-child domain diff + gradient blame (culprits) & prescribe (pool remedies)."""
    # Part A: Parent vs Child domain diff
    domain_diff: list[dict[str, Any]] = []
    if parent_bundle is not None:
        if bundle.probes and parent_bundle.probes:
            p_by_dom: dict[str, list[float]] = defaultdict(list)
            c_by_dom: dict[str, list[float]] = defaultdict(list)
            for p in parent_bundle.probes:
                if p.loss is not None:
                    p_by_dom[p.domain].append(p.loss)
            for p in bundle.probes:
                if p.loss is not None:
                    c_by_dom[p.domain].append(p.loss)
            for dom in sorted(set(p_by_dom) & set(c_by_dom)):
                pm = float(np.mean(p_by_dom[dom]))
                cm = float(np.mean(c_by_dom[dom]))
                domain_diff.append(
                    {
                        "domain": dom,
                        "parent_loss": round(pm, 4),
                        "child_loss": round(cm, 4),
                        "delta_loss": round(cm - pm, 4),
                        "verdict": (
                            "forgotten_regressed"
                            if (cm - pm) > 0.05
                            else ("improved" if (cm - pm) < -0.05 else "unchanged")
                        ),
                    }
                )
        else:
            p_by_src: dict[str, list[float]] = defaultdict(list)
            c_by_src: dict[str, list[float]] = defaultdict(list)
            for s in parent_bundle.samples:
                if s.loss_end is not None:
                    p_by_src[s.domain or s.source].append(s.loss_end)
            for s in bundle.samples:
                if s.loss_end is not None:
                    c_by_src[s.domain or s.source].append(s.loss_end)
            for dom in sorted(set(p_by_src) & set(c_by_src)):
                pm = float(np.mean(p_by_src[dom]))
                cm = float(np.mean(c_by_src[dom]))
                domain_diff.append(
                    {
                        "domain": dom,
                        "parent_loss": round(pm, 4),
                        "child_loss": round(cm, 4),
                        "delta_loss": round(cm - pm, 4),
                        "verdict": (
                            "forgotten_regressed"
                            if (cm - pm) > 0.05
                            else ("improved" if (cm - pm) < -0.05 else "unchanged")
                        ),
                    }
                )
        domain_diff.sort(key=lambda r: r["delta_loss"], reverse=True)

    # Auto-pick the most regressed domain if caller gave no target_domain.
    effective_target = target_domain
    if effective_target is None and domain_diff and domain_diff[0]["delta_loss"] > 0.05:
        effective_target = str(domain_diff[0]["domain"])

    target_dir, anchor_dir, target_basis = _target_and_anchor_directions(
        bundle, parent_bundle, effective_target
    )

    # Part B: Blame — which trained sources & samples opposed target_dir (negative cosine)?
    blame_sources: list[dict[str, Any]] = []
    blame_samples: list[dict[str, Any]] = []
    if target_dir is not None:
        if bundle.source_grads is not None and len(bundle.source_names) == len(bundle.source_grads):
            for s_name, vec in zip(bundle.source_names, bundle.source_grads, strict=True):
                u = _unit(vec.astype(np.float64))
                if float(np.linalg.norm(u)) == 0.0:
                    continue
                sim = float(np.dot(u, target_dir))
                blame_sources.append(
                    {"source": s_name, "alignment_with_target": round(sim, 4)}
                )
            blame_sources.sort(key=lambda x: x["alignment_with_target"])

        if bundle.sample_grads is not None and bundle.sample_grad_valid is not None:
            scored_train: list[tuple[float, SampleRecord]] = []
            for s in bundle.samples:
                if s.index < len(bundle.sample_grads) and bundle.sample_grad_valid[s.index]:
                    u = _unit(bundle.sample_grads[s.index].astype(np.float64))
                    if float(np.linalg.norm(u)) > 0.0:
                        scored_train.append((float(np.dot(u, target_dir)), s))
            scored_train.sort(key=lambda x: x[0])
            for sim, s in scored_train[: max(1, top_k)]:
                blame_samples.append(
                    {
                        "index": s.index,
                        "id": s.id,
                        "source": s.source,
                        "domain": s.domain,
                        "alignment_with_target": round(sim, 4),
                        "loss_end": s.loss_end,
                        "prompt_preview": s.prompt_preview,
                    }
                )

    # Part C: Prescribe — rank candidate pool sources by target alignment minus anchor conflict!
    prescribed_sources: list[dict[str, Any]] = []
    if target_dir is not None and candidate_features:
        for cand_name, cand_path in sorted(candidate_features.items()):
            cp = Path(cand_path)
            feat_p = cp / "features.npy" if cp.is_dir() else cp
            mask_p = feat_p.parent / "valid_mask.npy"
            if not feat_p.is_file():
                continue
            mat = np.asarray(np.load(feat_p), dtype=np.float64)
            if mat.ndim != 2 or mat.shape[1] != target_dir.size:
                continue
            if mask_p.is_file():
                valid = np.asarray(np.load(mask_p), dtype=bool)
                mat = mat[valid]
            if len(mat) == 0:
                continue
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            keep = norms.ravel() > 0
            if not np.any(keep):
                continue
            unit_mat = mat[keep] / norms[keep]
            aligns = unit_mat @ target_dir
            conflicts = (
                np.maximum(0.0, -(unit_mat @ anchor_dir))
                if anchor_dir is not None
                else np.zeros_like(aligns)
            )
            net_utility = aligns - anchor_penalty * conflicts
            top_slice = np.sort(net_utility)[::-1][: max(1, min(len(net_utility), 100))]
            prescribed_sources.append(
                {
                    "candidate_source": cand_name,
                    "n_candidates": int(unit_mat.shape[0]),
                    "mean_target_alignment": round(float(np.mean(aligns)), 4),
                    "anchor_conflict_rate": round(float(np.mean(conflicts > 0.10)), 4),
                    "top_net_utility": round(float(np.mean(top_slice)), 4),
                }
            )
        prescribed_sources.sort(key=lambda r: r["top_net_utility"], reverse=True)

    return {
        "node_id": bundle.meta.node_id,
        "parent_node_id": parent_bundle.meta.node_id if parent_bundle else bundle.meta.parent_node_id,
        "target_domain": effective_target,
        "target_basis": target_basis,
        "domain_diff": domain_diff,
        "blame_sources": blame_sources,
        "blame_culprit_samples": blame_samples,
        "prescribed_candidates": prescribed_sources,
    }

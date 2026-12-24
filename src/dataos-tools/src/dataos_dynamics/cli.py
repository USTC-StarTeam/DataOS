"""Leader-only read-only CLI for inspecting training dynamics across experiment tree nodes.

Six core diagnostic commands:
  1. ``dataos-dynamics curve <node>``      — step curve & turning-point check
  2. ``dataos-dynamics sources <node>``    — per-source absorption & KxK gradient tug-of-war
  3. ``dataos-dynamics token-pos <node>``  — prefix (format) vs body (reasoning) vs tail (EOS)
  4. ``dataos-dynamics signal <node>``     — dead/zero-gradient ratio & branch plasticity health
  5. ``dataos-dynamics samples <node>``    — print raw text of extreme hard/conflict/easy rows
  6. ``dataos-dynamics trace <node>``      — parent-vs-child diff + gradient blame & prescribe

Plus ``build-diff`` for post-train differential reconstruction (e.g. Curation-Bench).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from .analyzer import (
    analyze_curve,
    analyze_signal,
    analyze_sources,
    analyze_token_pos,
    analyze_trace,
    inspect_samples,
)
from .recorder import build_differential_dynamics
from .schema import resolve_bundle


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.1f}%"


def _render_curve_text(res: dict[str, Any]) -> str:
    lines = [
        f"=== Dynamics Curve: node={res['node_id'] or '-'} "
        f"(method={res['method']}, steps={res['total_steps']}) ===",
        f"Regime verdict: {res['regime']}",
    ]
    tp = res.get("turning_point")
    if tp:
        lines.append(
            f"Best turning point: step {tp['step']} ({tp['metric']}={_fmt_num(tp['best_value'])}, "
            f"final={_fmt_num(tp['final_value'])})"
        )
    pts = res.get("points") or []
    if pts:
        lines.append(
            "step | prog  | train_loss | val_loss | grad_norm | entropy | dpo_margin | rl_reward | kl"
        )
        for p in pts:
            lines.append(
                f"{p.get('step', 0):>4} | {_fmt_pct(p.get('progress')):>5} | "
                f"{_fmt_num(p.get('train_loss')):>10} | {_fmt_num(p.get('val_loss')):>8} | "
                f"{_fmt_num(p.get('grad_norm')):>9} | {_fmt_num(p.get('token_entropy')):>7} | "
                f"{_fmt_num(p.get('dpo_margin_mean')):>10} | "
                f"{_fmt_num(p.get('rl_reward_mean')):>9} | {_fmt_num(p.get('kl'))}"
            )
    return "\n".join(lines)


def _render_sources_text(res: dict[str, Any]) -> str:
    lines = [
        f"=== Source Dynamics & Gradient Tug-of-War: node={res['node_id'] or '-'} "
        f"(by={res['group_by']}) ==="
    ]
    groups = res.get("groups") or []
    if groups:
        lines.append(
            "group | count | loss_start -> loss_end (delta) | easy% | hard_unlearned% | "
            "fragile% | grad_conflict%"
        )
        for g in groups:
            lines.append(
                f"{g['group']} | {g['count']} | "
                f"{_fmt_num(g['loss_start'])} -> {_fmt_num(g['loss_end'])} "
                f"({_fmt_num(g['delta_loss'])}) | {_fmt_pct(g['already_easy_ratio'])} | "
                f"{_fmt_pct(g['unlearned_hard_ratio'])} | "
                f"{_fmt_pct(g['regressed_fragile_ratio'])} | "
                f"{_fmt_pct(g['grad_conflict_ratio'])}"
            )
    conflicts = res.get("conflicting_pairs") or []
    if conflicts:
        lines.append("\nConflicting pairs (negative gradient cosine — pulling against each other):")
        for c in conflicts:
            lines.append(f"  - {c['pair'][0]} vs {c['pair'][1]}: cos={c['cosine']:+.4f}")
    synergies = res.get("synergistic_pairs") or []
    if synergies:
        lines.append("Synergistic pairs (positive gradient cosine):")
        for s in synergies:
            lines.append(f"  + {s['pair'][0]} vs {s['pair'][1]}: cos={s['cosine']:+.4f}")
    return "\n".join(lines)


def _render_token_pos_text(res: dict[str, Any]) -> str:
    end = res.get("end") or {}
    start = res.get("start") or {}
    lines = [
        f"=== Token-Position Loss Dynamics: node={res['node_id'] or '-'} ===",
        f"Primary bottleneck: {res['bottleneck']}",
        f"Overall start -> end: "
        f"prefix(format)={_fmt_num(start.get('prefix_loss'))}->{_fmt_num(end.get('prefix_loss'))} | "
        f"body(reasoning)={_fmt_num(start.get('body_loss'))}->{_fmt_num(end.get('body_loss'))} | "
        f"tail(answer/EOS)={_fmt_num(start.get('tail_loss'))}->{_fmt_num(end.get('tail_loss'))}",
    ]
    for g in res.get("by_group") or []:
        lines.append(
            f"  [{g['group']} n={g['count']}] prefix={_fmt_num(g['prefix_loss'])} | "
            f"body={_fmt_num(g['body_loss'])} | tail={_fmt_num(g['tail_loss'])} "
            f"-> {g['bottleneck']}"
        )
    return "\n".join(lines)


def _render_signal_text(res: dict[str, Any]) -> str:
    sig = res.get("signal") or {}
    bh = res.get("branch_health") or {}
    lines = [
        f"=== Effective Gradient Signal & Branch Health: node={res['node_id'] or '-'} ===",
        f"Method: {sig.get('method')} | Active gradient ratio: "
        f"{_fmt_pct(sig.get('active_gradient_ratio'))}",
    ]
    for k, v in sig.items():
        if k not in {"method", "active_gradient_ratio"} and v is not None:
            lines.append(f"  {k}: {_fmt_pct(v) if 'ratio' in k else _fmt_num(v)}")
    lines.append(
        f"Branch plasticity status: {bh.get('status')} -> {bh.get('parent_selection_advice')}"
    )
    lines.append(
        f"  entropy: {_fmt_num(bh.get('entropy_start'))} -> {_fmt_num(bh.get('entropy_end'))} "
        f"(ratio={_fmt_num(bh.get('entropy_ratio'))}) | kl_drift={_fmt_num(bh.get('kl_drift'))}"
    )
    return "\n".join(lines)


def _render_samples_text(res: dict[str, Any]) -> str:
    lines = [
        f"=== Extreme Trained Samples: node={res['node_id'] or '-'} "
        f"(filter={res['filter']}, count={res['count']}) ==="
    ]
    for item in res.get("samples") or []:
        lines.append(
            f"\n[row #{item['index']} | id={item['id']} | source={item['source']}] "
            f"loss={_fmt_num(item['loss_start'])}->{_fmt_num(item['loss_end'])} "
            f"(delta={_fmt_num(item['delta_loss'])}) | "
            f"grad_align={_fmt_num(item['grad_align_overall'])} | "
            f"regressed={item['regressed_in_run']}"
        )
        for tk, tv in (item.get("text") or {}).items():
            lines.append(f"  {tk}: {tv}")
    return "\n".join(lines)


def _render_trace_text(res: dict[str, Any]) -> str:
    lines = [
        f"=== Dynamics Trace (Diff + Blame + Prescribe): node={res['node_id'] or '-'} "
        f"(parent={res.get('parent_node_id') or '-'}, target={res.get('target_domain') or 'auto'}) ===",
        f"Target gradient basis: {res.get('target_basis')}",
    ]
    diffs = res.get("domain_diff") or []
    if diffs:
        lines.append("\nParent -> Child domain loss change:")
        for d in diffs:
            lines.append(
                f"  {d['domain']}: {_fmt_num(d['parent_loss'])} -> {_fmt_num(d['child_loss'])} "
                f"(delta={d['delta_loss']:+.4f}, {d['verdict']})"
            )
    blames = res.get("blame_sources") or []
    if blames:
        lines.append("\nBlame (trained sources ranked by opposition to target):")
        for b in blames:
            lines.append(
                f"  {b['source']}: target_cos={b['alignment_with_target']:+.4f}"
            )
    culprits = res.get("blame_culprit_samples") or []
    if culprits:
        lines.append("Top culprit trained samples:")
        for c in culprits:
            lines.append(
                f"  row #{c['index']} ({c['source']}): target_cos={c['alignment_with_target']:+.4f} "
                f"| loss_end={_fmt_num(c['loss_end'])} | {c['prompt_preview'][:100]}"
            )
    prescribed = res.get("prescribed_candidates") or []
    if prescribed:
        lines.append("\nPrescribe (candidate pool sources ranked by net target utility):")
        for p in prescribed:
            lines.append(
                f"  {p['candidate_source']} (n={p['n_candidates']}): "
                f"top_net_utility={p['top_net_utility']:+.4f} | "
                f"target_align={p['mean_target_alignment']:+.4f} | "
                f"anchor_conflict_rate={_fmt_pct(p['anchor_conflict_rate'])}"
            )
    return "\n".join(lines)


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected NAME=PATH pair, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("node", help="tree node ID (e.g. n0002) or path to run/dynamics dir")
    p.add_argument("--project", default=None, help="project directory containing tree.json")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dataos-dynamics",
        description="Read-only training dynamics diagnostic toolkit for the DataOS Leader.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. curve
    p_curve = sub.add_parser("curve", help="Step trajectory curve and turning-point diagnosis")
    _add_common_args(p_curve)
    p_curve.add_argument("--points", type=int, default=12, help="max trajectory points to display")

    # 2. sources
    p_sources = sub.add_parser(
        "sources", help="Per-source absorption stats and KxK gradient tug-of-war table"
    )
    _add_common_args(p_sources)
    p_sources.add_argument("--by", choices=["source", "domain"], default="source")
    p_sources.add_argument("--easy-threshold", type=float, default=0.15)
    p_sources.add_argument("--hard-threshold", type=float, default=1.50)

    # 3. token-pos
    p_tok = sub.add_parser(
        "token-pos", help="Segmented loss across prefix (format) / body (reasoning) / tail (EOS)"
    )
    _add_common_args(p_tok)
    p_tok.add_argument("--by", choices=["source", "domain"], default="source")

    # 4. signal
    p_sig = sub.add_parser(
        "signal", help="Effective non-zero gradient ratio and branch plasticity/drift health"
    )
    _add_common_args(p_sig)
    p_sig.add_argument("--dpo-dead-margin", type=float, default=2.5)
    p_sig.add_argument("--sft-dead-loss", type=float, default=0.08)

    # 5. samples
    p_smp = sub.add_parser(
        "samples", help="Inspect raw text of extreme trained rows (hardest/conflict/easiest)"
    )
    _add_common_args(p_smp)
    p_smp.add_argument(
        "--filter",
        dest="filter_by",
        choices=["hardest", "conflict", "easiest", "regressed", "tail_stuck"],
        default="hardest",
    )
    p_smp.add_argument("--source", default=None, help="restrict to one source or domain")
    p_smp.add_argument("-n", "--limit", type=int, default=10)
    p_smp.add_argument("--max-chars", type=int, default=600)

    # 6. trace
    p_trc = sub.add_parser(
        "trace", help="Parent-vs-child domain diff + gradient blame & candidate prescription"
    )
    _add_common_args(p_trc)
    p_trc.add_argument("--parent", default=None, help="override parent node ID or path")
    p_trc.add_argument("--target", default=None, help="target regressed/weak domain to trace")
    p_trc.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="candidate source features as NAME=DIR_OR_NPY (repeatable)",
    )
    p_trc.add_argument("--anchor-penalty", type=float, default=0.5)
    p_trc.add_argument("-k", "--top-k", type=int, default=5)

    # Helper: build-diff (post-train / Curation-Bench differential dynamics builder)
    p_bd = sub.add_parser(
        "build-diff", help="Build a dynamics/ bundle from reference and trained modeljob outputs"
    )
    p_bd.add_argument("--out-dir", required=True)
    p_bd.add_argument("--trained-scores", required=True)
    p_bd.add_argument("--ref-scores", default=None)
    p_bd.add_argument("--trained-grads", default=None)
    p_bd.add_argument("--dataset", default=None)
    p_bd.add_argument("--probe-scores", default=None)
    p_bd.add_argument("--probe-grads", default=None)
    p_bd.add_argument("--node-id", default="")
    p_bd.add_argument("--parent-node-id", default=None)
    p_bd.add_argument("--method", default="curation_reset")
    p_bd.add_argument("--gpu-seconds", type=float, default=0.0)

    args = ap.parse_args(argv)

    if args.cmd == "build-diff":
        out = build_differential_dynamics(
            out_dir=args.out_dir,
            trained_loss_scores=args.trained_scores,
            ref_loss_scores=args.ref_scores,
            trained_grad_dir=args.trained_grads,
            dataset_path=args.dataset,
            probe_scores=args.probe_scores,
            probe_grad_dir=args.probe_grads,
            node_id=args.node_id,
            parent_node_id=args.parent_node_id,
            method=args.method,
            dynamics_gpu_seconds=args.gpu_seconds,
        )
        print(json.dumps({"dynamics_dir": str(out)}, ensure_ascii=False))
        return 0

    bundle = resolve_bundle(args.node, project_dir=args.project)

    if args.cmd == "curve":
        res = analyze_curve(bundle, max_points=args.points)
        renderer = _render_curve_text
    elif args.cmd == "sources":
        res = analyze_sources(
            bundle,
            group_by=args.by,
            easy_threshold=args.easy_threshold,
            hard_threshold=args.hard_threshold,
        )
        renderer = _render_sources_text
    elif args.cmd == "token-pos":
        res = analyze_token_pos(bundle, group_by=args.by)
        renderer = _render_token_pos_text
    elif args.cmd == "signal":
        res = analyze_signal(
            bundle,
            dpo_dead_margin=args.dpo_dead_margin,
            sft_dead_loss=args.sft_dead_loss,
        )
        renderer = _render_signal_text
    elif args.cmd == "samples":
        res = inspect_samples(
            bundle,
            filter_by=args.filter_by,
            source=args.source,
            limit=args.limit,
            max_chars=args.max_chars,
        )
        renderer = _render_samples_text
    elif args.cmd == "trace":
        parent_bundle = None
        parent_note = None
        parent_ref = args.parent or bundle.meta.parent_node_id
        if parent_ref:
            try:
                parent_bundle = resolve_bundle(parent_ref, project_dir=args.project)
            except FileNotFoundError as exc:
                if args.parent and "exists in tree.json, but no dynamics/" not in str(exc):
                    raise
                if "exists in tree.json, but no dynamics/" in str(exc):
                    parent_note = (
                        f"Parent node '{parent_ref}' has no training dynamics archive "
                        "(e.g. untrained baseline); reporting single-node trace."
                    )
            except KeyError:
                if args.parent:
                    raise
        res = analyze_trace(
            bundle,
            parent_bundle=parent_bundle,
            target_domain=args.target,
            candidate_features=_parse_kv_pairs(args.candidate),
            anchor_penalty=args.anchor_penalty,
            top_k=args.top_k,
        )
        if parent_note:
            res["note"] = parent_note
        renderer = _render_trace_text
    else:
        raise ValueError(f"unknown command {args.cmd!r}")

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(renderer(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

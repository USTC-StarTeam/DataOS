"""Tests for training dynamics capture, differential builder, and the 6 Leader CLI tools."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import dataos.cli as top_cli
import dataos_train.modeljob as mj
from dataos_dynamics import (
    InRunDynamicsRecorder,
    build_differential_dynamics,
    collect_llamafactory_dynamics,
    collect_verl_dynamics,
    resolve_bundle,
)
from dataos_dynamics.cli import main as dynamics_main
from dataos_train.modeljob import gradient
from dataos_train.online import resolve_online_ops


def _make_sample_project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()

    # Parent node n0001
    p_dir = proj / "round-0001" / "experiments" / "parent-sft"
    p_dir.mkdir(parents=True)
    p_rec = InRunDynamicsRecorder(method="sft", projection_dim=4)
    p_rec.observe_batch(
        {
            "step": 10,
            "epoch": 1,
            "row_indices": [0, 1],
            "sources": ["math_src", "chat_src"],
            "losses": [0.30, 0.40],
            "prefix_losses": [0.20, 0.30],
            "body_losses": [0.35, 0.45],
            "tail_losses": [0.25, 0.35],
            "token_entropies": [0.9, 0.8],
            "sample_grads": [
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            ],
        }
    )
    p_bundle = p_rec.build_bundle(node_id="n0001", experiment_name="parent-sft")
    from dataos_dynamics.schema import ProbeRecord, save_bundle

    p_bundle.probes = [
        ProbeRecord(index=0, id="p0", domain="math", loss=0.35),
        ProbeRecord(index=1, id="p1", domain="code", loss=0.90),
    ]
    p_bundle.probe_grads = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    save_bundle(p_bundle, p_dir / "dynamics")
    (p_dir / "report.json").write_text(
        json.dumps({"id": "n0001", "status": "completed", "stages": {"eval": {"score": 41.0}}}),
        encoding="utf-8",
    )

    # Child node n0002: improves code, forgets math due to noisy_chat fighting math!
    c_dir = proj / "round-0002" / "experiments" / "child-mix"
    (c_dir / "data" / "sft").mkdir(parents=True)
    raw_train = [
        {"instruction": "Solve 2+2", "input": "", "output": "4"},
        {"instruction": "Write def f():", "input": "", "output": "return 1"},
        {"instruction": "Broken truncated row...", "input": "", "output": "??? unclosed <think>"},
    ]
    (c_dir / "data" / "sft" / "train.json").write_text(
        json.dumps(raw_train), encoding="utf-8"
    )
    row_meta = [
        {"index": 0, "id": "m0", "source": "math_src", "domain": "math"},
        {"index": 1, "id": "c1", "source": "code_src", "domain": "code"},
        {"index": 2, "id": "n2", "source": "noisy_chat", "domain": "chat"},
    ]
    (c_dir / "data" / "sft" / "row_meta.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in row_meta), encoding="utf-8"
    )

    rec = InRunDynamicsRecorder(method="sft", projection_dim=4)
    # Step 10: midpoint is best val_loss
    rec.observe_batch(
        {
            "step": 10,
            "epoch": 0,
            "row_indices": [0, 1, 2],
            "losses": [0.10, 1.10, 2.40],
            "prefix_losses": [0.08, 0.40, 3.10],
            "body_losses": [0.10, 1.20, 2.10],
            "tail_losses": [0.12, 1.50, 2.20],
            "token_entropies": [0.80, 0.75, 0.90],
        }
    )
    rec.observe_step({"step": 10, "metrics": {"loss": 1.20, "eval_loss": 0.52, "grad_norm": 1.1}})
    # Step 20: overfitted past turning point; math regressed in-run; noisy_chat opposes math!
    rec.observe_batch(
        {
            "step": 20,
            "epoch": 1,
            "row_indices": [0, 1, 2],
            "losses": [0.55, 0.35, 2.50],
            "prefix_losses": [0.50, 0.30, 3.40],
            "body_losses": [0.55, 0.35, 2.00],
            "tail_losses": [0.60, 0.40, 2.10],
            "token_entropies": [0.12, 0.14, 0.15],
            "sample_grads": [
                np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32),
                np.array([0.2, 1.0, 0.0, 0.0], dtype=np.float32),
                np.array([-0.95, -0.1, 0.0, 0.0], dtype=np.float32),
            ],
        }
    )
    rec.observe_step({"step": 20, "metrics": {"loss": 1.13, "eval_loss": 0.74, "grad_norm": 1.8}})
    c_bundle = rec.build_bundle(
        run_dir=c_dir,
        node_id="n0002",
        parent_node_id="n0001",
        experiment_name="child-mix",
        dynamics_gpu_seconds=18.5,
    )
    c_bundle.probes = [
        ProbeRecord(index=0, id="p0", domain="math", loss=0.72),  # regressed from 0.35!
        ProbeRecord(index=1, id="p1", domain="code", loss=0.40),  # improved from 0.90!
    ]
    c_bundle.probe_grads = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    save_bundle(c_bundle, c_dir / "dynamics")
    (c_dir / "report.json").write_text(
        json.dumps({"id": "n0002", "status": "completed", "stages": {"eval": {"score": 40.5}}}),
        encoding="utf-8",
    )

    tree = {
        "root": "n0000",
        "nodes": [
            {"id": "n0000", "parent": None, "status": "completed", "experiment_name": "root"},
            {
                "id": "n0001",
                "parent": "n0000",
                "round": 1,
                "status": "completed",
                "experiment_name": "parent-sft",
                "report_path": str(p_dir / "report.json"),
            },
            {
                "id": "n0002",
                "parent": "n0001",
                "round": 2,
                "status": "completed",
                "experiment_name": "child-mix",
                "report_path": str(c_dir / "report.json"),
            },
        ],
    }
    (proj / "tree.json").write_text(json.dumps(tree), encoding="utf-8")
    return proj


def test_sparse_jl_tables_match_project_and_adam_normalize() -> None:
    vec = np.random.default_rng(123).normal(size=500)
    expected = gradient.project(vec, dim=64, seed=42)
    idx, signs = gradient.sparse_jl_tables(vec.size, dim=64, seed=42)
    actual = np.zeros(64, dtype=np.float64)
    np.add.at(actual, idx, vec * signs.astype(np.float64))
    assert np.allclose(actual, expected, rtol=1e-5, atol=1e-5)

    g = np.array([4.0, -9.0], dtype=np.float64)
    v = np.array([4.0, 9.0], dtype=np.float64)
    normed = gradient.adam_normalize(g, v, eps=0.0)
    assert np.allclose(normed, np.array([2.0, -3.0]))

    seg = gradient.token_position_losses([3.0, 3.0, 1.0, 1.0, 0.2, 0.2], prefix_tokens=2, tail_tokens=2)
    assert seg["loss_prefix"] == pytest.approx(3.0)
    assert seg["loss_body"] == pytest.approx(1.0)
    assert seg["loss_tail"] == pytest.approx(0.2)


def test_preference_interaction_spec_and_collect(tmp_path: Path) -> None:
    ds = tmp_path / "pref.jsonl"
    ds.write_text(
        '{"instruction":"q1","chosen":"good","rejected":"bad"}\n'
        '{"instruction":"q2","chosen":"ok","rejected":"no"}\n',
        encoding="utf-8",
    )
    spec = mj.ModelJobSpec.model_validate(
        {
            "name": "dpo_probe",
            "model": "/models/qwen",
            "dataset": {"path": str(ds), "format": "alpaca"},
            "interaction": {"kind": "preference", "beta": 0.1},
        }
    )
    assert isinstance(spec.interaction, mj.PreferenceInteraction)
    assert mj.validate(spec) == []

    run_dir = tmp_path / "pref_job"
    run_dir.mkdir()
    (run_dir / "modeljob.json").write_text(json.dumps(spec.model_dump()), encoding="utf-8")
    (run_dir / "scores.jsonl").write_text(
        '{"index":0,"key":"metadata.dynamics.dpo_weight","score":0.45,"margin":0.2}\n'
        '{"index":1,"key":"metadata.dynamics.dpo_weight","score":0.05,"margin":3.0}\n',
        encoding="utf-8",
    )
    res = mj.collect(str(run_dir))
    assert res.status.value == "COMPLETED"
    assert res.metrics["score_mean"] == pytest.approx(0.25)
    assert res.metrics["margin_mean"] == pytest.approx(1.6)


def test_all_six_leader_dynamics_cli_tools(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    proj = _make_sample_project(tmp_path)

    # 1. curve
    assert dynamics_main(["curve", "n0002", "--project", str(proj), "--json"]) == 0
    curve = json.loads(capsys.readouterr().out)
    assert curve["regime"] == "overfitted_past_turning_point"
    assert curve["turning_point"]["step"] == 10

    # 2. sources (including KxK pairwise gradient conflict matrix)
    assert dynamics_main(["sources", "n0002", "--project", str(proj), "--json"]) == 0
    sources = json.loads(capsys.readouterr().out)
    assert any(
        set(c["pair"]) == {"math_src", "noisy_chat"} and c["cosine"] < -0.5
        for c in sources["conflicting_pairs"]
    )

    # 3. token-pos
    assert dynamics_main(["token-pos", "n0002", "--project", str(proj), "--json"]) == 0
    tpos = json.loads(capsys.readouterr().out)
    noisy_grp = next(g for g in tpos["by_group"] if g["group"] == "noisy_chat")
    assert noisy_grp["bottleneck"] == "prefix_format_bottleneck"

    # 4. signal & plasticity health
    assert dynamics_main(["signal", "n0002", "--project", str(proj), "--json"]) == 0
    sig = json.loads(capsys.readouterr().out)
    assert sig["branch_health"]["status"] in {"overfitted", "rigid_low_entropy"}
    assert "branch_from_earlier_parent" in sig["branch_health"]["parent_selection_advice"]

    # 5. samples (raw text inspection)
    assert (
        dynamics_main(
            ["samples", "n0002", "--project", str(proj), "--filter", "hardest", "-n", "1", "--json"]
        )
        == 0
    )
    smp = json.loads(capsys.readouterr().out)
    assert smp["samples"][0]["source"] == "noisy_chat"
    assert "unclosed <think>" in smp["samples"][0]["text"]["response"]

    # 6. trace (parent-vs-child diff + blame + candidate prescription)
    good_cand = tmp_path / "good_math_cand.npy"
    bad_cand = tmp_path / "bad_cand.npy"
    np.save(good_cand, np.array([[0.95, 0.05, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]], dtype=np.float32))
    np.save(bad_cand, np.array([[-0.8, -0.5, 0.0, 0.0], [-0.7, -0.6, 0.0, 0.0]], dtype=np.float32))

    assert (
        top_cli.main(
            [
                "dynamics",
                "trace",
                "n0002",
                "--project",
                str(proj),
                "--candidate",
                f"clean_math={good_cand}",
                "--candidate",
                f"toxic_pool={bad_cand}",
                "--json",
            ]
        )
        == 0
    )
    trc = json.loads(capsys.readouterr().out)
    assert trc["target_domain"] == "math"
    assert trc["domain_diff"][0]["domain"] == "math"
    assert trc["domain_diff"][0]["verdict"] == "forgotten_regressed"
    assert trc["blame_sources"][0]["source"] == "noisy_chat"
    assert trc["prescribed_candidates"][0]["candidate_source"] == "clean_math"


def test_differential_builder_and_log_harvesters(tmp_path: Path) -> None:
    # Differential builder (Curation-Bench gray-box mode)
    ds_path = tmp_path / "curated.jsonl"
    ds_path.write_text(
        '{"instruction":"vqa1","output":"yes","source":"vqav2"}\n'
        '{"instruction":"ocr1","output":"42","source":"ocr_pool"}\n',
        encoding="utf-8",
    )
    ref_s = tmp_path / "ref_scores.jsonl"
    ref_s.write_text(
        '{"index":0,"key":"loss","loss":1.2,"loss_prefix":1.1,"loss_body":1.2,"loss_tail":1.3}\n'
        '{"index":1,"key":"loss","loss":1.5,"loss_prefix":1.4,"loss_body":1.5,"loss_tail":1.6}\n',
        encoding="utf-8",
    )
    tr_s = tmp_path / "tr_scores.jsonl"
    tr_s.write_text(
        '{"index":0,"key":"loss","loss":0.4,"loss_prefix":0.3,"loss_body":0.4,"loss_tail":0.5}\n'
        '{"index":1,"key":"loss","loss":1.6,"loss_prefix":1.5,"loss_body":1.6,"loss_tail":1.7}\n',
        encoding="utf-8",
    )
    grad_dir = tmp_path / "grads"
    grad_dir.mkdir()
    np.save(grad_dir / "features.npy", np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32))
    out_dyn = build_differential_dynamics(
        out_dir=tmp_path / "node_curation",
        trained_loss_scores=tr_s,
        ref_loss_scores=ref_s,
        trained_grad_dir=grad_dir,
        dataset_path=str(ds_path),
        node_id="n0003",
        dynamics_gpu_seconds=12.0,
    )
    bundle = resolve_bundle(out_dyn)
    assert bundle.meta.capture_mode == "differential"
    assert bundle.samples[0].delta_loss == pytest.approx(-0.8)
    assert bundle.samples[1].regressed_in_run is False  # +0.1 < 0.25 tol

    # Verl full trajectory harvester (not just lines[-1]!)
    verl_run = tmp_path / "verl_run"
    (verl_run / "verl").mkdir(parents=True)
    (verl_run / "verl" / "metrics.jsonl").write_text(
        '{"global_step":1,"reward":0.2,"reward_std":0.4,"kl":0.01}\n'
        '{"global_step":2,"reward":0.6,"reward_std":0.3,"kl":0.02}\n'
        '{"global_step":3,"reward":0.4,"reward_std":0.0,"kl":0.30}\n',
        encoding="utf-8",
    )
    v_dyn = collect_verl_dynamics(verl_run)
    assert v_dyn is not None
    vb = resolve_bundle(v_dyn)
    assert len(vb.steps) == 3
    assert vb.meta.turning_point_step == 2
    assert vb.steps[-1].rl_zero_var_ratio == pytest.approx(1.0)

    # LLaMA-Factory log_history harvester + online op resolution
    lf_run = tmp_path / "lf_run"
    (lf_run / "adapter").mkdir(parents=True)
    (lf_run / "adapter" / "trainer_state.json").write_text(
        json.dumps(
            {
                "log_history": [
                    {"step": 5, "loss": 1.4, "rewards/margins": 0.2},
                    {"step": 10, "loss": 0.8, "rewards/margins": 2.9},
                ]
            }
        ),
        encoding="utf-8",
    )
    lf_dyn = collect_llamafactory_dynamics(lf_run)
    assert lf_dyn is not None
    assert len(resolve_bundle(lf_dyn).steps) == 2

    hooks = resolve_online_ops([{"op": "dynamics_recorder", "params": {"method": "dpo"}}])
    assert len(hooks) == 1 and hooks[0].name == "dynamics_recorder"

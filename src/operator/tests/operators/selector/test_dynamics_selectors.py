"""Unit tests for DynamicsAttributionSelector and DynamicsWindowSelector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dataos_operator import Dataset, catalog, usage
from dataos_operator.operators.selector import (
    DynamicsAttributionSelector,
    DynamicsWindowSelector,
)
from dataos_operator.view import DatasetView


def test_dynamics_selectors_registered_in_record_and_indexed_catalogs() -> None:
    all_names = {row["name"] for row in catalog(fmt="dict")}
    indexed_names = {row["name"] for row in catalog(dataset_backend="indexed", fmt="dict")}
    expected = {"dynamics_attribution_selector", "dynamics_window_selector"}
    assert expected <= all_names
    assert expected <= indexed_names
    assert "DynamicsAttributionSelector" in usage("dynamics_attribution_selector")


def test_three_term_attribution_selector_ablation_and_dataset_view(tmp_path: Path) -> None:
    # Candidate 0: aligns with failure (+0.9), ALSO strongly opposes anchor (-0.85) -> toxic!
    # Candidate 1: aligns with failure (+0.82), orthogonal to anchor (0.0), cluster A
    # Candidate 2: duplicate of Candidate 1 (+0.81), cluster A
    # Candidate 3: aligns with failure (+0.74), orthogonal to anchor (0.0), cluster B (diverse!)
    feats = np.array(
        [
            [0.90, -0.85, 0.0],
            [0.82, 0.00, 1.0],
            [0.81, 0.00, 0.99],
            [0.74, 0.00, -1.0],
        ],
        dtype=np.float32,
    )
    cand_path = tmp_path / "cand.npy"
    np.save(cand_path, feats)
    fail_proto = [[1.0, 0.0, 0.0]]
    anchor_proto = [[0.0, 1.0, 0.0]]

    rows = [{"id": f"r{i}", "text": f"sample-{i}"} for i in range(4)]
    ds = Dataset.from_records(rows)

    # 1. Pure term ① (forgetting_lambda=0, coverage_gamma=0) greedily picks toxic row 0 + row 1!
    only_term1 = DynamicsAttributionSelector(
        sample_size=2,
        candidate_features_path=str(cand_path),
        failure_prototypes=fail_proto,
        anchor_prototypes=anchor_proto,
        forgetting_lambda=0.0,
        coverage_gamma=0.0,
    ).run(ds)
    assert [r["id"] for r in only_term1] == ["r0", "r1"]

    # 2. Terms ① + ② (forgetting_lambda=1.0, coverage_gamma=0) blocks toxic r0, picks [r1, r2]!
    terms_1_2 = DynamicsAttributionSelector(
        sample_size=2,
        candidate_features_path=str(cand_path),
        failure_prototypes=fail_proto,
        anchor_prototypes=anchor_proto,
        forgetting_lambda=1.0,
        coverage_gamma=0.0,
    ).run(ds)
    assert [r["id"] for r in terms_1_2] == ["r1", "r2"]

    # 3. Full three-term ① + ② + ③ (coverage_gamma=0.5) blocks r0 AND diversifies [r1, r3]!
    full_3term = DynamicsAttributionSelector(
        sample_size=2,
        candidate_features_path=str(cand_path),
        failure_prototypes=fail_proto,
        anchor_prototypes=anchor_proto,
        forgetting_lambda=1.0,
        coverage_gamma=0.5,
    ).run(ds)
    assert {r["id"] for r in full_3term} == {"r1", "r3"}

    # 4. DatasetView index-preserving mode (Curation-Bench Arrow path)
    view = DatasetView(rows, indices=[1, 2, 3])
    selected_view = DynamicsAttributionSelector(
        sample_size=2,
        candidate_features_path=str(cand_path),
        failure_prototypes=fail_proto,
        anchor_prototypes=anchor_proto,
        forgetting_lambda=1.0,
        coverage_gamma=0.5,
    ).select([view])
    assert isinstance(selected_view, DatasetView)
    assert list(selected_view.source_indices) == [1, 3]


def test_dynamics_window_selector_filters_dead_and_noisy_rows(tmp_path: Path) -> None:
    scores_file = tmp_path / "scores.jsonl"
    scores_file.write_text(
        '{"index":0,"score":0.02}\n'   # dead / saturated
        '{"index":1,"score":0.45}\n'   # active sweet-spot (math)
        '{"index":2,"score":0.52}\n'   # active sweet-spot (code)
        '{"index":3,"score":0.99}\n',  # noisy / flipped
        encoding="utf-8",
    )
    rows = [
        {"id": "d0", "domain": "math"},
        {"id": "d1", "domain": "math"},
        {"id": "d2", "domain": "code"},
        {"id": "d3", "domain": "code"},
    ]
    view = DatasetView(rows).with_columns({"domain": [r["domain"] for r in rows]})
    sel = DynamicsWindowSelector(
        sample_size=2,
        scores_jsonl_path=str(scores_file),
        min_signal=0.15,
        max_signal=0.85,
        strata_keys=["domain"],
    ).select([view])
    assert isinstance(sel, DatasetView)
    assert list(sel.source_indices) == [1, 2]

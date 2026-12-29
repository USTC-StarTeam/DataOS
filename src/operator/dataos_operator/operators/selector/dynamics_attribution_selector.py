"""Three-term training-dynamics attribution selector (repair - forgetting + coverage)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dataos_operator.core import Record, SelectorOperator
from dataos_operator.core.contracts import get_field
from dataos_operator.core.selection import numeric, stable_fraction
from dataos_operator.scoring import compute_gradient_features, resolve_model_path
from dataos_operator.view import DatasetView


def _normalize_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = norms.ravel() > 1e-12
    out = np.zeros_like(arr, dtype=np.float32)
    out[valid] = arr[valid] / norms[valid]
    return out, valid


def _load_feature_matrix(
    path_or_array: str | Path | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    if isinstance(path_or_array, str | Path):
        p = Path(path_or_array)
        if p.is_dir():
            for candidate in ("features.npy", "target_features.npy"):
                if (p / candidate).is_file():
                    p = p / candidate
                    break
        return np.asarray(np.load(p), dtype=np.float32)
    return np.asarray(path_or_array, dtype=np.float32)


class DynamicsAttributionSelector(SelectorOperator):
    """Select samples maximizing failure repair minus anchor forgetting plus coverage.

    Implementation: score candidates via the three-term training-dynamics utility
    ``U(x|S) = sum_c w_c cos(g_x, g_c) - forgetting_lambda * sum_a max(0, -cos(g_x, g_a))
    + coverage_gamma * facility_location_gain(x|S)``. Accepts ``modeljob`` ``features.npy``
    matrices directly (aligned either by current position or ``DatasetView.source_indices``)
    or pre-populated ``fail_align_key`` / ``anchor_conflict_key`` columns. Setting
    ``forgetting_lambda=0, coverage_gamma=0`` reduces to pure LESS top-k; ``coverage_gamma>0``
    runs vectorized lazy-greedy facility-location maximization over a bounded shortlist.
    Supports both record ``Dataset`` and index-preserving ``DatasetView``.
    Dependency: numpy (core).
    """

    dataset_backends = ("record", "indexed")

    def __init__(
        self,
        sample_size: int,
        *,
        candidate_features_path: str | None = None,
        failure_features_path: str | None = None,
        anchor_features_path: str | None = None,
        diversity_features_path: str | None = None,
        failure_prototypes: Sequence[Sequence[float]] | None = None,
        failure_weights: Sequence[float] | None = None,
        anchor_prototypes: Sequence[Sequence[float]] | None = None,
        failure_data: Any = None,
        anchor_data: Any = None,
        model_path: str | None = None,
        projection_dim: int = 512,
        projection_seed: int = 42,
        lora_r: int = 8,
        max_length: int = 1024,
        fail_align_key: str = "metadata.dynamics.fail_align",
        anchor_conflict_key: str = "metadata.dynamics.anchor_conflict",
        forgetting_lambda: float = 0.5,
        coverage_gamma: float = 0.25,
        shortlist_multiplier: int = 4,
        index_by_source: bool = True,
        batch_size: int = 8192,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            sample_size=sample_size,
            candidate_features_path=candidate_features_path,
            failure_features_path=failure_features_path,
            anchor_features_path=anchor_features_path,
            diversity_features_path=diversity_features_path,
            failure_prototypes=failure_prototypes,
            failure_weights=failure_weights,
            anchor_prototypes=anchor_prototypes,
            failure_data=failure_data,
            anchor_data=anchor_data,
            model_path=model_path,
            projection_dim=projection_dim,
            projection_seed=projection_seed,
            lora_r=lora_r,
            max_length=max_length,
            fail_align_key=fail_align_key,
            anchor_conflict_key=anchor_conflict_key,
            forgetting_lambda=forgetting_lambda,
            coverage_gamma=coverage_gamma,
            shortlist_multiplier=shortlist_multiplier,
            index_by_source=index_by_source,
            batch_size=batch_size,
            seed=seed,
            **kwargs,
        )
        if sample_size <= 0:
            raise ValueError("sample_size must be greater than zero")
        if forgetting_lambda < 0:
            raise ValueError("forgetting_lambda must be non-negative")
        if coverage_gamma < 0:
            raise ValueError("coverage_gamma must be non-negative")
        if shortlist_multiplier < 1:
            raise ValueError("shortlist_multiplier must be >= 1")
        if batch_size <= 0 or projection_dim <= 0 or lora_r <= 0 or max_length <= 0:
            raise ValueError("batch_size, projection_dim, lora_r, and max_length must be > 0")

        self.sample_size = sample_size
        self.candidate_features_path = candidate_features_path
        self.failure_features_path = failure_features_path
        self.anchor_features_path = anchor_features_path
        self.diversity_features_path = diversity_features_path
        self.failure_prototypes = failure_prototypes
        self.failure_weights = failure_weights
        self.anchor_prototypes = anchor_prototypes
        self.failure_data = failure_data
        self.anchor_data = anchor_data
        self.model_path = model_path
        self.projection_dim = projection_dim
        self.projection_seed = projection_seed
        self.lora_r = lora_r
        self.max_length = max_length
        self.fail_align_key = fail_align_key
        self.anchor_conflict_key = anchor_conflict_key
        self.forgetting_lambda = forgetting_lambda
        self.coverage_gamma = coverage_gamma
        self.shortlist_multiplier = shortlist_multiplier
        self.index_by_source = index_by_source
        self.batch_size = batch_size
        self.seed = seed

    def select(self, data: Sequence[Any]) -> Any:
        if len(data) == 1 and isinstance(data[0], DatasetView):
            view = data[0]
            positions = self._select_positions_for_view(view)
            return view.select_positions(positions)

        records = [record for dataset in data for record in dataset]
        if not records:
            return []
        positions = self._select_positions_for_records(records)
        return [records[pos] for pos in positions]

    def _resolve_candidate_matrix(
        self, n_rows: int, source_indices: Sequence[int] | None = None
    ) -> np.ndarray | None:
        if not self.candidate_features_path:
            return None
        raw = _load_feature_matrix(self.candidate_features_path)
        if raw.shape[0] == n_rows and (
            not self.index_by_source
            or source_indices is None
            or list(source_indices) == list(range(n_rows))
        ):
            return raw
        if source_indices is not None and self.index_by_source:
            idx_arr = np.asarray(source_indices, dtype=np.int64)
            if idx_arr.size > 0 and int(idx_arr.max()) < raw.shape[0]:
                return raw[idx_arr]
        if raw.shape[0] == n_rows:
            return raw
        raise ValueError(
            f"candidate_features_path has {raw.shape[0]} rows, incompatible with {n_rows} items"
        )

    def _resolve_diversity_matrix(
        self,
        n_rows: int,
        cand_unit: np.ndarray | None,
        source_indices: Sequence[int] | None = None,
    ) -> np.ndarray | None:
        if self.diversity_features_path:
            raw = _load_feature_matrix(self.diversity_features_path)
            if source_indices is not None and self.index_by_source and raw.shape[0] != n_rows:
                raw = raw[np.asarray(source_indices, dtype=np.int64)]
            unit, _ = _normalize_rows(raw)
            return unit
        return cand_unit

    def _load_prototypes(
        self,
        path: str | None,
        inline: Sequence[Sequence[float]] | None,
    ) -> np.ndarray | None:
        if inline is not None:
            unit, valid = _normalize_rows(np.asarray(inline, dtype=np.float32))
            return unit[valid] if np.any(valid) else None
        if path:
            unit, valid = _normalize_rows(_load_feature_matrix(path))
            return unit[valid] if np.any(valid) else None
        return None

    def _base_utilities_from_features(
        self,
        cand_mat: np.ndarray,
        *,
        auto_fail: np.ndarray | None = None,
        auto_anchor: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cand_unit, cand_valid = _normalize_rows(cand_mat)
        n = cand_unit.shape[0]

        fail_protos = self._load_prototypes(self.failure_features_path, self.failure_prototypes)
        if fail_protos is None and auto_fail is not None and len(auto_fail) > 0:
            unit, valid = _normalize_rows(auto_fail)
            fail_protos = unit[valid] if np.any(valid) else None
        if fail_protos is not None and len(fail_protos) > 0:
            if self.failure_weights is not None:
                w = np.asarray(self.failure_weights, dtype=np.float32)
                if w.size != len(fail_protos):
                    raise ValueError("failure_weights length must match failure_prototypes")
                w_sum = float(np.sum(np.abs(w)))
                w = (w / w_sum) if w_sum > 0 else np.ones(len(fail_protos), dtype=np.float32)
            else:
                w = np.full(len(fail_protos), 1.0 / len(fail_protos), dtype=np.float32)
            weighted_fail_dir = (w[:, None] * fail_protos).sum(axis=0)
            term_repair = cand_unit @ weighted_fail_dir.astype(np.float32)
        else:
            term_repair = np.linalg.norm(cand_mat, axis=1).astype(np.float32)

        term_forget = np.zeros(n, dtype=np.float32)
        if self.forgetting_lambda > 0:
            anc_protos = self._load_prototypes(self.anchor_features_path, self.anchor_prototypes)
            if anc_protos is None and auto_anchor is not None and len(auto_anchor) > 0:
                unit, valid = _normalize_rows(auto_anchor)
                anc_protos = unit[valid] if np.any(valid) else None
            if anc_protos is not None and len(anc_protos) > 0:
                # Penalize negative cosine against each anchor prototype: max(0, -cos(g_x, g_a)).
                sims = cand_unit @ anc_protos.T  # [N, A]
                neg_conflicts = np.maximum(0.0, -sims)
                term_forget = neg_conflicts.mean(axis=1).astype(np.float32)

        base_u = term_repair - float(self.forgetting_lambda) * term_forget
        base_u[~cand_valid] = -1e9
        return base_u, cand_unit

    def _auto_project(
        self, candidates: Any
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        resolved_model = resolve_model_path(self.model_path)
        if not resolved_model:
            return None
        groups = [candidates]
        has_fail = self.failure_data is not None
        has_anc = self.anchor_data is not None
        if has_fail:
            groups.append(self.failure_data)
        if has_anc:
            groups.append(self.anchor_data)
        mats = compute_gradient_features(
            groups,
            model_path=resolved_model,
            projection_dim=self.projection_dim,
            projection_seed=self.projection_seed,
            lora_r=self.lora_r,
            max_length=self.max_length,
        )
        idx = 1
        fail_mat = None
        anc_mat = None
        if has_fail:
            fail_mat = mats[idx]
            idx += 1
        if has_anc:
            anc_mat = mats[idx]
        return mats[0], fail_mat, anc_mat

    def _select_from_utilities(
        self,
        base_u: np.ndarray,
        div_unit: np.ndarray | None,
    ) -> list[int]:
        n = int(base_u.size)
        k = min(self.sample_size, n)
        if k <= 0:
            return []

        ties = np.asarray(
            [stable_fraction(self.seed, i) * 1e-7 for i in range(n)], dtype=np.float64
        )
        perturbed = base_u.astype(np.float64) + ties

        if self.coverage_gamma <= 0.0 or div_unit is None or k == n:
            top = np.argsort(-perturbed)[:k]
            return [int(i) for i in top]

        # Bound facility-location greedy selection to top shortlist for sub-second speed.
        shortlist_n = min(n, max(k, k * self.shortlist_multiplier))
        pool_idx = np.argsort(-perturbed)[:shortlist_n]
        pool_u = perturbed[pool_idx].astype(np.float32)
        pool_feats = div_unit[pool_idx]  # [M, D], unit-normalized

        # Representative targets for facility location: up to 256 deterministic landmarks.
        n_landmarks = min(shortlist_n, 256)
        landmark_step = max(1, shortlist_n // n_landmarks)
        landmarks = pool_feats[::landmark_step][:n_landmarks]  # [L, D]
        sim_to_landmarks = np.maximum(0.0, pool_feats @ landmarks.T)  # [M, L]

        max_cov = np.zeros(landmarks.shape[0], dtype=np.float32)
        chosen_mask = np.zeros(shortlist_n, dtype=bool)
        selected_local: list[int] = []
        gamma = float(self.coverage_gamma)

        for _ in range(k):
            # Marginal facility-location gain: mean_l max(0, sim(i, l) - max_cov[l])
            gains = np.maximum(0.0, sim_to_landmarks - max_cov[None, :]).mean(axis=1)
            total_gain = pool_u + gamma * gains
            total_gain[chosen_mask] = -1e12
            best_local = int(np.argmax(total_gain))
            chosen_mask[best_local] = True
            selected_local.append(best_local)
            max_cov = np.maximum(max_cov, sim_to_landmarks[best_local])

        return [int(pool_idx[loc]) for loc in selected_local]

    def _select_positions_for_view(self, view: DatasetView) -> list[int]:
        n = len(view)
        if n == 0:
            return []
        cand_mat = self._resolve_candidate_matrix(n, view.source_indices)
        if cand_mat is not None:
            base_u, cand_unit = self._base_utilities_from_features(cand_mat)
            div_unit = self._resolve_diversity_matrix(n, cand_unit, view.source_indices)
            return sorted(self._select_from_utilities(base_u, div_unit))

        has_precomputed = (
            self.fail_align_key in view.derived_columns
            or get_field(view[0], self.fail_align_key, None) is not None
        )
        if not has_precomputed:
            auto = self._auto_project(view)
            if auto is not None:
                c_mat, f_mat, a_mat = auto
                base_u, cand_unit = self._base_utilities_from_features(
                    c_mat, auto_fail=f_mat, auto_anchor=a_mat
                )
                div_unit = self._resolve_diversity_matrix(n, cand_unit, view.source_indices)
                return sorted(self._select_from_utilities(base_u, div_unit))

        cols = [self.fail_align_key]
        has_conflict = self.anchor_conflict_key in view.derived_columns
        if has_conflict:
            cols.append(self.anchor_conflict_key)
        base_u = np.zeros(n, dtype=np.float32)
        for batch in view.iter_batches(cols, batch_size=self.batch_size):
            for offset, pos in enumerate(batch.positions):
                align_val = numeric(batch[self.fail_align_key][offset], self.fail_align_key)
                raw_c = batch[self.anchor_conflict_key][offset] if has_conflict else None
                conf_val = (
                    max(0.0, numeric(raw_c, self.anchor_conflict_key))
                    if raw_c is not None
                    else 0.0
                )
                base_u[pos] = float(align_val - self.forgetting_lambda * conf_val)
        div_unit = self._resolve_diversity_matrix(n, None, view.source_indices)
        return sorted(self._select_from_utilities(base_u, div_unit))

    def _select_positions_for_records(self, records: Sequence[Record]) -> list[int]:
        n = len(records)
        cand_mat = self._resolve_candidate_matrix(n, None)
        if cand_mat is not None:
            base_u, cand_unit = self._base_utilities_from_features(cand_mat)
            div_unit = self._resolve_diversity_matrix(n, cand_unit, None)
            return self._select_from_utilities(base_u, div_unit)

        if any(get_field(rec, self.fail_align_key, None) is None for rec in records):
            auto = self._auto_project(records)
            if auto is not None:
                c_mat, f_mat, a_mat = auto
                base_u, cand_unit = self._base_utilities_from_features(
                    c_mat, auto_fail=f_mat, auto_anchor=a_mat
                )
                div_unit = self._resolve_diversity_matrix(n, cand_unit, None)
                return self._select_from_utilities(base_u, div_unit)

        base_u = np.zeros(n, dtype=np.float32)
        for pos, rec in enumerate(records):
            raw_align = self.require_field(rec, self.fail_align_key)
            align_val = numeric(raw_align, self.fail_align_key)
            raw_conf = get_field(rec, self.anchor_conflict_key, 0.0)
            conf_val = (
                max(0.0, numeric(raw_conf, self.anchor_conflict_key))
                if raw_conf is not None
                else 0.0
            )
            base_u[pos] = float(align_val - self.forgetting_lambda * conf_val)
        div_unit = self._resolve_diversity_matrix(n, None, None)
        return self._select_from_utilities(base_u, div_unit)

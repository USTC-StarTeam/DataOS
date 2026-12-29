"""LESS selector based on gradient similarity to evaluation data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from dataos_operator import Dataset
from dataos_operator.core import Record, SelectorOperator
from dataos_operator.core.contracts import get_field, is_dataset
from dataos_operator.runtime import OperatorState, PolicyAction, RuntimeContext
from dataos_operator.scoring import compute_gradient_features, resolve_model_path
from dataos_operator.view import DatasetView


class LessSelector(SelectorOperator):
    """Approximate LESS by matching train-sample gradients to evaluation gradients.

    Implementation: score every candidate by the cosine similarity between its random-projected
    LoRA gradient (dim ``projection_dim``, seed ``projection_seed``) and the normalized mean
    gradient over ``eval_datasets``, then pick the top ``sample_size``. In offline ``.run()``
    mode, uses precomputed ``score_key`` when present, or automatically computes projected LoRA
    gradients on GPU against ``model_path`` / ``DATAOS_PARENT_MODEL`` with exact 0..N-1 row
    alignment on both ``Dataset`` and ``DatasetView``.
    Dependency: model-in-the-loop operator; loads HF causal LM + temporary LoRA (peft/torch) when
    auto-scoring, or ranks pure-rule when ``score_key`` is already populated.
    """

    dataset_backends = ("record", "indexed")

    def __init__(
        self,
        eval_datasets: Any = None,
        *,
        sample_size: int,
        score_key: str = "metadata.less.score",
        model_path: str | None = None,
        projection_dim: int | None = 512,
        projection_seed: int = 42,
        lora_r: int = 8,
        max_length: int = 1024,
        eval_sample_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            eval_datasets=eval_datasets,
            sample_size=sample_size,
            score_key=score_key,
            model_path=model_path,
            projection_dim=projection_dim,
            projection_seed=projection_seed,
            lora_r=lora_r,
            max_length=max_length,
            eval_sample_size=eval_sample_size,
            **kwargs,
        )
        if sample_size <= 0:
            raise ValueError("sample_size must be greater than zero")

        self.eval_datasets = _normalize_datasets(eval_datasets)
        self.sample_size = sample_size
        self.score_key = score_key
        self.model_path = model_path
        self.projection_dim = projection_dim
        self.projection_seed = projection_seed
        self.lora_r = lora_r
        self.max_length = max_length
        self.eval_sample_size = eval_sample_size

    def _auto_gradient_scores(self, candidates: Any) -> list[float]:
        resolved_model = resolve_model_path(self.model_path)
        if not resolved_model:
            raise KeyError(
                f"Required field is missing: {self.score_key} "
                "(or pass model_path / set DATAOS_PARENT_MODEL for automatic LESS scoring)"
            )
        dim = int(self.projection_dim or 512)
        eval_records = [rec for ds in self.eval_datasets for rec in ds]
        if self.eval_sample_size is not None:
            eval_records = eval_records[: self.eval_sample_size]
        groups = [candidates] + ([eval_records] if eval_records else [])
        mats = compute_gradient_features(
            groups,
            model_path=resolved_model,
            projection_dim=dim,
            projection_seed=self.projection_seed,
            lora_r=self.lora_r,
            max_length=self.max_length,
        )
        cand_mat = mats[0]
        norms = np.linalg.norm(cand_mat, axis=1)
        if len(mats) > 1 and len(mats[1]) > 0:
            t_mat = mats[1]
            t_norms = np.linalg.norm(t_mat, axis=1, keepdims=True)
            t_valid = t_norms.ravel() > 1e-12
            if np.any(t_valid):
                t_dir = (t_mat[t_valid] / t_norms[t_valid]).mean(axis=0)
                d_norm = float(np.linalg.norm(t_dir))
                if d_norm > 1e-12:
                    t_dir = t_dir / d_norm
                return [
                    float(np.dot(cand_mat[i] / norms[i], t_dir)) if norms[i] > 1e-12 else 0.0
                    for i in range(len(cand_mat))
                ]
        return [float(v) for v in norms]

    def select(self, data: Sequence[Any]) -> Any:
        if len(data) == 1 and isinstance(data[0], DatasetView):
            view = data[0]
            if len(view) == 0:
                return view
            if self.score_key in view.derived_columns:
                scores = [
                    float(v) if v is not None else -1e9
                    for v in view.derived_columns[self.score_key]
                ]
            elif get_field(view[0], self.score_key, None) is not None:
                scores = [
                    float(self.require_field(view[i], self.score_key)) for i in range(len(view))
                ]
            else:
                scores = self._auto_gradient_scores(view)
            top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
                : self.sample_size
            ]
            return view.select_positions(sorted(top))

        records = [record for dataset in data for record in dataset]
        if not records:
            return []
        if all(get_field(rec, self.score_key, None) is not None for rec in records):
            ranked = sorted(
                ((float(self.require_field(record, self.score_key)), record) for record in records),
                key=lambda item: item[0],
                reverse=True,
            )
            return [record for _, record in ranked[: self.sample_size]]
        scores = self._auto_gradient_scores(records)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.sample_size]
        return [records[i] for i in top]

    def prepare(
        self,
        *,
        datasets: Mapping[str, Dataset] | None,
        state: OperatorState,
        context: RuntimeContext,
    ) -> tuple[OperatorState, PolicyAction | None]:
        del datasets
        backend = context.metadata.get("backend")
        if backend is None:
            return state, None
        state.data["eval_gradient"] = self._evaluation_gradient(backend)
        return state, None

    def on_update_boundary(
        self,
        *,
        state: OperatorState,
        context: RuntimeContext,
        **kwargs: Any,
    ) -> PolicyAction | None:
        del context
        candidates = kwargs.get("candidates")
        backend = kwargs.get("backend")
        if candidates is None or backend is None:
            return None
        eval_gradient = state.data.get("eval_gradient")
        if eval_gradient is None:
            eval_gradient = self._evaluation_gradient(backend)
            state.data["eval_gradient"] = eval_gradient
        scores = self.score_records(candidates, backend, eval_gradient=eval_gradient)
        state.data["scores"] = scores
        selected = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )[: self.sample_size]
        return PolicyAction(
            selected_indices=selected,
            metadata={"selector": self.name, "scores": scores},
        )

    def score_records(
        self,
        records: Sequence[Record],
        backend: Any,
        *,
        eval_gradient: Sequence[float] | None = None,
    ) -> list[float]:
        eval_gradient_array = np.asarray(
            eval_gradient if eval_gradient is not None else self._evaluation_gradient(backend),
            dtype=np.float32,
        )
        eval_norm = np.linalg.norm(eval_gradient_array)
        if eval_norm == 0.0:
            raise ValueError("Evaluation gradient norm must be positive")
        eval_gradient_array = eval_gradient_array / eval_norm

        scores: list[float] = []
        for record in records:
            gradient = np.asarray(
                backend.gradient_vector(
                    record,
                    projection_dim=self.projection_dim,
                    projection_seed=self.projection_seed,
                ),
                dtype=np.float32,
            )
            gradient_norm = np.linalg.norm(gradient)
            if gradient_norm == 0.0:
                scores.append(0.0)
                continue
            scores.append(float(np.dot(gradient / gradient_norm, eval_gradient_array)))
        return scores

    def _evaluation_gradient(self, backend: Any) -> list[float]:
        eval_records = [record for dataset in self.eval_datasets for record in dataset]
        if self.eval_sample_size is not None:
            eval_records = eval_records[: self.eval_sample_size]
        return list(
            backend.mean_gradient(
                eval_records,
                projection_dim=self.projection_dim,
                projection_seed=self.projection_seed,
            )
        )


def _normalize_datasets(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Dataset | DatasetView) or is_dataset(value):
        return [value]
    return list(value)

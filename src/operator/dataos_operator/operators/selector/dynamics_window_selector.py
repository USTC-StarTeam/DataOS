"""Active training-signal window selector for SFT delta-loss, DPO margin, and RL variance."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dataos_operator.core import SelectorOperator
from dataos_operator.core.contracts import get_field
from dataos_operator.core.selection import (
    allocate_quotas,
    numeric,
    stable_fraction,
    stratum_label,
)
from dataos_operator.scoring import compute_loss_scores, resolve_model_path
from dataos_operator.view import DatasetView


def _load_external_scores(
    path: str | Path, field_override: str | None = None
) -> dict[int, float | None]:
    p = Path(path)
    if p.is_dir():
        for name in ("scores.jsonl", "samples.jsonl"):
            if (p / name).is_file():
                p = p / name
                break
    out: dict[int, float | None] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        idx = int(row["index"])
        val: Any = None
        if field_override and field_override in row:
            val = row[field_override]
        else:
            for key in ("score", "delta_loss", "loss", "margin", "dpo_active_weight"):
                if key in row and row[key] is not None:
                    val = row[key]
                    break
        out[idx] = float(val) if isinstance(val, int | float) else None
    return out


class DynamicsWindowSelector(SelectorOperator):
    """Filter out dead/saturated and unlearnable/noisy samples using training dynamics windows.

    Implementation: keep candidates whose dynamics signal (read from ``signal_key``, an external
    ``scores_jsonl_path``, or auto-scored on GPU against ``model_path`` / ``DATAOS_PARENT_MODEL``
    with exact 0..N-1 position alignment when precomputed scores are absent) lies inside the
    active-gradient sweet spot ``[min_signal, max_signal]``, then rank toward ``target_signal``
    (or highest signal when ``target_signal`` is None) up to ``sample_size``. When ``strata_keys``
    is provided, quotas are preserved proportionally across sources/domains. Supports both
    ``Dataset`` and index-preserving ``DatasetView``.
    Dependency: pure-rule when pre-scored; loads HF causal LM (transformers/torch) only when
    auto-scoring via ``model_path`` / ``DATAOS_PARENT_MODEL``.
    """

    dataset_backends = ("record", "indexed")

    def __init__(
        self,
        *,
        sample_size: int | None = None,
        signal_key: str = "metadata.runtime.loss",
        scores_jsonl_path: str | None = None,
        scores_field: str | None = None,
        model_path: str | None = None,
        score_batch_size: int = 16,
        max_length: int = 1024,
        min_signal: float | None = None,
        max_signal: float | None = None,
        target_signal: float | None = None,
        strata_keys: Sequence[str] = (),
        minimum_per_stratum: int = 0,
        index_by_source: bool = True,
        batch_size: int = 8192,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            sample_size=sample_size,
            signal_key=signal_key,
            scores_jsonl_path=scores_jsonl_path,
            scores_field=scores_field,
            model_path=model_path,
            score_batch_size=score_batch_size,
            max_length=max_length,
            min_signal=min_signal,
            max_signal=max_signal,
            target_signal=target_signal,
            strata_keys=strata_keys,
            minimum_per_stratum=minimum_per_stratum,
            index_by_source=index_by_source,
            batch_size=batch_size,
            seed=seed,
            **kwargs,
        )
        if sample_size is not None and sample_size <= 0:
            raise ValueError("sample_size must be greater than zero when set")
        if min_signal is not None and max_signal is not None and min_signal > max_signal:
            raise ValueError("min_signal cannot exceed max_signal")
        if batch_size <= 0 or score_batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size, score_batch_size, and max_length must be > 0")

        self.sample_size = sample_size
        self.signal_key = signal_key
        self.scores_jsonl_path = scores_jsonl_path
        self.scores_field = scores_field
        self.model_path = model_path
        self.score_batch_size = score_batch_size
        self.max_length = max_length
        self.min_signal = min_signal
        self.max_signal = max_signal
        self.target_signal = target_signal
        self.strata_keys = tuple(strata_keys)
        self.minimum_per_stratum = minimum_per_stratum
        self.index_by_source = index_by_source
        self.batch_size = batch_size
        self.seed = seed

    def select(self, data: Sequence[Any]) -> Any:
        ext_map = (
            _load_external_scores(self.scores_jsonl_path, self.scores_field)
            if self.scores_jsonl_path
            else None
        )
        if len(data) == 1 and isinstance(data[0], DatasetView):
            view = data[0]
            use_source_idx = self.index_by_source
            if ext_map is None and not self._view_has_signal(view):
                resolved_model = resolve_model_path(self.model_path)
                if resolved_model and len(view) > 0:
                    losses, _ = compute_loss_scores(
                        view,
                        model_path=resolved_model,
                        batch_size=self.score_batch_size,
                        max_length=self.max_length,
                    )
                    ext_map = dict(enumerate(losses))
                    use_source_idx = False  # freshly scored in 0..len(view)-1 position order
            positions = self._select_view_positions(view, ext_map, use_source_idx=use_source_idx)
            return view.select_positions(positions)

        records = [record for dataset in data for record in dataset]
        if (
            ext_map is None
            and records
            and all(get_field(rec, self.signal_key, None) is None for rec in records)
        ):
            resolved_model = resolve_model_path(self.model_path)
            if resolved_model:
                losses, _ = compute_loss_scores(
                    records,
                    model_path=resolved_model,
                    batch_size=self.score_batch_size,
                    max_length=self.max_length,
                )
                ext_map = dict(enumerate(losses))
        entries: list[tuple[int, float | None, str]] = []
        for pos, rec in enumerate(records):
            val = (
                ext_map.get(pos)
                if ext_map is not None
                else get_field(rec, self.signal_key, None)
            )
            num_val = numeric(val, self.signal_key) if val is not None else None
            label = stratum_label([get_field(rec, k, None) for k in self.strata_keys])
            entries.append((pos, num_val, label))
        chosen = self._filter_and_rank(entries)
        return [records[pos] for pos in chosen]

    def _view_has_signal(self, view: DatasetView) -> bool:
        if len(view) == 0:
            return False
        if self.signal_key in view.derived_columns:
            return any(v is not None for v in view.derived_columns[self.signal_key])
        return get_field(view[0], self.signal_key, None) is not None

    def _select_view_positions(
        self,
        view: DatasetView,
        ext_map: dict[int, float | None] | None,
        *,
        use_source_idx: bool | None = None,
    ) -> list[int]:
        by_src = self.index_by_source if use_source_idx is None else use_source_idx
        cols = list(self.strata_keys)
        if ext_map is None:
            cols.append(self.signal_key)
        entries: list[tuple[int, float | None, str]] = []
        if not cols:
            for pos, src_idx in enumerate(view.source_indices):
                key_idx = src_idx if by_src else pos
                val = ext_map.get(key_idx) if ext_map is not None else None
                entries.append((pos, val, "__all__"))
        else:
            for batch in view.iter_batches(cols, batch_size=self.batch_size):
                for offset, pos in enumerate(batch.positions):
                    src_idx = batch.source_indices[offset]
                    if ext_map is not None:
                        val = ext_map.get(src_idx if by_src else pos)
                    else:
                        raw_v = batch[self.signal_key][offset]
                        val = numeric(raw_v, self.signal_key) if raw_v is not None else None
                    label = stratum_label([batch[k][offset] for k in self.strata_keys])
                    entries.append((pos, val, label))
        return sorted(self._filter_and_rank(entries))

    def _priority(self, val: float) -> float:
        if self.target_signal is not None:
            return -abs(val - self.target_signal)
        return val

    def _filter_and_rank(
        self, entries: Sequence[tuple[int, float | None, str]]
    ) -> list[int]:
        by_stratum: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
        eligible_positions: list[tuple[float, float, int]] = []
        for pos, val, label in entries:
            if val is None:
                continue
            if self.min_signal is not None and val < self.min_signal:
                continue
            if self.max_signal is not None and val > self.max_signal:
                continue
            prio = self._priority(val)
            tie = stable_fraction(self.seed, pos)
            item = (prio, tie, pos)
            by_stratum[label].append(item)
            eligible_positions.append(item)

        if not eligible_positions:
            return []
        if self.sample_size is None or len(eligible_positions) <= self.sample_size:
            eligible_positions.sort(reverse=True)
            return [pos for _, _, pos in eligible_positions]

        if not self.strata_keys:
            eligible_positions.sort(reverse=True)
            return [pos for _, _, pos in eligible_positions[: self.sample_size]]

        capacities = {label: len(rows) for label, rows in by_stratum.items()}
        quotas = allocate_quotas(
            capacities,
            self.sample_size,
            minimum_per_stratum=self.minimum_per_stratum,
        )
        chosen: list[int] = []
        for label, quota in quotas.items():
            bucket = sorted(by_stratum[label], reverse=True)
            chosen.extend(pos for _, _, pos in bucket[:quota])
        return chosen

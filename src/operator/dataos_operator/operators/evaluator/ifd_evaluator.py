"""使用语言模型计算样本 instruction following difficulty 分数的 evaluator。"""

from __future__ import annotations

from typing import Any

from dataos_operator.core import Dataset, Record
from dataos_operator.operators.evaluator.perplexity_evaluator import PerplexityEvaluator
from dataos_operator.scoring import compute_loss_scores
from dataos_operator.view import DatasetView


class IFDEvaluator(PerplexityEvaluator):
    """Compute Instruction-Following Difficulty (IFD): response loss with vs. without instruction.

    Implementation: compute the "response loss with query" and the "response-only loss" separately,
    write their ratio to ``score_key`` (default ``metadata.ifd``), and attach both losses for
    analysis; reuse an existing score when ``overwrite=False``. Automatically resolves
    ``DATAOS_PARENT_MODEL`` when ``hf_model`` is omitted and runs batched BF16 GPU scoring across
    ``messages``, ``conversations``, Alpaca (``instruction``/``input``/``output``), and QA records
    on both ``Dataset`` and ``DatasetView``.
    Dependency: local-model operator; loads a HF causal LM on demand (transformers/torch).
    """

    dataset_backends = ("record", "indexed")

    def __init__(
        self,
        hf_model: str | None = None,
        model_params: dict[str, Any] | None = None,
        score_key: str = "metadata.ifd",
        query_template: str | None = None,
        response_template: str | None = None,
        messages_key: str = "messages",
        system_key: str = "system",
        text_key: str = "text",
        query_key: str = "query",
        answer_key: str = "answer",
        overwrite: bool = False,
        batch_size: int = 16,
        max_length: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            hf_model=hf_model,
            model_params=model_params,
            score_key=score_key,
            query_template=query_template,
            response_template=response_template,
            messages_key=messages_key,
            system_key=system_key,
            text_key=text_key,
            query_key=query_key,
            answer_key=answer_key,
            overwrite=overwrite,
            batch_size=batch_size,
            max_length=max_length,
            **kwargs,
        )
        self.loss_with_query_key = f"{score_key}_loss_with_query"
        self.loss_without_query_key = f"{score_key}_loss_without_query"

    def evaluate_dataset(self, data: Dataset) -> Dataset:
        can_batch = (
            type(self) is IFDEvaluator
            and self._model is None
            and self.query_template is None
            and self.response_template is None
            and bool(self.hf_model)
        )
        if not can_batch:
            return super(PerplexityEvaluator, self).evaluate_dataset(data)
        cond, uncond = compute_loss_scores(
            data,
            model_path=self.hf_model,
            batch_size=self.batch_size,
            max_length=self.max_length,
            include_ifd=True,
            model_params=self.model_params,
        )
        assert uncond is not None
        ifds = [
            (c / max(u, 1e-8)) if (c is not None and u is not None and u > 0) else None
            for c, u in zip(cond, uncond, strict=True)
        ]
        if isinstance(data, DatasetView):
            if not self.overwrite and self.score_key in data.derived_columns:
                prev = data.derived_columns[self.score_key]
                ifds = [
                    prev[i] if prev[i] is not None else ifds[i] for i in range(len(ifds))
                ]
            return data.with_columns(
                {
                    self.score_key: ifds,
                    self.loss_with_query_key: cond,
                    self.loss_without_query_key: uncond,
                }
            )
        out: list[Record] = []
        for idx, record in enumerate(data):
            if not self.overwrite and self.get_field(record, self.score_key, None) is not None:
                out.append(dict(record))
                continue
            scored = self.set_field(record, self.score_key, ifds[idx])
            scored = self.set_field(scored, self.loss_with_query_key, cond[idx])
            scored = self.set_field(scored, self.loss_without_query_key, uncond[idx])
            out.append(scored)
        return out

    def evaluate_record(self, record: Record) -> Record:
        if not self.overwrite and self.get_field(record, self.score_key, None) is not None:
            return dict(record)

        prompt_text, response_text = self._prompt_and_response(record)
        loss_with_query = self._compute_loss(prompt_text, response_text)
        loss_without_query = self._compute_loss("Assistant: ", response_text)
        if loss_without_query == 0.0:
            raise ValueError("loss_without_query must not be zero when computing IFD")

        scored_record = self.set_field(record, self.score_key, loss_with_query / loss_without_query)
        scored_record = self.set_field(scored_record, self.loss_with_query_key, loss_with_query)
        scored_record = self.set_field(
            scored_record,
            self.loss_without_query_key,
            loss_without_query,
        )
        return scored_record

    def _compute_loss(self, prompt_text: str, response_text: str) -> float:
        if not response_text:
            raise ValueError("response text must not be empty when computing IFD")

        self._ensure_model_loaded()
        assert self._model is not None
        assert self._torch is not None

        input_ids, attention_mask, prompt_length = self._encode_prompt_and_response(
            prompt_text,
            response_text,
        )

        labels = input_ids.clone()
        labels[:, :prompt_length] = -100

        device = next(self._model.parameters()).device
        with self._torch.no_grad():
            outputs = self._model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
        return float(outputs.loss.detach().cpu().item())

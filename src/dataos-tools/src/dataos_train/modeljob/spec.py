"""The agent-facing ``ModelJobSpec`` and its interaction union.

A model job is the layer-2 execution slot of the DataOS operator stack: it scores data
WITH a model (one forward pass, no training) so offline operators and Leader dynamics
tools can consume per-sample signals downstream. It is a peer of ``TrainSpec`` — same
lifecycle (validate / build / submit / status / collect), same reused building blocks
(``DatasetRef``, ``Resources``, ``EnvSpec``) — emitting ``scores.jsonl`` (and optional
projected ``features.npy``) instead of a checkpoint.
"""

from __future__ import annotations

from typing import Annotated, Literal

from dataos_launch.model import Model
from dataos_launch.types import Resources
from pydantic import Field

from ..spec import DatasetRef, EnvSpec

Modality = Literal["auto", "text", "vlm"]


class LossInteraction(Model):
    """Per-sample loss scoring over the final assistant segment of each record.

    When ``include_token_dynamics`` is True, each record line also emits segmented
    ``loss_prefix`` / ``loss_body`` / ``loss_tail``, ``token_entropy``, and ``n_tokens``
    at zero extra forward passes.
    """

    kind: Literal["loss"] = "loss"
    batch_size: int = Field(default=4, gt=0)
    max_len: int = Field(default=512, gt=0)
    include_token_dynamics: bool = False
    modality: Modality = "auto"
    output_key: str = "metadata.runtime.loss"


class GradientInteraction(Model):
    """LESS-style gradient-feature scoring (arXiv 2402.04333) with GPU projection export.

    Each record gets a low-dimensional feature: the completion-only CE gradient w.r.t. a
    temporary UNTRAINED LoRA adapter (base model frozen), sign-normalized (or preconditioned
    by ``adam_state_path`` when exported from training), then projected on-device to
    ``projection_dim`` by a shared-seed sparse JL matrix. When ``save_features`` is True,
    ``features.npy`` (float32 ``[N, D]``) and ``valid_mask.npy`` (bool ``[N]``) are persisted
    next to ``scores.jsonl`` for fast multi-prototype / conflict / submodular queries.
    """

    kind: Literal["gradient"]
    projection_dim: int = Field(default=1024, gt=0)
    projection_seed: int = 42
    lora_r: int = Field(default=8, gt=0)
    max_len: int = Field(default=512, gt=0)
    target: DatasetRef | None = None
    save_features: bool = True
    adam_state_path: str | None = None
    modality: Modality = "auto"
    output_key: str = "metadata.less.score"


class PreferenceInteraction(Model):
    """Checkpoint-conditioned preference margin & DPO active-gradient scoring.

    Scores preference records ``(prompt, chosen, rejected)`` under ``spec.model`` (and an
    optional ``reference_model``) to emit implicit margin ``Δr`` and active DPO gradient
    weight ``score = sigmoid(-Δr)`` in ``(0, 1)``.
    """

    kind: Literal["preference"]
    reference_model: str | None = None
    beta: float = Field(default=0.1, gt=0.0)
    batch_size: int = Field(default=4, gt=0)
    max_len: int = Field(default=1024, gt=0)
    output_key: str = "metadata.dynamics.dpo_weight"


Interaction = Annotated[
    LossInteraction | GradientInteraction | PreferenceInteraction,
    Field(discriminator="kind"),
]


class ModelJobSpec(Model):
    """Facts for one scoring job. ``model`` is injected by the runtime, never the LLM."""

    name: str
    model: str  # resolved HF model dir, injected by DataOS
    dataset: DatasetRef
    interaction: Interaction = Field(default_factory=LossInteraction)
    resources: Resources = Field(default_factory=Resources)
    env: EnvSpec = Field(default_factory=EnvSpec)

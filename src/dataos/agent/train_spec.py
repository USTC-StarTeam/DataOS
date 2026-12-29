"""Build the dataos-train TrainSpec JSON from the resolved runtime contract + plan.

Pure dict construction — the brain does NOT import dataos_train (zero build-time
dependency; the spec crosses the boundary as data, per runtime-contract.md §12).
Runtime-owned fields (base_model / run_dir / dataset.path / env) are injected HERE
from the resolved contract — single source of truth. PLACEMENT is not among them:
partition/qos/nodelist used to be written into a ``cluster`` block here and forwarded
to the launcher on the Job, which made this the third hand-written copy of a rule
dataos-eval and dataos-data already read from ``env.yaml``. dataos-train now resolves
it at submit from ``--repo``/``--environment`` plus the run's own choices. The planner
only ever contributes the ``method`` body (plan.train); unknown train keys are
forwarded via ``method.extra`` (dataos-train validates them).
"""

from __future__ import annotations

# SFT fields dataos-train's method schema knows natively; everything else -> extra.
#: Plan keys that are TYPED fields of dataos-train's SFT method; anything else is forwarded
#: through ``method.extra``. The distinction is not cosmetic — dataos-train reasons about the
#: typed fields (``cli.precheck_disk`` sizes the run from ``save_steps``/``save_total_limit``,
#: for one), and a key that lands in ``extra`` still reaches LLaMA-Factory but is invisible to
#: that reasoning. This set mirrors ``dataos_train.spec.SFT``; ``tests/agent/
#: test_train_spec_contract.py`` fails if the two drift apart.
_SFT_FIELDS = {
    "finetuning_type", "learning_rate", "num_train_epochs",
    "per_device_train_batch_size", "gradient_accumulation_steps", "cutoff_len",
    "lora_rank", "lora_alpha", "lora_target", "quantization_bit",
    "freeze_trainable_layers", "warmup_ratio", "bf16",
    "save_steps", "save_total_limit",
}
# runtime-owned / redundant keys the planner must not smuggle into the method.
# `template` is here because the chat template is NOT a knob: it is a function of the model, and
# the model comes from the run config. A plan that could name it could break train/eval parity,
# and one did — the 2026-08-11 gsm8k batch's top score was produced under another family's
# template (see docs/audit-2026-08-08.md 13.2). dataos-train derives it from the model's own
# model_type; nothing on this side may express it.
# `online_ops` is a TOP-LEVEL TrainSpec field (not a LLaMA-Factory CLI flag), handled explicitly
# by `split_online_ops` below so it never leaks into `method.extra`.
_STRIP = {"model_name_or_path", "stage", "do_train", "dataset", "dataset_dir",
          "output_dir", "overwrite_output_dir", "template", "online_ops"}

_ONLINE_OP_ALIASES = {
    "loss_reweight": "loss_reweighter",
    "delta_loss": "delta_loss_selector",
}
_ONLINE_ONLY_OPS = frozenset({"loss_reweighter", "delta_loss_selector"})
_HYBRID_ONLINE_OPS = frozenset({"loss_selector"})
_OFFLINE_LOSS_SCORERS = frozenset({
    "perplexity_evaluator", "ifd_evaluator", "score_loss", "model_scorer",
})
_VALID_HOOKS = frozenset({"select", "reweight", "step"})


def _normalize_online_entry(item: object) -> dict | None:
    """Coerce one plan online-op item into ``{"op": ..., "params": {...}}``."""
    if isinstance(item, str):
        op_name = _ONLINE_OP_ALIASES.get(item.strip(), item.strip())
        return {"op": op_name, "params": {}} if op_name else None
    if not isinstance(item, dict):
        return None
    raw_name = str(item.get("op") or item.get("name") or "").strip()
    if not raw_name:
        return None
    op_name = _ONLINE_OP_ALIASES.get(raw_name, raw_name)
    params = item.get("params")
    if not isinstance(params, dict):
        params = {
            k: v for k, v in item.items()
            if k not in {"op", "name", "hook", "mode", "params"}
        }
    out: dict = {"op": op_name, "params": dict(params)}
    hook = item.get("hook")
    if isinstance(hook, str) and hook in _VALID_HOOKS:
        out["hook"] = hook
    return out


def split_online_ops(
    plan_train: dict | None, plan_data: dict | None = None
) -> tuple[list[dict], dict]:
    """Extract normalized ``TrainSpec.online_ops`` and return the cleaned offline ``plan_data``.

    Accepts online operators declared directly in ``plan.train["online_ops"]`` (canonical) and
    also auto-promotes online training hooks placed in ``plan.data["recipe"]`` (such as
    ``loss_reweighter`` / ``delta_loss_selector``, or ``loss_selector`` when no offline loss
    scorer precedes it), stripping promoted hooks from the offline data recipe.
    """
    online_ops: list[dict] = []
    seen_ops: set[str] = set()

    raw_train_ops = (plan_train or {}).get("online_ops")
    if isinstance(raw_train_ops, dict):
        raw_train_ops = [raw_train_ops]
    if isinstance(raw_train_ops, list):
        for item in raw_train_ops:
            norm = _normalize_online_entry(item)
            if norm and norm["op"] not in seen_ops:
                online_ops.append(norm)
                seen_ops.add(norm["op"])

    cleaned_data = dict(plan_data or {})
    raw_recipe = cleaned_data.get("recipe")
    if not isinstance(raw_recipe, list):
        return online_ops, cleaned_data

    has_offline_loss_source = any(
        isinstance(step, dict)
        and (
            str(step.get("op") or "") in _OFFLINE_LOSS_SCORERS
            or bool((step.get("params") or {}).get("scores_jsonl_path"))
        )
        for step in raw_recipe
    )
    offline_steps: list = []
    for step in raw_recipe:
        if not isinstance(step, dict):
            offline_steps.append(step)
            continue
        raw_name = str(step.get("op") or step.get("name") or "").strip()
        op_name = _ONLINE_OP_ALIASES.get(raw_name, raw_name)
        params = step.get("params") if isinstance(step.get("params"), dict) else {}
        is_online = (
            op_name in _ONLINE_ONLY_OPS
            or step.get("mode") == "online"
            or (
                op_name in _HYBRID_ONLINE_OPS
                and not has_offline_loss_source
                and "loss_key" not in params
            )
        )
        if is_online:
            norm = _normalize_online_entry(step)
            if norm and norm["op"] not in seen_ops:
                online_ops.append(norm)
                seen_ops.add(norm["op"])
            continue
        offline_steps.append(step)

    cleaned_data["recipe"] = offline_steps
    return online_ops, cleaned_data


def _slurm_time_hours(v: str) -> float:
    """Slurm time -> hours: [[days-]hours:]minutes[:seconds]; a bare number is minutes."""
    days, _, rest = v.partition("-")
    if not rest:
        days, rest = "0", v
    if ":" not in rest:
        return int(days) * 24 + int(rest) / 60
    secs = 0
    for part in rest.split(":"):
        secs = secs * 60 + int(part)
    return (int(days) * 86400 + secs) / 3600


def build_train_spec(resolved: dict, *, name: str, plan_train: dict, parent_model: str,
                     run_root: str, time_h: float, plan_data: dict | None = None) -> dict:
    """TrainSpec dict for dataos-train. ``env.backends`` carries the FULL env menu derived
    from the environment's ``tools.*.provides`` (the single source); dataos-train's
    ``env_for()`` resolves method→env at build. The backend itself is the code default
    until the plan can express a method choice. ``time_h`` is clamped to the partition's
    slurm.max_time — a longer request pends forever on PartitionTimeLimit."""
    env = resolved.get("environment", {})
    run = resolved.get("run", {})
    tools = env.get("tools", {})
    max_time = (env.get("slurm") or {}).get("max_time")
    if max_time:
        time_h = min(time_h, _slurm_time_hours(max_time))
    backend = "llamafactory"  # code default (plan-driven backend selection: verl work)
    env_backends: dict[str, str] = {}
    for tool_env in tools:   # NOT `name`: that is this function's parameter, see below
        tool = tools.get(tool_env)
        tool = tool if isinstance(tool, dict) else {"path": tool}
        for b in ("llamafactory", "verl"):
            if b not in (tool.get("provides") or []):
                continue
            # An env that lists `model_families` claims ONLY those families' domains — the
            # architectures it can actually train are a property of its transformers pin, and
            # falling back to the unscoped domain for an undeclared family is how a job dies
            # at model load instead of at build. dataos-train reads the model's own
            # model_type and resolves the domain; this side only expands the declaration.
            families = tool.get("model_families") or []
            for family in families:
                env_backends[f"{b}@{family}"] = tool.get("path")
            if not families:
                env_backends[b] = tool.get("path")
    resource = run.get("resource", {}) or {}
    gpus = int(resource.get("gpus") or 1)
    cpus = int(resource.get("cpus") or 8)

    method: dict = {"kind": "sft"}
    extra: dict = {}
    for key, val in (plan_train or {}).items():
        if key in _STRIP:
            continue
        (method if key in _SFT_FIELDS else extra)[key] = val
    if extra:
        method["extra"] = extra

    online_ops, _ = split_online_ops(plan_train, plan_data)
    spec_dict: dict = {
        # The node's name, from the caller. It used to be whatever the `for name in tools` loop
        # above left behind — the LAST env key, which is `eval_env` on both deployments. Every
        # training job in every batch was therefore named `eval_env`, in its spec, in its Job, in
        # the generated script's filename and in `sbatch -J`, so squeue and sacct could not tell
        # one experiment from another and a training job read as an evaluation one.
        "name": name,
        "backend": backend,
        "base_model": parent_model,
        "run_dir": run_root,
        "dataset": {"path": f"{run_root}/data/sft", "format": "alpaca"},
        "method": method,
        "resources": {"nodes": 1, "gpus": gpus, "cpus": cpus, "time_h": time_h},
        "env": {
            "backends": env_backends,
        },
    }
    if online_ops:
        spec_dict["online_ops"] = online_ops
    return spec_dict

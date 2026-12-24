"""Patched LLaMA-Factory launch entrypoint that registers online operators & dynamics.

Supports both single-GPU and multi-GPU DDP (spawning ``torchrun -m ...ext.entry`` when
``FORCE_TORCHRUN`` or >1 visible GPUs are present so every rank registers extra chat
templates and the online trainer subclass).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys

from ....online import resolve_online_ops


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_patchable_trainer(wf) -> None:  # noqa: ANN001
    """Startup assertion for the monkeypatch discipline."""
    import inspect

    if not hasattr(wf, "CustomSeq2SeqTrainer"):
        raise RuntimeError(
            "llamafactory.train.sft.workflow has no 'CustomSeq2SeqTrainer' symbol — the LF "
            "version drifted from the pinned one; re-check the symbol path before bumping LF."
        )
    params = inspect.signature(wf.CustomSeq2SeqTrainer.compute_loss).parameters
    if "inputs" not in params:
        raise RuntimeError(
            "CustomSeq2SeqTrainer.compute_loss no longer takes an 'inputs' parameter — the "
            "LF version drifted from the pinned one; re-check the override signature "
            "(ext/trainer.py) before bumping LF."
        )


def _patch_workflow_trainer(online_trainer_cls: type) -> None:
    """Point LF's SFT workflow at our trainer subclass."""
    import llamafactory.train.sft.workflow as wf

    wf.CustomSeq2SeqTrainer = online_trainer_cls


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "LOCAL_RANK" not in os.environ:
        from llamafactory.extras.misc import get_device_count

        n_gpus = get_device_count()
        force = os.environ.get("FORCE_TORCHRUN", "").lower() in {"1", "true"}
        if (force or n_gpus > 1) and n_gpus >= 1:
            port = os.environ.get("MASTER_PORT") or str(_pick_free_port())
            cmd = [
                "torchrun",
                f"--nproc_per_node={max(1, n_gpus)}",
                f"--master_port={port}",
                "-m",
                "dataos_train.backends.llamafactory.ext.entry",
                *raw_argv,
            ]
            return subprocess.run(cmd, check=False).returncode

    ap = argparse.ArgumentParser(prog="dataos_train...ext.entry")
    ap.add_argument("--online-ops", dest="online_ops", default="[]")
    ap.add_argument("config", help="path to the LF train config (json/yaml)")
    args = ap.parse_args(raw_argv)

    from .templates import register_all

    register_all()

    specs = json.loads(args.online_ops)
    hooks = resolve_online_ops(specs)
    for hook in hooks:
        hook.setup(None)

    from .trainer import make_online_trainer, set_active_hooks

    set_active_hooks(hooks)

    import llamafactory.train.sft.workflow as wf
    from llamafactory.train.tuner import run_exp

    _assert_patchable_trainer(wf)
    base_cls = wf.CustomSeq2SeqTrainer
    _patch_workflow_trainer(make_online_trainer(base_cls))

    sys.argv = ["llamafactory-cli", args.config]
    run_exp()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

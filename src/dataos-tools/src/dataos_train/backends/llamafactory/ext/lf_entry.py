"""``llamafactory-cli`` with dataos-train's extra chat templates registered first.

Supports both single-GPU direct execution and multi-GPU DDP (e.g. 2xH100): when
``FORCE_TORCHRUN`` is set or multiple GPUs are visible, the parent process spawns
``torchrun -m dataos_train.backends.llamafactory.ext.lf_entry _worker <cfg>`` so every
DDP rank registers :func:`~.templates.register_all` in-process before ``run_exp()``.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    from .templates import register_all

    register_all()

    if args and args[0] == "_worker":
        from llamafactory.train.tuner import run_exp

        sys.argv = ["llamafactory-cli", *args[1:]]
        run_exp()
        return

    if args and args[0] == "train" and "LOCAL_RANK" not in os.environ:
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
                "dataos_train.backends.llamafactory.ext.lf_entry",
                "_worker",
                *args[1:],
            ]
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0:
                raise SystemExit(res.returncode)
            return

    sys.argv = ["llamafactory-cli", *args]
    from llamafactory.cli import main as lf_main

    lf_main()


if __name__ == "__main__":
    main()

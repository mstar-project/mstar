"""Worker colocation when a deployment places multiple workers on one GPU."""

from __future__ import annotations


class WorkerColocation:
    """What a platform does so that workers sharing one GPU (``rank_devices``)
    run their kernels side by side, when the deployment asks with
    ``colocate_workers: true`` (or its alias ``mps: true``). The conductor calls
    ``start`` before it spawns the workers, puts ``client_env`` into each
    worker's environment, and calls ``stop`` once the workers have exited.
    """

    def __init__(self) -> None:
        self.client_env: dict[str, str] = {}

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

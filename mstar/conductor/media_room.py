"""The GPU memory that requests' images, video and audio may take before their prompts have run."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from mstar.utils.ipc_format import BootMemory, NewRequestConductor


class MediaRoom:
    """What each GPU has left for media, and what the requests on it have taken.

    A request takes room for all of its media before it starts, and gives it back once its prompt has run. So a
    request that has started never waits for room, and the room that others wait for is always given back.
    """

    def __init__(self, memory: Mapping[str, BootMemory], devices: Mapping[str, str]):
        """``memory`` is what boot left each worker, and ``devices`` the GPU each one runs on."""
        self._devices = {worker: devices[worker] for worker in memory}
        left = defaultdict(list)
        for worker, boot in memory.items():
            left[devices[worker]].append(boot)
        # GPU -> its room in bytes. Workers that share a GPU see the same free memory, and each holds part of it.
        self.room = {
            device: min(boot.free for boot in boots) - sum(boot.held for boot in boots)
            for device, boots in left.items()
        }
        self._token_bytes = max((boot.token for boot in memory.values()), default=0)
        # GPU -> request -> the bytes it took
        self._taken: dict[str, dict[str, int]] = {device: {} for device in self.room}
        # whether a request waits for room, so the media behind it waits too
        self.full = False

    def needs(self, body: NewRequestConductor) -> int:
        """The most bytes a request's media takes: the embeddings made of its inputs, beside the inputs before the
        encoder is done with them or beside the copy its prompt prefills from. The embeddings count at the inputs'
        size where theirs isn't known. 0 for text, and for a live call, whose media comes as it runs."""
        if body.input_open or all(modality == "text" for modality in body.initial_input_modalities):
            return 0
        inputs = sum(info.nbytes for infos in body.initial_signals.values() for info in infos)
        embeddings = (body.prompt_tokens or 0) * self._token_bytes or inputs
        return embeddings + max(inputs, embeddings)

    def _shares(self, nbytes: int, workers: Iterable[str]) -> dict[str, int]:
        """What ``nbytes`` on each of ``workers`` takes of their GPUs. A worker with no room of its own takes none."""
        on = Counter(self._devices[worker] for worker in workers if worker in self._devices)
        return {device: n * nbytes for device, n in on.items()}

    def fits(self, nbytes: int, workers: Iterable[str]) -> bool:
        """Whether every one of ``workers`` has ``nbytes`` left. A GPU with no request's media on it takes any size,
        since it will never have more room than now."""
        return all(
            not self._taken[device] or sum(self._taken[device].values()) + share <= self.room[device]
            for device, share in self._shares(nbytes, workers).items()
        )

    def take(self, request_id: str, nbytes: int, workers: Iterable[str]) -> bool:
        """Take ``nbytes`` for ``request_id`` on every one of ``workers``, or nothing if one of them hasn't got it."""
        workers = list(workers)
        if not self.fits(nbytes, workers):
            self.full = True
            return False
        for device, share in self._shares(nbytes, workers).items():
            self._taken[device][request_id] = share
        return True

    def give_back(self, request_id: str) -> None:
        for taken in self._taken.values():
            if taken.pop(request_id, None) is not None:
                self.full = False

from datetime import timedelta
from typing import Sequence

import torch


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


def kv_head_replicas(num_kv_heads: int, tp_size: int) -> tuple[int, int]:
    """KV heads each TP rank holds, and TP ranks holding each one. With more ranks than heads,
    each head is replicated over a block of consecutive ranks: TP rank ``r`` holds KV head
    ``r // replicas``, which is how the K/V projections load and how context parallelism
    picks the ranks sharing a head."""
    if max(tp_size, num_kv_heads) % min(tp_size, num_kv_heads):
        raise ValueError(f"{num_kv_heads} heads do not split evenly over {tp_size} TP ranks")
    if tp_size >= num_kv_heads:
        return 1, tp_size // num_kv_heads
    return num_kv_heads // tp_size, 1


def kv_heads_of_rank(num_kv_heads: int, tp_size: int, rank: int) -> range:
    per_rank, replicas = kv_head_replicas(num_kv_heads, tp_size)
    first = rank // replicas * per_rank
    return range(first, first + per_rank)


def split_tensor_along_last_dim(
    tensor: torch.Tensor,
    num_partitions: int,
    contiguous_split_chunks: bool = False,
) -> Sequence[torch.Tensor]:
    """Split a tensor along its last dimension.

    Arguments:
        tensor: input tensor.
        num_partitions: number of partitions to split the tensor
        contiguous_split_chunks: If True, make each chunk contiguous
                                 in memory.

    Returns:
        A list of Tensors
    """
    # Get the size and dimension.
    last_dim = tensor.dim() - 1
    last_dim_size = divide(tensor.size()[last_dim], num_partitions)
    # Split.
    tensor_list = torch.split(tensor, last_dim_size, dim=last_dim)
    # NOTE: torch.split does not create contiguous tensors by default.
    if contiguous_split_chunks:
        return tuple(chunk.contiguous() for chunk in tensor_list)

    return tensor_list


def resolve_dist_timeout(dist_timeout_s: float | None = None) -> dict[str, timedelta]:
    """Build the ``timeout`` kwarg for ``init_process_group`` / ``new_group``
    from the config's ``dist_timeout_s``; unset, PyTorch's default applies
    (``{}``). Large checkpoint loads (hundreds of GB at TP8) exceed that
    default, so deployments opt in.
    """
    if dist_timeout_s is None:
        return {}
    if dist_timeout_s <= 0:
        raise ValueError(f"dist_timeout_s must be positive, got {dist_timeout_s}")
    return {"timeout": timedelta(seconds=float(dist_timeout_s))}

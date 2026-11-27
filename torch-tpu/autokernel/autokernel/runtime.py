"""TPU runtime isolation, PJRT lock guard, and VPU tile/row-padding helpers for `autokernel`."""

from __future__ import annotations

import glob
import os
import time

import torch
import torch.nn.functional as F

_TPU_INITIALIZED: bool = False


def solve_tile_size(n_rows: int, max_tile: int = 512) -> int:
    """Return the largest TPU-friendly power-of-two tile size <= `max_tile` that divides `n_rows` cleanly."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    candidates = [512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
    for tile in candidates:
        if tile <= max_tile and n_rows % tile == 0:
            return tile
    return 1


def pad_rows_to_multiple(x_2d: torch.Tensor, multiple: int = 8) -> tuple[torch.Tensor, int]:
    """Pad 2D tensor `[N, D]` along row axis `0` up to a multiple of `multiple` (TPU VPU sublane = 8).

    Returns `(padded_x_2d, orig_rows)`. When `N` is already a multiple of `multiple` and `N >= multiple`,
    returns `(x_2d, N)` without copying.
    """
    if x_2d.ndim != 2:
        raise ValueError(f"pad_rows_to_multiple expects 2D tensor [N, D], got shape {tuple(x_2d.shape)}")
    orig_rows = x_2d.shape[0]
    rem = orig_rows % multiple
    if orig_rows >= multiple and rem == 0:
        return x_2d, orig_rows
    pad_rows = (multiple - rem) if rem != 0 else multiple
    padded = F.pad(x_2d, (0, 0, 0, pad_rows), mode="constant", value=0.0)
    return padded, orig_rows


def _wait_for_vfio_chip_free(chip: int = 0, max_wait_s: float = 60.0) -> None:
    """Wait until `/dev/vfio/*` is not held by another process if requested."""
    if max_wait_s <= 0:
        return
    t_start = time.monotonic()
    target_vfio = f"/dev/vfio/{chip + 4}"
    while time.monotonic() - t_start < max_wait_s:
        holders: list[str] = []
        for fd_path in glob.glob("/proc/[0-9]*/fd/*"):
            try:
                target = os.readlink(fd_path)
                if target == target_vfio or target.startswith("/dev/vfio/"):
                    pid = fd_path.split("/")[2]
                    if int(pid) != os.getpid():
                        holders.append(pid)
            except OSError:
                continue
        if not holders:
            return
        time.sleep(0.5)


def init_tpu(
    chip: int | str = 0,
    defer_and_fuse: bool = True,
    wait_for_vfio_s: float = 0.0,
) -> dict[str, str]:
    """Isolate the process to a single TPU chip and acquire the PJRT runtime before JAX/Pallas loads.

    Prevents `/dev/vfio` lock collisions when `torch_tpu` and `jax.experimental.pallas` share a process.
    """
    global _TPU_INITIALIZED
    chip_int = int(chip)
    chip_str = str(chip_int)
    os.environ.setdefault("TPU_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TPU_STDERR_LOG_LEVEL", "2")
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    os.environ.pop("TPU_VISIBLE_DEVICES", None)

    env_updates = {
        "TPU_VISIBLE_CHIPS": chip_str,
        "TPU_SKIP_MDS_QUERY": "1",
        "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1",
        "TPU_HOST_BOUNDS": "1,1,1",
        "TPU_WORKER_ID": "0",
        "TPU_WORKER_HOSTNAMES": "localhost",
    }
    if defer_and_fuse:
        env_updates["TORCH_TPU_DEFER_AND_FUSE"] = "1"
    else:
        os.environ.pop("TORCH_TPU_DEFER_AND_FUSE", None)

    for k, v in env_updates.items():
        os.environ[k] = v

    _wait_for_vfio_chip_free(chip=chip_int, max_wait_s=wait_for_vfio_s)

    backend = "cpu"
    try:
        import torch_tpu  # noqa: F401

        _warmup = torch.ones(1, device=torch.device("tpu"))
        torch.accelerator.synchronize()
        _TPU_INITIALIZED = True
        backend = "tpu"
    except Exception:
        backend = "cpu"

    return {
        "chip": chip_str,
        "backend": backend,
        "defer_and_fuse": os.environ.get("TORCH_TPU_DEFER_AND_FUSE", "0"),
    }


def _has_tpu_pallas(tensor: torch.Tensor) -> bool:
    """Return True when `tensor` lives on a TPU device and `torch.tpu.pallas.jax_op` is available."""
    if tensor.device.type != "tpu":
        return False
    tpu_mod = getattr(torch, "tpu", None)
    pallas_mod = getattr(tpu_mod, "pallas", None)
    return hasattr(pallas_mod, "jax_op")

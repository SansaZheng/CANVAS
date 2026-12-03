"""Runtime work-arounds for broken kernels in the installed torch build.

Nothing here is a design choice; each entry is a *probed* fallback that turns
itself on only when the corresponding kernel actually fails, so the code is a
no-op on a healthy installation and the paper's numbers do not depend on it.

Currently one entry:

**Integer ``prod`` on CUDA.**  On torch 2.8.0+cu128 with NVIDIA driver
575.64.03 (our server configuration), ``t.prod(dim)`` on an *integer* CUDA tensor
raises ``RuntimeError: CUDA driver error: invalid argument`` for every shape and
for both int32 and int64, while the float kernels and ``cumprod`` work fine.
``transformers`` reduces ``image_grid_thw`` with exactly that call inside
``Qwen2_5_VLModel.get_image_features``, so every multimodal forward dies.  The
fallback routes integer CUDA reductions through ``cumprod``, which is exact for
integers (no float round-trip).
"""
from __future__ import annotations

from typing import Any, Optional

import torch

_INSTALLED = False


def _integer_prod_is_broken() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        torch.ones(3, dtype=torch.int64, device="cuda").prod(-1)
        return False
    except RuntimeError:
        return True
    except Exception:
        return False


def _cumprod_reduce(t: torch.Tensor, dim: Optional[int], keepdim: bool) -> torch.Tensor:
    if dim is None:
        flat = t.reshape(-1)
        if flat.numel() == 0:
            return torch.ones((), dtype=t.dtype, device=t.device)
        return flat.cumprod(0)[-1]
    if t.shape[dim] == 0:
        shape = list(t.shape)
        shape[dim] = 1
        out = torch.ones(shape, dtype=t.dtype, device=t.device)
        return out if keepdim else out.squeeze(dim)
    out = t.cumprod(dim).index_select(dim, torch.tensor([t.shape[dim] - 1], device=t.device))
    return out if keepdim else out.squeeze(dim)


def install() -> bool:
    """Install the probed fallbacks. Returns True if anything was patched."""
    global _INSTALLED
    if _INSTALLED or not _integer_prod_is_broken():
        return False

    orig_method = torch.Tensor.prod
    orig_fn = torch.prod

    def _needs_fallback(t: Any) -> bool:
        return (isinstance(t, torch.Tensor) and t.is_cuda
                and not t.is_floating_point() and not t.is_complex())

    def patched_method(self, dim=None, keepdim=False, *, dtype=None):
        if _needs_fallback(self) and dtype is None:
            return _cumprod_reduce(self, dim, keepdim)
        return orig_method(self, dim, keepdim, dtype=dtype) if dim is not None \
            else orig_method(self, dtype=dtype)

    def patched_fn(input, dim=None, keepdim=False, *, dtype=None, out=None):
        if out is None and _needs_fallback(input) and dtype is None:
            return _cumprod_reduce(input, dim, keepdim)
        if dim is None:
            return orig_fn(input, dtype=dtype) if out is None else orig_fn(input, dtype=dtype, out=out)
        return orig_fn(input, dim, keepdim, dtype=dtype) if out is None \
            else orig_fn(input, dim, keepdim, dtype=dtype, out=out)

    torch.Tensor.prod = patched_method          # type: ignore[assignment]
    torch.prod = patched_fn                     # type: ignore[assignment]
    _INSTALLED = True
    return True

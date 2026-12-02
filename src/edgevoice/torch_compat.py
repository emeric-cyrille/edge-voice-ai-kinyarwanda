"""Compatibility shim so NeMo 2.4.1 imports on torch 2.2.2.

The last PyTorch wheel for Intel Macs is 2.2.2. NeMo 2.4.1 runs `import torch.nn.attention`
at module level (`nemo/collections/asr/parts/submodules/multi_head_attention.py`), and that
module only appeared in torch 2.3. NeMo uses it for two names only:
- `SDPBackend`, to look up backend names when `use_pytorch_sdpa=True`;
- `sdpa_kernel`, a context manager that restricts the SDPA backends.

Both are used only when `use_pytorch_sdpa=True`. The Conformer encoder defaults to False and
our model config (created with NeMo 1.11) does not set it, so attention runs NeMo's own
matmul + softmax code and this shim never changes the computation. `assert_sdpa_disabled`
checks that after the model is loaded.

Call `install()` before the first `import nemo`. It does nothing on torch >= 2.3.
"""
from __future__ import annotations

import contextlib
import enum
import importlib
import sys
import types

import torch


class SDPBackend(enum.IntEnum):
    """Same member names as torch >= 2.3 `torch.nn.attention.SDPBackend`."""

    ERROR = -1
    MATH = 0
    FLASH_ATTENTION = 1
    EFFICIENT_ATTENTION = 2
    CUDNN_ATTENTION = 3


@contextlib.contextmanager
def sdpa_kernel(backends=None):
    # CPU only: torch 2.2 picks the math kernel anyway, so there is nothing to restrict.
    yield


def install() -> bool:
    """Register `torch.nn.attention` if it is missing. Returns True if the shim was installed."""
    try:
        importlib.import_module("torch.nn.attention")
        return False
    except ModuleNotFoundError:
        pass
    module = types.ModuleType("torch.nn.attention")
    module.SDPBackend = SDPBackend
    module.sdpa_kernel = sdpa_kernel
    module.__doc__ = "edgevoice shim: see edgevoice.torch_compat"
    sys.modules["torch.nn.attention"] = module
    torch.nn.attention = module
    return True


def assert_sdpa_disabled(model: torch.nn.Module) -> None:
    """Fail if any attention layer would take the SDPA path that the shim only stubs."""
    for name, layer in model.named_modules():
        if getattr(layer, "use_pytorch_sdpa", False):
            raise RuntimeError(f"{name} has use_pytorch_sdpa=True; the torch 2.2 shim does not support it")

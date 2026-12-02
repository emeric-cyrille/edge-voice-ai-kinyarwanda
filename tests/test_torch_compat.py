import pytest
import torch

from edgevoice import torch_compat


def test_install_provides_the_names_nemo_uses():
    torch_compat.install()
    import torch.nn.attention as attn

    assert attn.SDPBackend.FLASH_ATTENTION.name == "FLASH_ATTENTION"
    assert getattr(attn.SDPBackend, "MATH") is not None
    with attn.sdpa_kernel([attn.SDPBackend.MATH]):
        pass


def test_assert_sdpa_disabled():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    torch_compat.assert_sdpa_disabled(model)
    model[0].use_pytorch_sdpa = True
    with pytest.raises(RuntimeError):
        torch_compat.assert_sdpa_disabled(model)

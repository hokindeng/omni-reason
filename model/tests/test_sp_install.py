import torch

from omni_reason.parallel import sp


class _Attn(torch.nn.Module):
    def forward(self, x, pe=None, mask=None, bounds=None):
        return x


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attn()


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block()])


def test_install_sp_self_attention_imports_with_sdpa_only_attention(monkeypatch):
    # attention.py ships only the SDPA backend; installing SP must not import a removed symbol.
    monkeypatch.setattr(sp, "sp_group", lambda mesh: None)
    monkeypatch.setattr(sp, "sp_world_size", lambda mesh: 2)
    monkeypatch.setattr(sp, "_make_sp_attn_forward", lambda attn, grp, sz: (lambda *a, **k: a[0]))
    model = _Model()
    assert sp.install_sp_self_attention(model, mesh=object()) == 2
    assert model._sp_mesh is not None

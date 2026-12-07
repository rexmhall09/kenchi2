"""Decode-time ban of config kenchi_suppress_token_ids in the Torch runtime."""
import json

import torch

from kenchi2.model_torch import Decoder, export_packed, load_packed
from kenchi2.packing import gqa32k_config
import torch_app

TINY = dict(gqa32k_config(), width=64, heads=4, kv_heads=2, hidden=128, pre=1, core=1, coda=1, loops=2, context=128)


def test_banned_ids_never_generated(tmp_path, monkeypatch):
    torch.manual_seed(0)
    export_packed(Decoder(TINY), tmp_path)
    free = torch_app.generate(load_packed(tmp_path), [1, 20, 21, 22], 8)
    cfg = json.loads((tmp_path / 'config.json').read_text())
    cfg['kenchi_suppress_token_ids'] = sorted(set(free))
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    m = load_packed(tmp_path)
    assert m.suppress_ids == sorted(set(free))
    banned = torch_app.generate(m, [1, 20, 21, 22], 8)
    assert not set(banned) & set(free)
    assert torch_app.generate(m, [1, 20, 21, 22], 8, suppress=False) == free
    monkeypatch.setenv('KENCHI_SUPPRESS', '0')
    assert torch_app.generate(m, [1, 20, 21, 22], 8) == free

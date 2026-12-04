"""Team 7 review: optimizer state with parameters that have no state loads on torch 2.9.1 as on 2.14. CPU only, ~2 s.

Run inside this folder:  PYTHONPATH=. python -m pytest -q tests/gates/test_team7_optim_load.py

In simple words: under ZeRO-1 a rank holds optimizer state only for the parameters it owns, and a parameter that was
never updated has no state at all. torch 2.9.1's set_optimizer_state_dict reads the state of EVERY trainable
parameter, so the restore failed with KeyError (later torch skips a missing one). load_optim_state hides those
parameters for that one call, so both versions load the same state. The DDP case checks the names: DDP calls its
parameters "module.x", the state calls them "x".
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.gates._team7_events_stub import install as _stub_events  # noqa: E402
_stub_events()
from v5.ckpt.ckpt import load_optim_state  # noqa: E402


def _trained():
    """Two layers, AdamW, one step where only `a` has a gradient: `b` has no optimizer state."""
    torch.manual_seed(0)
    m = torch.nn.ModuleDict({"a": torch.nn.Linear(4, 4), "b": torch.nn.Linear(4, 4)})
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    m["a"](torch.randn(3, 4)).sum().backward()
    opt.step()
    return m, opt


def _fresh():
    torch.manual_seed(1)
    m = torch.nn.ModuleDict({"a": torch.nn.Linear(4, 4), "b": torch.nn.Linear(4, 4)})
    return m, torch.optim.AdamW(m.parameters(), lr=1e-2)


def _check(src_opt, dst_opt):
    src = {id_: s for id_, s in enumerate(src_opt.state_dict()["state"].values())}
    dst = {id_: s for id_, s in enumerate(dst_opt.state_dict()["state"].values())}
    assert src_opt.state_dict()["state"].keys() == dst_opt.state_dict()["state"].keys()
    for k in src:
        for slot, v in src[k].items():
            assert torch.equal(v, dst[k][slot]), (k, slot)


def test_state_of_some_parameters_only_loads():
    m, opt = _trained()
    osd = get_optimizer_state_dict(m, opt)
    assert set(osd["state"]) == {"a.weight", "a.bias"}          # b.* has no state
    m2, opt2 = _fresh()
    load_optim_state(m2, opt2, osd, strict=False)                # torch 2.9.1 before the fix: KeyError 'b.weight'
    _check(opt, opt2)
    assert all(p.requires_grad for p in m2.parameters())         # the hidden parameters are trainable again


def test_names_through_ddp(tmp_path):
    """DDP's names ("module.a.weight") are mapped to the state's ("a.weight"): without the mapping every parameter
    would be hidden and nothing would load."""
    if dist.is_initialized():
        pytest.skip("a process group already exists")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    try:
        m, opt = _trained()
        osd = get_optimizer_state_dict(m, opt)
        m2, opt2 = _fresh()
        ddp = torch.nn.parallel.DistributedDataParallel(m2)
        load_optim_state(ddp, opt2, osd, strict=False)
        _check(opt, opt2)
    finally:
        dist.destroy_process_group()

import os
import json
import subprocess
from unittest.mock import patch

import pytest
import torch

from train.sft_run import (
    ELASTIC_CAPS,
    atomic_cuda_step,
    preflight_workers,
    reduce_capacity,
)


def test_capacity_ladder_and_disable():
    caps, rows = {2048: 10}, {2048: 4}
    history = []
    while caps[2048]:
        reduce_capacity(caps, rows, 2048, caps[2048])
        history.append((caps[2048], rows[2048]))
    assert history == [
        (8, 4),
        (6, 4),
        (4, 4),
        (3, 4),
        (2, 4),
        (1, 4),
        (1, 2),
        (1, 1),
        (0, 1),
    ]


def test_preflight_accepts_only_tested_widths(tmp_path):
    def worker(command, check, timeout):
        w = int(command[-1])
        assert 0 < timeout <= 120
        if w == 8192:
            raise subprocess.TimeoutExpired(command, timeout)
        (tmp_path / f"preflight-w{w}.json").write_text(
            json.dumps(dict(cap=2, micro_rows=1))
        )

    rows = dict.fromkeys(ELASTIC_CAPS, 4)
    with patch("train.sft_run.subprocess.run", side_effect=worker):
        caps = preflight_workers([], tmp_path, tmp_path / "log", rows)
    assert caps == {2048: 2, 8192: 0, 16384: 2, 32768: 2}
    assert rows[2048] == 1
    with patch(
        "train.sft_run.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, "probe"),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            preflight_workers([], tmp_path, tmp_path / "log", rows)


def test_oom_rolls_back_partial_optimizer_update():
    p = torch.nn.Parameter(torch.tensor([10.0]))
    opt = torch.optim.AdamW([p], lr=0.1)
    p.grad = torch.ones_like(p)
    opt.step()
    old = p.detach().clone()
    old_state = {k: v.clone() for k, v in opt.state[p].items()}

    def fail():
        with torch.no_grad():
            p.zero_()
            opt.state[p]["exp_avg"].zero_()
            opt.state[p]["step"].add_(1)
        raise torch.cuda.OutOfMemoryError("injected")

    with patch.object(opt, "step", side_effect=fail):
        with pytest.raises(torch.cuda.OutOfMemoryError):
            atomic_cuda_step(opt)
    assert torch.equal(p, old)
    assert all(torch.equal(opt.state[p][k], v) for k, v in old_state.items())


def test_non_oom_is_not_retried():
    from train.sft_run import guarded_update

    def bad_input():
        raise ValueError("bad index")

    with pytest.raises(ValueError, match="bad index"):
        guarded_update(bad_input, lambda: pytest.fail("unexpected recovery"), True)

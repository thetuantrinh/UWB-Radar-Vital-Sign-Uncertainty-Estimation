"""Fast checks on synthetic IQ windows (CPU, no download): python -m pytest"""
import json
import os
import sys
import zipfile

import pytest
import torch

from radarnoise.constants import FS_OUT, RADARS
from radarnoise.data import synthetic_windows
from radarnoise.demod import demodulate
from radarnoise.noise import NOISES, apply
from radarnoise.uncertainty_model import RadarEvidentialNet, RadarUncertaintyNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from unpack_release import unpack  # noqa: E402


def test_benchmark_size():
    assert len(NOISES) == 17
    assert sum(len(n["levels"]) for n in NOISES.values()) == 77


@pytest.mark.parametrize("radar", list(RADARS))
def test_degradations_keep_shape_and_are_repeatable(radar):
    W = synthetic_windows(radar, n=4)
    z, k0 = torch.as_tensor(W["iq"]), torch.as_tensor(W["chest_k"])
    ctx = dict(k0=k0, lam=RADARS[radar]["wavelength_m"], fs=FS_OUT)
    for name, spec in NOISES.items():
        a, b = (apply(name, z, spec["levels"][-1], torch.Generator().manual_seed(0), ctx) for _ in range(2))
        assert a.shape == z.shape and torch.isfinite(torch.view_as_real(a)).all(), name
        assert torch.equal(a, b), name


@pytest.mark.parametrize("radar", list(RADARS))
def test_demodulation_recovers_chest_motion(radar):
    W = synthetic_windows(radar, n=8)
    k = torch.as_tensor(W["chest_k"])
    pick = lambda x: torch.as_tensor(x).float()[torch.arange(8), k]
    d, ref = pick(demodulate(radar, torch.as_tensor(W["iq"]))), pick(W["disp"])
    d, ref = d - d.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    r = ((d * ref).sum(-1) / (d.norm(dim=-1) * ref.norm(dim=-1))).abs()
    assert r.median() > 0.95


def test_network_sizes():
    size = lambda m: sum(p.numel() for p in m.parameters())
    assert size(RadarUncertaintyNet(k_bins=16, width=64)) == 1_425_222
    assert size(RadarEvidentialNet(k_bins=16, width=64)) == 1_426_250


def test_folds_are_disjoint():
    folds = json.load(open(os.path.join(ROOT, "data", "splits.json")))
    people = {f"S{i:02d}" for i in range(1, 18)}
    tested = [s for f in folds.values() for s in f["test"]]
    assert sorted(tested) == sorted(people)
    for f in folds.values():
        parts = f["train"] + f["val"] + f["test"]
        assert len(parts) == 17 and set(parts) == people


def test_unpack_release(tmp_path):
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("revision_r2/runs/none/novelda_f0/pred.npz", "x")
        z.writestr("runs_hr/none_f0/model.pt", "x")
    assert unpack(p, root=tmp_path) == (2, 0)
    assert (tmp_path / "results/networks/none/novelda_f0/pred.npz").exists()
    assert (tmp_path / "results/hr_networks/none_f0/model.pt").exists()
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("data/../../x", "x")
    with pytest.raises(SystemExit):
        unpack(p, root=tmp_path)

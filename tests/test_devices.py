"""Devices: training always on CPU; attacks on cuda if available (recorded in every output); aux sets rebuilt
identically from the seed and never reused across devices; the reproduction resumes from parts/; the inversion
model is trained once per recording. Fake data only, tiny settings. The cuda test runs only where a GPU exists."""
from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

import common
from attacks import aux_gradients, learned_inverter, reproduce_ts_inverse, ts_inverse
from attacks.recording import load_recording
from test_ts_inverse import LR, W, make_recording

TINY = {"steps": 3, "aux_samples": 16, "inversion_model": {"epochs": 1}}


@pytest.fixture
def cuda_reported(monkeypatch):
    """Pretend a GPU is there: torch.cuda.is_available() returns True."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


# --------------------------------------------------------------------------- training ignores cuda

def test_cpu_only_hides_gpus_and_restores(monkeypatch):
    from train.env import cpu_only
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with cpu_only():
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert torch.get_default_device().type == "cpu" and torch.zeros(1).device.type == "cpu"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with cpu_only():
        pass
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_training_ignores_cuda(tmp_path, monkeypatch, cuda_reported):
    """With cuda reported available, the attacks would pick it, but the Flower run still sees no GPU, asks for
    none, and a client's update is computed on CPU."""
    import train.run as tr
    from train.app import backend_config
    from train.client import make_client_fn  # noqa: F401  (the client code imports cleanly)
    from train.settings import resolve

    assert aux_gradients.attack_device().type == "cuda"            # attacks: cuda
    s = resolve(1, "none", 5, 0, lr=LR, T=2, recordings_dir=tmp_path / "r", logs_dir=tmp_path / "l",
                config_path=_null_config(tmp_path))
    seen = {}

    def fake_simulation(**kw):
        seen["env"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen["default"] = torch.get_default_device().type
        seen["resources"] = kw["backend_config"]["client_resources"]
    monkeypatch.setattr(tr, "run_simulation", fake_simulation)
    monkeypatch.setattr(tr, "is_complete", lambda s: True)
    tr.run(s)
    assert seen == {"env": "", "default": "cpu", "resources": {"num_cpus": s.client_num_cpus, "num_gpus": 0.0}}
    assert backend_config(s)["client_resources"]["num_gpus"] == 0.0
    # The update a house sends: common.local_update on the CPU model, whatever is_available says.
    m = common.Model()
    g = common.local_update(m, torch.rand(W, 96), LR)
    assert g.device.type == "cpu" and all(p.device.type == "cpu" for p in m.parameters())


def _null_config(tmp_path):
    """config.yaml with the calibration values nulled, so the lr / T overrides are allowed."""
    import yaml
    cfg = common.load_config()
    cfg["calibration"]["lr"] = None
    cfg["calibration"]["T"] = {n: None for n in cfg["experiment"]["n"]}
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


# --------------------------------------------------------------------------- attack device selection

def test_attack_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert aux_gradients.attack_device().type == "cpu" and aux_gradients.attack_device("cpu").type == "cpu"
    with pytest.raises(RuntimeError, match="cuda requested"):
        aux_gradients.attack_device("cuda")
    with pytest.raises(ValueError):
        aux_gradients.attack_device("tpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert aux_gradients.attack_device(None).type == "cuda"
    assert aux_gradients.device_name("cuda:0") == "cuda"


def test_device_recorded_in_every_output(tmp_path):
    _, p = make_recording(1, 2, tmp_path)
    out, cache = tmp_path / "o", tmp_path / "aux"
    assert ts_inverse.main(["--recording", str(p), "--out", str(out), "--aux-cache", str(cache), "--device", "cpu",
                            "--steps", "2", "--aux-samples", "16", "--epochs", "1"]) == 0
    assert learned_inverter.main(["--recording", str(p), "--out", str(out), "--aux-cache", str(cache),
                                  "--device", "cpu", "--epochs", "1", "--aux-samples", "16"]) == 0
    ts = json.loads(ts_inverse.output_paths(p, out)[1].read_text())
    li = json.loads(learned_inverter.output_paths(p, out)[1].read_text())
    assert ts["device"] == "cpu" and li["device"] == "cpu"
    # A finished output is reused on any device: the device is not in either fingerprint.
    assert "device" not in ts["fingerprint"] and "device" not in li["fingerprint"]["aux"]
    assert li["aux"]["from_cache"] is True                     # same device: the inverter reused TS-Inverse's set


# --------------------------------------------------------------------------- aux sets: seed and device

def test_aux_set_rebuilds_identically_from_the_seed(tmp_path):
    rec, p = make_recording(2, 2, tmp_path)
    rec = {**rec, "sigma": 0.4}
    a = aux_gradients.cached_aux_samples(rec, p, 12, tmp_path / "c1", "cpu")
    b = aux_gradients.cached_aux_samples(rec, p, 12, tmp_path / "c2", "cpu")      # a fresh cache: rebuilt
    assert not a[3]["from_cache"] and not b[3]["from_cache"]
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
    assert a[0].device.type == "cpu" and a[3]["key"]["device"] == "cpu"
    c = aux_gradients.cached_aux_samples(rec, p, 12, None, "cpu")                 # no cache at all
    assert torch.equal(a[0], c[0])


def test_aux_set_never_reused_on_another_device(tmp_path, monkeypatch):
    rec, p = make_recording(1, 1, tmp_path)
    cache = tmp_path / "cache"
    g, w, d, info = aux_gradients.cached_aux_samples(rec, p, 8, cache, "cpu")
    key_gpu = {**info["key"], "device": "cuda"}
    assert aux_gradients.cache_path(cache, key_gpu) != aux_gradients.cache_path(cache, info["key"])
    shutil.copy(info["path"], aux_gradients.cache_path(cache, key_gpu))   # even a CPU set at the cuda path
    calls = []

    def fake(*a, **k):
        calls.append(k["device"])
        return g, w, d
    monkeypatch.setattr(aux_gradients, "aux_samples", fake)
    _, _, _, i2 = aux_gradients.cached_aux_samples(rec, p, 8, cache, "cuda")
    assert calls == ["cuda"] and not i2["from_cache"] and i2["key"]["device"] == "cuda"
    _, _, _, i3 = aux_gradients.cached_aux_samples(rec, p, 8, cache, "cpu")       # the CPU set is still used on CPU
    assert i3["from_cache"] and calls == ["cuda"]


# --------------------------------------------------------------------------- reproduction resumes from parts/

def test_reproduce_skips_seeds_in_parts(tmp_path, monkeypatch, capsys):
    args = ["--out", str(tmp_path), "--allow-fake", "--device", "cpu", "--seeds", "10", "43", "--steps", "3",
            "--aux-samples", "8", "--epochs", "1", "--rows", "table2_config", "ts_inverse_b1"]
    assert reproduce_ts_inverse.main(args) == 0
    parts = tmp_path / "parts"
    assert sorted(f.name for f in parts.glob("*.json")) == [
        "table2_config_seed10.json", "table2_config_seed43.json", "ts_inverse_b1_seed10.json", "ts_inverse_b1_seed43.json"]
    first = json.loads((tmp_path / "reproduction.json").read_text())
    assert first["rows"]["ts_inverse_b1"]["devices"] == {"10": "cpu", "43": "cpu"}

    # A part made on another device (e.g. a CPU runtime before the GPU one) is reused, not redone.
    pp = parts / "table2_config_seed10.json"
    part = json.loads(pp.read_text())
    pp.write_text(json.dumps({**part, "device": "cuda"}))
    (parts / "ts_inverse_b1_seed43.json").unlink()                 # interrupted before this seed
    ran = []
    real = reproduce_ts_inverse.run_one
    monkeypatch.setattr(reproduce_ts_inverse, "run_one", lambda row, seed, *a: ran.append((row, seed)) or real(row, seed, *a))
    capsys.readouterr()
    assert reproduce_ts_inverse.main(args) == 0
    assert ran == [("ts_inverse_b1", 43)]                           # only the missing seed
    assert capsys.readouterr().out.count("skipping") == 3
    again = json.loads((tmp_path / "reproduction.json").read_text())
    assert again["rows"]["table2_config"]["devices"] == {"10": "cuda", "43": "cpu"}
    assert again["rows"]["table2_config"]["attack"] == first["rows"]["table2_config"]["attack"]
    assert again["rows"]["ts_inverse_b1"]["attack"] == first["rows"]["ts_inverse_b1"]["attack"]   # same seed, same result

    # Other settings: every seed is redone.
    ran.clear()
    assert reproduce_ts_inverse.main([*args[:args.index("--steps") + 1], "4", *args[args.index("--steps") + 2:]]) == 0
    assert len(ran) == 4


# --------------------------------------------------------------------------- inversion model: once per recording

def _count_trainings(monkeypatch):
    calls = []
    real = ts_inverse.train_inversion_model
    monkeypatch.setattr(ts_inverse, "train_inversion_model", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_inversion_model_trained_once_per_level1_recording_n20(tmp_path, monkeypatch):
    calls = _count_trainings(monkeypatch)
    _, p = make_recording(1, 20, tmp_path)
    d = ts_inverse.attack_recording(p, tmp_path / "o", ts_inverse.load_settings(TINY), True, None, "cpu")
    assert len(d["inversions"]) == 20 and len(calls) == 1


def test_one_inversion_model_per_recording_equals_training_per_house(tmp_path):
    """Levels 1-2: every house shares the recorded weights and the aux set, so training the inversion model once
    and reusing it gives exactly what training it afresh for each house (same seed) gives."""
    n = 3
    _, p = make_recording(1, n, tmp_path)
    s = ts_inverse.load_settings(TINY)
    d = ts_inverse.attack_recording(p, tmp_path / "o", s, True, None, "cpu")
    rebuilt = torch.load(ts_inverse.output_paths(p, tmp_path / "o")[0], weights_only=True)["rebuilt"]

    rec = load_recording(p)
    rs = common.run_seed(n, rec["nb"])
    model = common.Model()
    model.load_state_dict(rec["global_model"])
    seed = ts_inverse.attack_seed(rs, rec["round"], -1, 0, "inversion_model")
    assert d["seeds"]["inversion_model"] == seed
    for h in range(n):
        grads, wins, _, _ = aux_gradients.cached_aux_samples(rec, p, int(s["aux_samples"]), None, "cpu")
        inv, _ = ts_inverse.train_inversion_model(grads, wins, s, seed, "cpu")      # trained again for this house
        q = ts_inverse.predict_quantiles(inv, rec["server_view"][h])
        res = ts_inverse.invert(model, rec["server_view"][h], 1, None, rec["lr"], 1, W, s,
                                ts_inverse.attack_seed(rs, rec["round"], h, 0, "init"), q, "cpu")
        assert torch.equal(res["recon"][0], rebuilt[h])


# --------------------------------------------------------------------------- on a real GPU (Colab GPU runtime)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_attacks_on_cuda_match_cpu_draws(tmp_path):
    rec, p = make_recording(1, 1, tmp_path)
    s = ts_inverse.load_settings(TINY)
    gc, wc, dc, ic = aux_gradients.cached_aux_samples(rec, p, 16, tmp_path / "c", "cpu")
    gg, wg, dg, ig = aux_gradients.cached_aux_samples(rec, p, 16, tmp_path / "c", "cuda")
    assert ic["path"] != ig["path"] and not ig["from_cache"]
    assert torch.equal(wc, wg) and dc == dg and torch.allclose(gc, gg, atol=1e-5)   # same draws, float noise only
    inv, _ = ts_inverse.train_inversion_model(gg, wg, s, 1, "cuda")
    assert next(inv.parameters()).device.type == "cuda"
    res = ts_inverse.invert(common.Model(), rec["server_view"][0], 1, None, LR, 1, W, s, 2,
                            ts_inverse.predict_quantiles(inv, rec["server_view"][0]), "cuda")
    assert res["recon"].device.type == "cpu"
    d = ts_inverse.attack_recording(p, tmp_path / "o", s, True, tmp_path / "c", "cuda")
    assert d["device"] == "cuda"

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from kvport.mappers.bundle import MapperBundle, load_bundle, save_bundle
from kvport.mappers.layer_select import r2_score, top_k_layers
from kvport.mappers.ridge import COND_SVD, RidgeStats, mapper_param_count, solve_ridge
from kvport.mappers.structured import lowrank_factor, reconstruct_lowrank

pytestmark = pytest.mark.cpu


def test_mapper_spec_fixture_solution(repo_root, numerics) -> None:
    import json

    g = json.loads((repo_root / "tests/golden/toy_ridge/golden.json").read_text())
    stats = RidgeStats.empty(2, 2)
    stats.add(np.array(g["X"]), np.array(g["Y"]))
    sol = solve_ridge(stats, g["lambda"], center=False)
    assert np.allclose(sol.weight, np.array(g["W"]), atol=numerics["fp64"]["ridge_known_w"])


def test_ridge_sklearn(numerics) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 64))
    w_true = rng.standard_normal((64, 3))
    y = x @ w_true
    stats = RidgeStats.empty(64, 3)
    stats.add(x, y)
    sol = solve_ridge(stats, 0.01, center=True)
    sk = Ridge(alpha=0.01, fit_intercept=True).fit(x, y)
    assert np.allclose(sol.weight, sk.coef_.T, atol=numerics["fp64"]["ridge_sklearn"], rtol=1e-5)


def test_centering_equals_explicit_centering(numerics) -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20, 3))
    y = rng.standard_normal((20, 2))
    stats = RidgeStats.empty(3, 2)
    stats.add(x, y)
    xc, yc = x - x.mean(0), y - y.mean(0)
    stats2 = RidgeStats.empty(3, 2)
    stats2.add(xc, yc)
    a = solve_ridge(stats, 0.01, center=True)
    b = solve_ridge(stats2, 0.01, center=False)
    assert np.allclose(a.weight, b.weight, atol=numerics["fp64"]["ridge_toy_intercept"])


def test_svd_fallback_on_ill_conditioned_xtx() -> None:
    x = np.ones((10, 3), dtype=np.float64)
    y = np.arange(10, dtype=np.float64).reshape(10, 1)
    stats = RidgeStats.empty(3, 1)
    stats.add(x, y)
    sol = solve_ridge(stats, 0.0, center=False, cond_threshold=1.0)
    assert sol.used_svd
    assert np.isfinite(sol.weight).all()


def _spd(d: int, seed: int, spectrum: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if spectrum is None:
        spectrum = np.linspace(1.0, 5.0, d)
    return (q * spectrum) @ q.T


def test_torch_solve_matches_numpy_wellconditioned() -> None:
    from kvport.mappers.ridge import _dense_ridge_solve, _dense_ridge_solve_torch

    rng = np.random.default_rng(7)
    a = _spd(24, 1)
    xty = rng.standard_normal((24, 5))
    w_np, cond_np, smin_np, used_np = _dense_ridge_solve(a, xty, COND_SVD)
    w_t, cond_t, smin_t, used_t = _dense_ridge_solve_torch(a, xty, COND_SVD, device="cpu")
    assert isinstance(w_t, np.ndarray) and w_t.dtype == np.float64 and w_t.shape == (24, 5)
    assert not used_np and not used_t
    assert np.allclose(w_np, w_t, rtol=1e-9, atol=1e-11)
    assert cond_t == pytest.approx(cond_np, rel=1e-9)
    assert smin_t == pytest.approx(smin_np, rel=1e-9)


def test_torch_solve_ill_conditioned_uses_pinv() -> None:
    from kvport.mappers.ridge import _dense_ridge_solve_torch

    # Cholesky-factorable but cond above threshold -> spectral pseudo-inverse.
    a = _spd(12, 2, spectrum=np.array([1.0] * 11 + [1e-13]))
    xty = np.random.default_rng(2).standard_normal((12, 3))
    w, cond, smin, used = _dense_ridge_solve_torch(a, xty, cond_threshold=1e6, device="cpu")
    assert used is True
    assert np.isfinite(w).all()
    assert cond > 1e6

    # genuinely non-PD (rank-deficient, lam=0): info != 0 -> still pinv, still finite.
    x = np.ones((10, 3))
    a2 = x.T @ x
    w2, _, _, used2 = _dense_ridge_solve_torch(
        a2, np.arange(30.0).reshape(3, 10), 1.0, device="cpu"
    )
    assert used2 is True and np.isfinite(w2).all()


def test_torch_solve_deterministic() -> None:
    from kvport.mappers.ridge import _dense_ridge_solve_torch

    a = _spd(16, 3)
    xty = np.random.default_rng(3).standard_normal((16, 2))
    r1 = _dense_ridge_solve_torch(a, xty, COND_SVD, device="cpu")
    r2 = _dense_ridge_solve_torch(a, xty, COND_SVD, device="cpu")
    assert np.array_equal(r1[0], r2[0]) and r1[1:] == r2[1:]


def test_ridge_sharding(numerics) -> None:
    from kvport.mappers.ridge import stats_hash

    rng = np.random.default_rng(2)
    x = rng.standard_normal((100, 5))
    y = rng.standard_normal((100, 2))
    full = RidgeStats.empty(5, 2)
    full.add(x, y)
    a, b, c = RidgeStats.empty(5, 2), RidgeStats.empty(5, 2), RidgeStats.empty(5, 2)
    a.add(x[:40], y[:40])
    b.add(x[40:70], y[40:70])
    c.add(x[70:], y[70:])
    a.merge(b)
    a.merge(c)
    assert np.allclose(a.xtx, full.xtx, atol=numerics["fp64"]["stats_shard_reduction"])
    assert np.allclose(a.xty, full.xty, atol=numerics["fp64"]["stats_shard_reduction"])
    assert a.n == full.n
    w_full = solve_ridge(full, 0.01, center=True)
    w_merged = solve_ridge(a, 0.01, center=True)
    assert np.allclose(
        w_full.weight, w_merged.weight, atol=numerics["fp64"]["stats_shard_reduction"]
    )
    d, e, f = RidgeStats.empty(5, 2), RidgeStats.empty(5, 2), RidgeStats.empty(5, 2)
    d.add(x[:40], y[:40])
    e.add(x[40:70], y[40:70])
    f.add(x[70:], y[70:])
    d.merge(e)
    d.merge(f)
    assert stats_hash(d) == stats_hash(a)


def test_accumulator_matches_numpy_fp64() -> None:
    import torch

    rng = np.random.default_rng(3)
    x = rng.standard_normal((32, 8))
    y = rng.standard_normal((32, 4))
    cpu = RidgeStats.empty(8, 4)
    cpu.add(x, y)
    gpuish = RidgeStats.empty(8, 4)
    gpuish.add_torch(torch.tensor(x), torch.tensor(y))
    rel = np.max(np.abs(cpu.xtx - gpuish.xtx) / np.maximum(np.abs(cpu.xtx), 1e-30))
    assert rel <= 1e-10


def test_intercept_policies_hash_separately() -> None:
    from kvport.mappers.ridge import intercept_policy_hash

    assert intercept_policy_hash(fit_intercept=True) != intercept_policy_hash(fit_intercept=False)
    stats = _stats_tiny()
    assert solve_ridge(stats, 0.01, center=True).intercept_policy == "fit"
    assert solve_ridge(stats, 0.01, center=False).intercept_policy == "none"


def _stats_tiny() -> RidgeStats:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((10, 2))
    y = rng.standard_normal((10, 2))
    s = RidgeStats.empty(2, 2)
    s.add(x, y)
    return s


def test_artifact_sha_changes_on_edit(tmp_path) -> None:
    from kvport.mappers.bundle import BundleError

    b = MapperBundle(k=1, feature_layout_hash="abc", lambda_=0.01, transport="endpoint")
    b.add(0, 0, "K", np.eye(4, 4), np.zeros(4))
    b.add(0, 0, "V", np.eye(4, 4), np.zeros(4))
    save_bundle(b, tmp_path / "b")
    man = (tmp_path / "b.json").read_text().replace(b.sha256, "0" * 64)
    (tmp_path / "b.json").write_text(man)
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(tmp_path / "b")
    save_bundle(b, tmp_path / "c")
    with pytest.raises(BundleError, match="layout"):
        load_bundle(tmp_path / "c", expected_layout="other")
    with pytest.raises(BundleError, match="revision"):
        load_bundle(tmp_path / "c", expected_revisions={"qwen": "deadbeef"})


def test_save_bundle_accepts_non_contiguous_column_slice(tmp_path) -> None:
    """Crashed here: w[:, sl] column-slicing is non-contiguous; safetensors refuses it."""
    b = MapperBundle(k=1, feature_layout_hash="abc", lambda_=0.01, transport="endpoint")
    w_full = np.arange(32, dtype=np.float32).reshape(4, 8)
    w_slice = w_full[:, 2:6]
    assert not w_slice.flags["C_CONTIGUOUS"]
    b.add(0, 0, "K", w_slice, np.zeros(4, dtype=np.float32))
    save_bundle(b, tmp_path / "b")
    b2 = load_bundle(tmp_path / "b")
    assert np.array_equal(b2.weights["l0_h0_K"], w_slice)


def test_param_count_formula() -> None:
    assert mapper_param_count(32, 8, 8, 8, 128, 128) == 67_108_864 * 8
    assert mapper_param_count(36, 8, 8, 8, 128, 128) == 75_497_472 * 8


def test_artifact_roundtrip(tmp_path) -> None:
    b = MapperBundle(
        k=1, l_t=2, h_t=8, feature_layout_hash="abc", lambda_=0.01, transport="endpoint"
    )
    b.add(0, 0, "K", np.eye(4, 4), np.zeros(4))
    b.add(0, 0, "V", np.eye(4, 4), np.zeros(4))
    b.add(1, 0, "K", np.eye(4, 4), np.zeros(4))
    b.add(1, 0, "V", np.eye(4, 4), np.zeros(4))
    sha = save_bundle(b, tmp_path / "b")
    b2 = load_bundle(tmp_path / "b")
    assert b2.sha256 == sha
    assert b2.l_t == 2
    b.add(0, 1, "K", np.ones((4, 4)), np.zeros(4))
    sha2 = save_bundle(b, tmp_path / "b2")
    assert sha2 != sha


def test_load_bundle_infers_l_t_from_legacy_manifest(tmp_path) -> None:
    """Volume manifests omitted l_t; transfer must not inject a 0-layer cache."""
    from kvport.mappers.bundle import infer_l_t_from_keys

    b = MapperBundle(k=1, l_t=3, feature_layout_hash="abc", lambda_=0.01, transport="endpoint")
    for layer in range(3):
        b.add(layer, 0, "K", np.eye(2, 2), np.zeros(2))
        b.add(layer, 0, "V", np.eye(2, 2), np.zeros(2))
    save_bundle(b, tmp_path / "legacy")
    man_path = tmp_path / "legacy.json"
    import json

    man = json.loads(man_path.read_text())
    man.pop("l_t", None)
    man.pop("h_t", None)
    man_path.write_text(json.dumps(man, indent=2, sort_keys=True))
    loaded = load_bundle(tmp_path / "legacy")
    assert loaded.l_t == 3
    assert infer_l_t_from_keys(man["keys"]) == 3


def test_save_bundle_column_slice_is_contiguous(tmp_path) -> None:
    """Stores W[:, head_slice]; safetensors rejects non-contiguous tensors."""
    w = np.arange(32, dtype=np.float32).reshape(4, 8)
    sl = slice(0, 4)
    assert not w[:, sl].flags.c_contiguous
    b = MapperBundle(k=1, feature_layout_hash="abc", lambda_=0.01, transport="endpoint")
    b.add(0, 0, "K", w[:, sl], w[0, sl])
    sha = save_bundle(b, tmp_path / "slice")
    b2 = load_bundle(tmp_path / "slice")
    assert b2.sha256 == sha
    assert np.allclose(b2.weights["l0_h0_K"], w[:, sl])
    assert np.allclose(b2.biases["l0_h0_K"], w[0, sl])


def test_lowrank_reconstructs_full_at_full_rank() -> None:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((6, 4))
    a, b = lowrank_factor(w, rank=min(w.shape))
    assert np.allclose(reconstruct_lowrank(a, b), w, atol=1e-6)


def test_top_k_deterministic() -> None:
    r2 = np.array([[0.9, 0.1], [0.8, 0.2], [0.8, 0.9]])
    a = top_k_layers(r2, 2)
    b = top_k_layers(r2, 2)
    assert a == b
    assert r2_score(np.arange(10.0), np.arange(10.0)) == pytest.approx(1.0)

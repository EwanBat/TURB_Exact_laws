import json

import h5py
import numba
import numpy as np
import pytest
from scipy.signal import butter, filtfilt

from exact_laws.el_calc_mod.terms import TERMS
from trajectories.derivation_satellite import divergence_9satellite, gradient_9satellite
from trajectories.laws_components import TrajectoryLawsComputer
from trajectories.preprocess_components.geometry import (
    _compute_tangent_vectors,
    _compute_trajectory_coordinates,
    _get_satellite_offsets,
)
from trajectories.preprocess_components.preprocessor import TrajectoryPreprocessor, param_to_txt
from trajectories.preprocess_components.trajectories import (
    generate_all_trajectory_kwargs_linear_xy,
    trajectory_linear_xy,
)
from trajectories.quantity_components import TrajectoryQuantitiesComputer
from trajectories.terms_components import TrajectoryTermsComputer

C = np.array([0.1, 0.1, 0.2])
TERMS_USED = ["flux_dvdvdv", "flux_dbdbdv", "flux_dvdbdb", "source_dpan"]
FIELDS = (
    "vx vy vz Ibx Iby Ibz Ipperp Ippar Ipm "
    "dxvx dyvx dzvx dxvy dyvy dzvy dxvz dyvz dzvz"
).split()


def random_signals(n_trajectories, n_points):
    rng = np.random.default_rng(0)
    return {name: rng.uniform(0.5, 1.5, (n_trajectories, n_points)) for name in FIELDS}


def twice(signals):
    return {name: np.concatenate((s, s), axis=1) for name, s in signals.items()}


@pytest.mark.parametrize("formation", ["star", "cross"])
def test_9satellite_derivatives_are_exact_on_a_quadratic(formation):
    offsets = _get_satellite_offsets(9, 1.0, {"c": C}, formation)
    assert len({tuple(o) for o in offsets.values()}) == 9
    traj_param = {"gap_satellite": 1.0, "formation": formation}
    # f = x + 2y + 3z + x^2 + y^2 + z^2, gradient (1, 2, 3) at sat_0
    data = {
        sat: {"f": np.full((1, 1), o @ [1, 2, 3] + o @ o), "F": (o * [1, 2, 3] + o**2).reshape(3, 1, 1)}
        for sat, o in offsets.items()
    }
    assert np.allclose(gradient_9satellite(data, "f", traj_param, {"c": C})[:, 0, 0], [1, 2, 3])
    assert np.allclose(divergence_9satellite(data, "F", traj_param, {"c": C}), 6)


@pytest.mark.parametrize("N", [(12, 12, 2), (8, 12, 2)])
def test_linear_xy_covers_each_plane_once(N):
    grid_param = {"N": np.array(N), "c": C}
    t = np.arange(np.lcm(N[0], N[1])) / 1
    paths = []
    for kwargs in generate_all_trajectory_kwargs_linear_xy(N, 1):
        path = trajectory_linear_xy(t, N=N, Ninterp=1, **kwargs)
        tangents = _compute_tangent_vectors(trajectory_linear_xy, t, grid_param, {}, **kwargs)
        ltraj = _compute_trajectory_coordinates(path, grid_param, tangents)
        assert np.allclose(tangents, np.array([1, -1, 0]) / np.sqrt(2))
        assert np.allclose(np.diff(ltraj), 0.1 * np.sqrt(2))
        paths.append(path)
    points = np.concatenate(paths)
    assert len(points) == np.prod(N) == len(np.unique(points, axis=0))


@pytest.mark.parametrize("term", TERMS_USED)
def test_filter_restarts_from_the_original_data_at_each_lag(term):
    n, signals = 32, random_signals(3, 32)
    result = TERMS[term].calc_filter(n, 3, None, **twice(signals))
    for dl in (0, 1, 5, 12, 31):
        b, a = butter(4, 1 / max(dl, 3), btype="low", fs=1)
        # periodic reference: filter many copies of the signal, keep the middle one
        filtered = {k: filtfilt(b, a, np.tile(s, 41), axis=-1)[:, 20 * n:21 * n] for k, s in signals.items()}
        reference = np.asarray(TERMS[term].calc_fourier(**filtered, traj=True))[..., dl]
        assert np.allclose(result[..., dl], reference, atol=1e-8)


@pytest.mark.parametrize("term", TERMS_USED)
def test_filter_does_not_depend_on_the_number_of_threads(term):
    signals = twice(random_signals(20, 64))
    max_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        reference = TERMS[term].calc_filter(64, 20, None, **signals)
    finally:
        numba.set_num_threads(max_threads)
    for _ in range(3):
        assert np.allclose(TERMS[term].calc_filter(64, 20, None, **signals), reference, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("term", TERMS_USED)
def test_measured_signal_is_not_wrapped(term):
    n, signals = 20, random_signals(2, 20)
    result = TERMS[term].calc_incr_traj(n, 2, periodic=False, **twice(signals))
    for dl in (0, 1, 7, 19):
        # one-point signals placed side by side: lag 0 is exactly the pair (t, t + dl)
        pairs = [
            np.asarray(TERMS[term].calc_incr_traj(1, 2, **{
                k: s[:, [t, t + dl]] for k, s in signals.items()
            }))[..., 0]
            for t in range(n - dl)
        ]
        assert np.allclose(result[..., dl], np.mean(pairs, axis=0))


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("term", ["flux_dvdbdb", "source_dpan"])
def test_groups_of_trajectories_do_not_change_the_result(term, periodic):
    n_trajectories, signals = 35, twice(random_signals(35, 12))
    result = TERMS[term].calc_incr_traj(12, n_trajectories, periodic=periodic, **signals)
    for i in range(n_trajectories):
        alone = TERMS[term].calc_incr_traj(12, 1, periodic=periodic, **{k: s[i:i + 1] for k, s in signals.items()})
        assert np.array_equal(result[..., i, :], alone[..., 0, :])


def smooth_fields(N):
    rng = np.random.default_rng(0)
    X = np.meshgrid(*[2 * np.pi * np.arange(n) / n for n in N], indexing="ij")
    fields = {}
    for name in "vx vy vz bx by bz rho ppar pperp".split():
        fields[name] = np.full(N, 2.0)
        for _ in range(6):
            k = rng.integers(-2, 3, 3)
            fields[name] += 0.1 * np.cos(sum(k[i] * X[i] for i in range(3)) + rng.uniform(0, 6.28))
    return fields


def compute_laws(nbsatellite, method, trajectory_method="linear_x", half_lags=False, folder=None):
    N, laws = (12, 12, 10), ["PP98", "ISS22Gyr"]
    pre = TrajectoryPreprocessor(verbose=False)
    pre.grid_param = {"N": np.array(N), "c": C, "L": C * (np.array(N) - 1)}
    pre.dic_datas_3d = smooth_fields(N)
    pre.config = {"nbsatellite": nbsatellite, "gap_satellite": 1.0, "step_traj": 1, "formation": "star"}
    pre.physical_param = {"di": 1.0}
    pre.run_params = {"method": method, "Ninterp": 1, "max_workers": 2, "filter_enabled": False,
                      "half_lags": half_lags}
    pre.laws, pre.terms, pre.quantities, pre.name_output = laws, [], [], "test"
    pre.trajectory_method, pre.trajectory_kwargs_list = trajectory_method, "all"
    config = pre.run()
    params = {k: config[k] for k in ("grid_param", "traj_param", "physical_param")}
    quantities = TrajectoryQuantitiesComputer(**params).extract_and_compute(
        config["dic_datas"], laws=laws, method=method)
    terms = TrajectoryTermsComputer(**params, run_params=pre.run_params).compute_all_terms_for_laws(
        quantities, laws, filename=folder and folder / "terms.h5")
    computer = TrajectoryLawsComputer(**params)
    if folder:
        param_to_txt(**params, laws=laws, filename=folder / "parameters.txt")
    else:
        computer.laws_to_h5 = lambda *args, **kwargs: None
    result = computer.compute_laws_terms(
        terms, laws=laws, method=method, filename=folder and folder / "laws.h5")[0]["sat_0"]
    return result, terms


def mean_laws(*args, **kwargs):
    return {name: value.mean(axis=0) for name, value in compute_laws(*args, **kwargs)[0].items()}


def test_fourier_and_incremental_agree_for_9_satellites():
    incremental, fourier = mean_laws(9, "incremental"), mean_laws(9, "fourier")
    assert set(incremental) == set(fourier) and len(fourier) == 4
    for name in incremental:
        assert np.allclose(incremental[name], fourier[name]), name


@pytest.mark.parametrize("nbsatellite", [4, 9])
def test_linear_xy_gives_finite_laws(nbsatellite):
    result = mean_laws(nbsatellite, "incremental", "linear_xy")
    assert len(result) == 4 and all(np.isfinite(v).all() for v in result.values())


@pytest.mark.parametrize("half_lags", [False, True])
def test_saved_files(tmp_path, half_lags):
    laws, terms = compute_laws(4, "incremental", half_lags=half_lags, folder=tmp_path)
    n_lags = 7 if half_lags else 12
    with h5py.File(tmp_path / "laws.h5") as f, h5py.File(tmp_path / "terms.h5") as g:
        for saved, computed in ((f["law_terms/sat_0"], laws), (g["sat_2"], terms["sat_2"])):
            assert set(saved) == set(computed)
            for name in saved:
                assert saved[name].dtype == np.float32 and saved[name].shape[-1] == n_lags
                assert np.allclose(saved[name], computed[name][..., :n_lags], rtol=1e-6, atol=0)
        assert ("warning" in f.attrs) == ("warning" in g.attrs) == half_lags
    traj_param = json.loads((tmp_path / "parameters.txt").read_text())["traj_param"]
    assert "trajectories_list" not in traj_param and "tangents_list" not in traj_param
    assert np.allclose(traj_param["ltraj_list"], 0.1 * np.arange(12)[None])

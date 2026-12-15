"""
tests/test_helicalring.py

The parametric solver's helicalring model: the library's HelicalRing radDist
(a field line with a Gaussian cross-section about it at every angle, and a
decay for each direction along the field) fitted directly through the
geometry matrix. Its line moves at every trial of a fit, so it is traced from
a table of the field (fieldline_tracer.FieldTable) and its emissivity is put
straight onto the voxels (radDist.HelicalRingOnGrid).
"""

import contextlib
import io

import numpy as np
import pytest

import emis3d.radDist as RD
from emis3d import mock
from emis3d.fieldline_tracer import FieldTable, trace_many
from emis3d.parametric import MODELS, NEEDS_EQUILIBRIUM, CompositeFit, ParametricFit, comparison_table
from emis3d.run_config import RunConfig
from emis3d.tokamak import Tokamak
from emis3d.workspace import Workspace
from test_parametric import BASE, matrix_for, rings, synthetic_G  # noqa: F401 (rings is a fixture)
from test_parametric import RUN as MINIMAL

RUN = {**MINIMAL, "solver": "parametric"}
TRUE = {"startR": 1.95, "startZ": 0.10, "sigma_R": 1.6, "sigma_z": 0.12, "decay": 0.15, "decay_cw": 0.9}


@pytest.fixture(scope="module")
def tok(rings):  # noqa: F811
    tmp, _, _ = rings
    ws = Workspace.resolve(workspace=tmp, env={}, user_config=tmp / "none.yaml")
    return Tokamak(tokamakName="MOCK", mode="Analysis", eqFileName=mock.EQ_FILE, workspace=ws)


@pytest.fixture(scope="module")
def setup(rings, tmp_path_factory):  # noqa: F811
    """A synthetic matrix on MOCK's wall (5 cm, 36 sectors), saved so the template can find its grid, and a helicalring template."""
    _, truth, _ = rings
    G = synthetic_G(truth, n_channels=60)
    path = G.save(tmp_path_factory.mktemp("matrix") / "fine.npz")
    return G, template_for(str(path))


def template_for(matrix_path, **settings):
    with contextlib.redirect_stdout(io.StringIO()):
        return RD.HelicalRingOnGrid(config={**BASE, "distType": "HelicalRingOnGrid", "eqFileName": mock.EQ_FILE, "matrixPath": matrix_path,
                                            "startR": 1.9, "startZ": 0.0, "sigma_R": 1.0, "sigma_z": 0.1, "numTransits": 1, **settings})


def field(template, G, **values):
    """The template's emissivity on G's voxels [n_r, n_phi, n_z], from a known state with `values` on top."""
    template.info.update({"startR": 1.9, "startZ": 0.0, "sigma_R": 1.0, "sigma_z": 0.1, "numTransits": 1, "decay": 0.0, "decay_cw": None,
                          "phi_source": None, **values})
    g = G.grid
    return template.voxel_emissivity(G).reshape(g.n_r, g.n_phi, g.n_z)


# ---------------------------------------------------------------------------
# The tabulated tracer
# ---------------------------------------------------------------------------

def table_for(tok):
    wall = tok.wall
    return FieldTable(tok.gfile, (wall["minr"], wall["maxr"]), (wall["minz"], wall["maxz"]), inside=tok._inside_tokamak)


@pytest.mark.parametrize("start", [(2.0, 0.2), (1.9, 0.0), (1.5, -0.4)])
@pytest.mark.parametrize("direction", [1, -1])
def test_the_table_traces_the_lines_the_integrator_does(tok, start, direction):
    travelled, R, Z = table_for(tok).trace(*start, direction, 2.0, steps_per_turn=360)
    ref = trace_many(tok.gfile, [start[0]], [start[1]], 0.3, NumTor=travelled.size, NumTransits=2.0 * direction)
    assert np.allclose(travelled, direction * (ref["phi"] - 0.3))                # the same angles (the equilibrium is axisymmetric: any start angle)
    assert np.isfinite(R).all() and (R[0], Z[0]) == start
    assert np.hypot(R - ref["R"][0], Z - ref["z"][0]).max() < 5e-4              # half a millimetre after two turns


def test_a_line_stops_where_it_leaves_the_vessel(tok):
    table = table_for(tok)
    travelled, R, Z = table.trace(2.25, 0.0, 1, 2.0)                             # in the scrape-off layer: it reaches the wall
    n = int(np.isfinite(R).sum())
    assert 0 < n < R.size and np.isnan(R[n:]).all() and np.isnan(Z[n:]).all()
    assert tok._inside_tokamak(np.column_stack([R[:n], Z[:n]])).all()
    _, R, Z = table.trace(5.0, 0.0, 1, 1.0)                                      # outside from the start
    assert np.isnan(R).all() and np.isnan(Z).all()
    with pytest.raises(ValueError, match="does not overlap the equilibrium's grid"):
        FieldTable(tok.gfile, (10.0, 11.0), (0.0, 1.0))


# ---------------------------------------------------------------------------
# The structure on the grid
# ---------------------------------------------------------------------------

def test_the_library_class_and_the_grid_share_one_cross_section():
    # The formula as the HelicalRing class had it, written out
    R, z, flR, flZ, sR, sz, R0 = np.array([1.9, 2.05, 1.6]), np.array([0.1, 0.3, -0.2]), 2.0, 0.25, 1.7, 0.11, 1.7
    u = np.array([flR - R0, flZ / 3.0])
    u /= np.hypot(*u)
    par = (R - flR) * u[0] + (z - flZ) * u[1]
    perp = -(R - flR) * u[1] + (z - flZ) * u[0]
    expected = np.exp(-0.5 * perp**2 / (sz * sR) ** 2) * np.exp(-0.5 * par**2 / sz**2) / (2.0 * np.pi * sR * sz**2)
    assert np.allclose(RD.helical_ring_section(R, z, flR, flZ, sR, sz, R0), expected, rtol=1e-12)
    assert RD.HELICAL_RING_VERTICAL_EXTENT == 3.0


def test_the_grid_holds_that_cross_section_about_the_line_at_every_angle(setup, tok):
    G, template = setup
    g = G.grid
    values = {"startR": 2.0, "startZ": 0.15, "sigma_R": 1.5, "sigma_z": 0.1, "numTransits": 1}     # wide: a voxel's mean is its centre's value
    eps = field(template, G, **values)
    inside = G.inside_wall.reshape(g.n_r, g.n_phi, g.n_z)
    RR, ZZ = np.meshgrid(g.r_centers, g.z_centers, indexing="ij")
    R0 = tok.info["MACHINE"]["majorRadius"]
    phi0 = np.deg2rad(225.0)
    expected = np.zeros_like(eps)
    for direction in (1, -1):
        ref = trace_many(tok.gfile, [2.0], [0.15], 0.0, NumTor=2001, NumTransits=float(direction))
        delta = (direction * (g.phi_centers - phi0)) % (2.0 * np.pi)
        flR, flZ = np.interp(delta, direction * ref["phi"], ref["R"][0]), np.interp(delta, direction * ref["phi"], ref["z"][0])
        for k in range(g.n_phi):
            expected[:, k, :] += RD.helical_ring_section(RR, ZZ, flR[k], flZ[k], 1.5, 0.1, R0)
    expected[~inside] = 0.0
    assert np.abs(eps - expected).max() < 0.02 * expected.max()                  # (the mean over a 5 cm voxel against its centre: within 2%)
    assert eps[~inside].max() == 0.0 and eps.min() >= 0.0
    # --- the line moves around the poloidal plane with the toroidal angle
    peaks = [np.unravel_index(np.argmax(eps[:, k, :]), (g.n_r, g.n_z)) for k in range(g.n_phi)]
    assert len(set(peaks)) > g.n_phi // 3


def test_each_direction_has_its_own_decay(setup):
    G, template = setup
    g = G.grid
    values = {"startR": 2.0, "startZ": 0.15, "sigma_R": 1.5, "sigma_z": 0.1}
    flat = field(template, G, **values).sum(axis=(0, 2))
    both = field(template, G, **values, decay=0.5).sum(axis=(0, 2))             # without decay_cw both directions take decay
    two = field(template, G, **values, decay=0.5, decay_cw=0.5).sum(axis=(0, 2))
    assert np.allclose(both, two)
    asym = field(template, G, **values, decay=0.1, decay_cw=2.0).sum(axis=(0, 2))
    ahead = (g.phi_centers - np.deg2rad(225.0)) % (2.0 * np.pi)                 # the angle travelled counter-clockwise to each sector
    k_ccw, k_cw = int(np.argmin(np.abs(ahead - 1.0))), int(np.argmin(np.abs(ahead - (2.0 * np.pi - 1.0))))   # one radian either way
    # one turn each way: every sector has the counter-clockwise pass at `ahead` and the clockwise one at 2 pi - ahead
    for k in (k_ccw, k_cw):
        d = ahead[k]
        want = 0.5 * flat[k] * (np.exp(-0.1 * d**2) + np.exp(-2.0 * (2.0 * np.pi - d) ** 2))
        assert asym[k] == pytest.approx(want, rel=0.02)
    assert asym[k_ccw] > 5.0 * asym[k_cw]                                        # it reaches further counter-clockwise


def test_later_turns_carry_on_from_the_first(setup):
    G, template = setup
    values = {"startR": 2.0, "startZ": 0.15, "sigma_R": 1.5, "sigma_z": 0.1}
    one = field(template, G, **values, numTransits=1)
    two = field(template, G, **values, numTransits=2)
    assert two.sum() == pytest.approx(2.0 * one.sum(), rel=0.02) and not np.allclose(two, 2.0 * one)   # the second turn lies elsewhere on the surface
    decayed = field(template, G, **values, numTransits=2, decay=0.3, decay_cw=0.3)
    assert one.sum() * np.exp(-0.3 * (2 * np.pi) ** 2) < decayed.sum() < field(template, G, **values, numTransits=1, decay=0.3, decay_cw=0.3).sum() * 1.01


def test_the_source_plane_turns_the_whole_structure(setup):
    G, template = setup
    g = G.grid
    values = {"startR": 2.0, "startZ": 0.15, "sigma_R": 1.5, "sigma_z": 0.1, "decay": 0.4, "decay_cw": 1.0}
    at_injector = field(template, G, **values)
    assert np.allclose(field(template, G, **values, phi_source=225.0), at_injector)
    step = 360.0 / g.n_phi
    turned = field(template, G, **values, phi_source=225.0 + 3 * step)          # whole sectors: the same field, three sectors on
    assert np.allclose(turned, np.roll(at_injector, 3, axis=1), atol=1e-9 * at_injector.max())


def test_narrow_structures_are_averaged_over_the_voxel(setup):
    G, template = setup
    g = G.grid
    cell = np.diff(g.r_edges).mean() * np.diff(g.z_edges).mean()
    power = lambda sz: (field(template, G, startR=1.9, startZ=0.0, sigma_R=1.0, sigma_z=sz, numTransits=1)[:, 0, :] * cell).sum()  # noqa: E731
    # the cross-section integrates to one for any width (two passes in a sector); a 2 cm one sampled at 5 cm voxel centres would not
    assert power(0.02) == pytest.approx(2.0, rel=0.1) and power(0.15) == pytest.approx(2.0, rel=0.05)
    with pytest.raises(ValueError, match="sigma_R and sigma_z must be positive"):
        field(template, G, sigma_z=0.0)


def test_the_line_is_traced_once_for_a_start_point(setup, monkeypatch):
    G, template = setup
    field(template, G, startR=1.8, startZ=0.1)
    traced = []
    real = template._table.trace
    monkeypatch.setattr(template._table, "trace", lambda *a, **k: traced.append(a) or real(*a, **k))
    field(template, G, startR=1.8, startZ=0.1, decay=0.3, sigma_z=0.2)          # the same start: the decays and widths need no new line
    assert traced == []
    field(template, G, startR=1.85, startZ=0.1)
    assert len(traced) == 2                                                     # one each way


def test_it_can_be_evaluated_off_the_grid_and_rebuilt_from_its_settings(setup):
    G, template = setup
    g = G.grid
    eps = field(template, G, startR=2.0, startZ=0.15, sigma_R=1.5, sigma_z=0.1, decay=0.2)
    i, k, j = np.unravel_index(np.argmax(eps), eps.shape)
    got = template._evaluate(np.array([g.r_centers[i]]), np.array([g.z_centers[j]]), np.array([g.phi_centers[k]]), "helicalRing")["helicalRing"]
    assert got[0] == pytest.approx(eps[i, k, j])
    with contextlib.redirect_stdout(io.StringIO()):
        again = RD.from_info(dict(template.info))
    assert isinstance(again, RD.HelicalRingOnGrid) and np.allclose(again.voxel_emissivity(G).reshape(eps.shape), eps)
    with pytest.raises(ValueError, match="needs an equilibrium"):
        RD.HelicalRingOnGrid(config={**BASE, "distType": "HelicalRingOnGrid", "eqFileName": None})


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def test_the_model_is_listed_with_its_parameters():
    spec = MODELS["helicalring"]
    assert list(spec["params"]) == ["startR", "startZ", "sigma_R", "sigma_z", "decay_cw"]
    assert spec["field_aligned"] and spec["traced"] and "helicalring" in NEEDS_EQUILIBRIUM
    assert [m for m, s in MODELS.items() if s.get("traced")] == ["helicalring"]   # the others use the field-line mapping


def test_run_config_takes_it_with_an_equilibrium():
    cfg = RunConfig.from_dict({**RUN, "parametric": {"models": ["helicalring"], "equilibrium": mock.EQ_FILE,
                                                     "bounds": {"helicalring": {"sigma_R": [0.5, 3.0], "decay_cw": [0.0, 2.0]}}}})
    assert cfg.parametric["models"] == ["helicalring"]
    with pytest.raises(ValueError, match="parametric.equilibrium .* is required for the helicalring model"):
        RunConfig.from_dict({**RUN, "parametric": {"models": ["helicalring"]}})
    with pytest.raises(ValueError, match="names \\['sigmaKernel'\\], which the helicalring model does not have"):
        RunConfig.from_dict({**RUN, "parametric": {"models": ["helicalring"], "equilibrium": mock.EQ_FILE, "bounds": {"helicalring": {"sigmaKernel": [0.01, 0.1]}}}})


def test_both_decays_are_fitted_within_the_decay_s_bounds(setup):
    G, template = setup
    data = {t: (1.0, 1.0) for t in G.channels}
    fit = ParametricFit("helicalring", template, [G], data, "exponential", 225.0, b_bounds=(0.0, 1.5))
    assert fit.names == ["startR", "startZ", "sigma_R", "sigma_z", "decay_cw", "decay"]
    assert fit.bounds["decay"] == (0.0, 1.5) and fit.bounds["decay_cw"] == (0.0, 1.5)        # bounds.b, for both
    assert fit.bounds["sigma_R"] == (0.2, 5.0) and fit.fixed["phi_source"] == 225.0 and not fit.has_decay
    own = ParametricFit("helicalring", template, [G], data, "exponential", 225.0, b_bounds=(0.0, 1.5), bounds={"decay_cw": (0.0, 4.0)})
    assert own.bounds["decay_cw"] == (0.0, 4.0) and own.bounds["decay"] == (0.0, 1.5)
    turned = ParametricFit("helicalring", template, [G], data, "exponential", 225.0, vary_peak=True, peak_shift_max_degrees=45.0)
    assert turned.bounds["phi_source"] == (180.0, 270.0)                         # its source plane is fitted like the other field-aligned models'


def test_the_fit_recovers_a_helical_ring_and_its_two_decays(setup):
    G, template = setup
    probe = ParametricFit("helicalring", template, [G], {t: (1.0, 1.0) for t in G.channels}, "constant", 225.0)
    signal = probe.model_signals(G, TRUE)
    rng = np.random.default_rng(3)
    sigma = 0.02 * signal.max() + 0.02 * signal
    data = {t: (float(s + e * rng.normal()), float(e)) for t, s, e in zip(G.channels, signal, sigma, strict=True)}
    fit = ParametricFit("helicalring", template, [G], data, "constant", 225.0, bounds={"startR": (1.6, 2.2), "startZ": (-0.4, 0.4)}, b_bounds=(0.0, 3.0))
    result = fit.search(seed=0, maxiter=40)
    assert result.chi2 / result.n_data < 2.0
    assert result.values["startR"] == pytest.approx(TRUE["startR"], abs=0.03) and result.values["startZ"] == pytest.approx(TRUE["startZ"], abs=0.03)
    assert result.values["sigma_z"] == pytest.approx(TRUE["sigma_z"], rel=0.2) and result.values["sigma_R"] == pytest.approx(TRUE["sigma_R"], rel=0.3)
    assert result.values["decay"] == pytest.approx(TRUE["decay"], abs=0.1) and result.values["decay_cw"] == pytest.approx(TRUE["decay_cw"], abs=0.3)
    assert result.values["decay_cw"] > 3.0 * result.values["decay"]             # which side it reaches further on
    assert result.n_params == 7                                                 # four of shape, two decays, the amplitude
    # --- the toroidal profile is the asymmetric one
    profile = fit.sector_profile(G, result.values)
    ahead = (G.grid.phi_centers - np.deg2rad(225.0)) % (2.0 * np.pi)
    assert profile[np.argmin(np.abs(ahead - 1.2))] > 2.0 * profile[np.argmin(np.abs(ahead - (2.0 * np.pi - 1.2)))]


def test_it_is_a_component_of_a_composite_with_its_clockwise_decay(setup, rings):  # noqa: F811
    G, template = setup
    _, _, ring = rings
    data = {t: (1.0, 1.0) for t in G.channels}
    comps = [("core", "ring", ring, None, None), ("line", "helicalring", template, {"sigma_z": (0.05, 0.3)}, None)]
    shared = CompositeFit("ring_line", comps, [G], data, "exponential", 225.0, shared_toroidal=True, b_bounds=(0.0, 1.5))
    assert "line_decay_cw" in shared.names and shared.bounds["line_decay_cw"] == (0.0, 1.5) and "decay" in shared.names
    own = CompositeFit("ring_line", comps, [G], data, "exponential", 225.0, shared_toroidal=False, b_bounds=(0.0, 1.5))
    assert {"line_decay", "line_decay_cw", "core_b"} <= set(own.names) and own.bounds["line_sigma_z"] == (0.05, 0.3)
    mid = {n: 0.5 * (lo + hi) for n, (lo, hi) in own.bounds.items()}
    columns = own.voxel_columns(G, {**mid, "line_decay": 0.1, "line_decay_cw": 1.2})
    assert len(columns) == 2 and template.info["decay"] == 0.1 and template.info["decay_cw"] == 1.2
    line = columns[1].reshape(G.grid.n_r, G.grid.n_phi, G.grid.n_z).sum(axis=(0, 2))
    ahead = (G.grid.phi_centers - np.deg2rad(225.0)) % (2.0 * np.pi)
    assert line[np.argmin(np.abs(ahead - 1.0))] > 2.0 * line[np.argmin(np.abs(ahead - (2.0 * np.pi - 1.0)))]


def test_a_long_model_name_keeps_the_table_s_columns():
    from emis3d.parametric import ParametricResult

    rows = [ParametricResult(model="ring", values={"a": 1.0}, stderr={}, chi2=10.0, n_data=10, aic=5.0, n_params=3),
            ParametricResult(model="helicalring", values={"a": 1.0}, stderr={}, chi2=30.0, n_data=10, aic=9.0, n_params=7, at_bounds=["decay at its upper bound 1.5"])]
    table = comparison_table(rows).splitlines()
    assert table[0].index("chi2/N") == table[1].index("   1.00") + 1 == table[2].index("   3.00") + 1
    assert table[1].startswith("ring        ") and table[2].startswith("helicalring ") and table[3].index("! at bounds") == table[0].index("parameters")


def test_a_run_fits_it_without_a_field_line_mapping(rings, tmp_path):  # noqa: F811
    from emis3d.emis3D import Emis3D
    from emis3d.geometry import matrix_path
    from test_calibration import write_workspace

    run = write_workspace(tmp_path, tstart=10.0, radDistDirectories_LocIndependent=[], solver="parametric", scale_def="constant",
                          parametric={"models": ["helicalring", "ring"], "matrices": ["low"], "equilibrium": mock.EQ_FILE, "maxiter": 4, "transits": 2,
                                      "bounds": {"helicalring": {"startR": [1.6, 2.1], "startZ": [-0.3, 0.3]}, "ring": {"startR": [1.6, 2.1], "startZ": [-0.3, 0.3]}}})
    ws = Workspace.resolve(workspace=tmp_path, env={}, user_config=tmp_path / "none.yaml")
    matrix_for(rings).save(matrix_path(ws, "MOCK", "low"))
    e = Emis3D(runConfigName=str(run))
    e._build_parametric_mappings()
    e._perform_fits()
    best = e.bestFits[10.0]
    assert {r.model for r in best["parametric_models"]} == {"helicalring", "ring"}
    assert not list(tmp_path.rglob("*map*.npz"))                                 # no mapping was built for it
    ring = next(r for r in best["parametric_models"] if r.model == "helicalring")
    assert {"decay", "decay_cw"} <= set(ring.values) and ring.n_params == 7
    assert e._parametric_setup(10.0, only=["helicalring"]).templates["helicalring"].info["numTransits"] == 2   # parametric.transits
    assert np.isfinite(best["radiation_distribution"]["toroidal_peaking_factor"])


def test_tools_that_draw_a_model_s_source_can_draw_it(setup):
    from types import SimpleNamespace

    from emis3d.parametric import default_bounds

    G, template = setup
    template.info.update(startR=1.9, startZ=0.2, sigma_R=2.0, sigma_z=0.1)
    plane = SimpleNamespace(pixel_R=np.array([1.9, 1.9, 2.3]), pixel_z=np.array([0.2, 0.3, 0.2]))
    source = template.source_on(plane)
    assert source[0] == pytest.approx(1.0) and 0.0 < source[1] < 1.0 and 0.0 < source[2] < 1.0       # peak 1 at the start point
    assert default_bounds(template)["decay_cw"] == (0.0, 10.0)                  # so its bounds can be listed without a fit


@pytest.mark.cherab
def test_it_is_the_library_s_helical_ring(setup):
    # The library's class traces its line when it is built (its own tracer) and is evaluated point by point
    G, template = setup
    g = G.grid
    shape = {"startR": 2.0, "startZ": 0.15, "sigma_R": 1.5, "sigma_z": 0.1}
    with contextlib.redirect_stdout(io.StringIO()):
        library = RD.HelicalRing(startR=shape["startR"], startZ=shape["startZ"],
                                 config={**BASE, "distType": "HelicalRing", "eqFileName": mock.EQ_FILE, "numBins": 36, "sigma_R": 1.5, "sigma_z": 0.1,
                                         "numTransists": 2.0})
    assert library.info["emissionNames"] == ["counterClock_rev0", "counterClock_rev1", "clockwise_rev0", "clockwise_rev1"]
    RR, ZZ = np.meshgrid(g.r_centers, g.z_centers, indexing="ij")
    inside = G.inside_wall.reshape(g.n_r, g.n_phi, g.n_z)

    def library_field(names):
        out = np.zeros((g.n_r, g.n_phi, g.n_z))
        for k, phi in enumerate(g.phi_centers):
            for name in names:
                out[:, k, :] += np.asarray(library._evaluate(RR.ravel(), ZZ.ravel(), np.array([phi]), name)[name]).reshape(RR.shape)
        out[~inside] = 0.0
        return out

    everything = library_field(library.info["emissionNames"])
    ours = field(template, G, **shape, numTransits=2)
    assert np.abs(ours - everything).max() < 0.03 * everything.max()             # (a voxel's mean against its centre's value)
    # --- decay is the library's counter-clockwise direction, decay_cw its clockwise one
    counter = library_field([n for n in library.info["emissionNames"] if n.startswith("counterClock")])
    one_way = field(template, G, **shape, numTransits=2, decay_cw=200.0)
    away = np.abs((g.phi_centers - np.deg2rad(225.0) + np.pi) % (2.0 * np.pi) - np.pi) > 0.5
    assert np.abs(one_way - counter)[:, away, :].max() < 0.03 * counter.max()


def test_a_fit_evaluates_only_the_sectors_the_cameras_see(setup, rings):  # noqa: F811
    import scipy.sparse as sp

    from emis3d.geometry import GeometryMatrix

    G, template = setup
    g = G.grid
    assert G.seen_sectors().all()                                               # the synthetic matrix's channels see everywhere
    # --- cameras that see two sectors of the 36
    keep = np.isin(G.sector_of_voxel(), [4, 20])
    rows = sp.csr_matrix(G.rows.multiply(keep[None, :]))
    rows.eliminate_zeros()
    few = GeometryMatrix(machine="MOCK", grid=g, rows=rows, cameras=G.cameras, channels=G.channels,
                         camera_of_row=G.camera_of_row, etendues=G.etendues, inside_wall=G.inside_wall, samples=1)
    assert np.flatnonzero(few.seen_sectors()).tolist() == [4, 20]
    template.info.update(startR=2.0, startZ=0.15, sigma_R=1.5, sigma_z=0.1, decay=0.2, decay_cw=0.6, numTransits=1, phi_source=None)
    seen = few.emissivity_on_grid(template, "helicalRing").reshape(g.n_r, g.n_phi, g.n_z)
    whole = few.emissivity_on_grid(template, "helicalRing", only_seen=False).reshape(g.n_r, g.n_phi, g.n_z)   # as the radiated power needs it
    filled = np.flatnonzero(seen.sum(axis=(0, 2)) > 0).tolist()
    assert filled == [4, 20] and np.array_equal(seen[:, [4, 20], :], whole[:, [4, 20], :]) and (whole.sum(axis=(0, 2)) > 0).sum() > 30
    assert np.allclose(few.signals(seen.ravel()), few.signals(whole.ravel()), rtol=1e-12, atol=0.0)   # the signals are the same

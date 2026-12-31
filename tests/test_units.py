"""Fast checks that need no models."""
from math import lgamma, log
from pathlib import Path

import healpy as hp
import numpy as np
import pytest
import torch
from astropy.table import Table

import decima

from decima.distance import BJ_DEFAULT_PARAMS, _bj_ggd_table, bailer_jones, bj_prior_params
from decima.extinction import F19_BPRP, FixedLaw, PolynomialLaw, SS2018, get_law
from decima.io import build_inputs, read_table
from decima.io import parallax_zero_point
from decima.pipeline import Config, failed_stars, percentiles, summary_table

XIANG_COLUMNS = {
    "id": "GAIAEDR3_SOURCE_ID_1", "ra": "RAJ2000", "dec": "DEJ2000",
    "G": "GAIA_G", "BP": "GAIA_BP", "RP": "GAIA_RP", "G_error": "E_GAIA_G", "BP_error": "E_GAIA_BP",
    "RP_error": "E_GAIA_RP", "J": "TWOMASS_J", "H": "TWOMASS_H", "Ks": "TWOMASS_K", "J_error": "j_msigcom",
    "H_error": "h_msigcom", "Ks_error": "ks_msigcom", "parallax": "PARALLAX", "parallax_error": "E_PARALLAX",
    "teff": "TEFF", "teff_error": "E_TEFF", "logg": "LOGG", "logg_error": "E_LOGG", "feh": "FEH", "feh_error": "E_FEH",
    "alpha_fe": "ALPHA_FE", "alpha_fe_error": "E_ALPHA_FE",
}
ROWS = Table({"teff": [5800.0, 6000.0, 5500.0], "teff_error": [80.0, 80.0, 80.0], "feh": [0.0, -0.3, np.nan],
              "feh_error": [0.05] * 3, "parallax": [2.0, 1.0, 1.5], "parallax_error": [0.02, 0.0, 0.02],
              "Ks": [9.0, 10.0, 11.0], "Ks_error": [0.02, np.nan, 0.02], "ra": [10.0, 200.0, 300.0],
              "dec": [-20.0, 40.0, np.nan], "BP": [11.0, 12.0, 13.0], "BP_error": [0.001, 0.001, 0.001]})


def test_custom_laws_reproduce_builtins():
    shape = (2, 3)
    iso = {"BP": torch.rand(6) + 1.0, "RP": torch.rand(6)}
    A0 = torch.rand(shape)
    bands = ["G", "Ks"]
    for law, custom in ((get_law("SS2018"), FixedLaw(SS2018)), (get_law("F19"), PolynomialLaw(F19_BPRP))):
        for a, b in zip(law(bands, iso, shape, "cpu", A0=A0), custom(bands, iso, shape, "cpu", A0=A0)):
            assert torch.equal(a, b)


def test_config_json_roundtrip_with_custom_law():
    cfg = Config(bands=("J", "H", "Ks"), extinction=FixedLaw({"J": 0.7, "H": 0.4, "Ks": 0.2}, grey=0.01),
                 mixture_alpha=0.3)
    back = Config.from_json(cfg.to_json())
    assert back.to_json() == cfg.to_json() and back.law().R == {"J": 0.7, "H": 0.4, "Ks": 0.2}
    assert Config.from_json(Config(extinction=get_law("F19_TEFF")).to_json()).law().x == "teff"


def test_bands_need_ks():
    with pytest.raises(ValueError):
        Config(bands=("G", "BP"))


@pytest.mark.parametrize("ext", ["csv", "ecsv", "fits"])
def test_read_formats_and_column_map(tmp_path, ext):
    t = ROWS.copy()
    t.rename_column("teff", "TEFF")
    t["unused"] = 1
    t.write(tmp_path / f"s.{ext}")
    got = read_table(tmp_path / f"s.{ext}", {"teff": "TEFF"})
    assert "teff" in got.colnames and "unused" not in got.colnames
    assert np.allclose(got["teff"], ROWS["teff"])


def test_build_inputs_rejects_and_fills():
    inputs, rejected = build_inputs(ROWS, Config(bands=("BP", "Ks"), pseudo_mag_inflate=False))
    assert list(rejected["row"]) == [1, 2] and list(rejected["reason"]) == ["parallax_error <= 0", "no feh"]
    assert len(inputs) == 1 and inputs.x_obs[0, 1] == 0.0 and np.isclose(inputs.x_obs_err[0, 1], 0.2)
    assert inputs.m_stds[0, 0] == pytest.approx(0.02) # BP error floored
    assert not inputs.pseudo_mag_inflated.any() and not inputs.zero_point_applied.any()


def test_bj_override_and_lookup():
    t = ROWS[:1].copy()
    inputs, _ = build_inputs(t, Config())
    L, a, b = bj_prior_params([10.0], [-20.0])
    assert inputs.L[0] == L[0] and inputs.alpha[0] == a[0]
    t["L"], t["alpha"], t["beta"] = [500.0], [1.5], [3.0]
    inputs, _ = build_inputs(t, Config())
    assert (inputs.L[0], inputs.alpha[0], inputs.beta[0]) == (500.0, 1.5, 3.0)


def test_bj_table_lookup_and_ggd():
    # exact equatorial pixel centres map back to their own pixel's parameters; no position -> the default
    ra, dec = hp.pix2ang(32, np.arange(12288), nest=True, lonlat=True)
    got = np.stack([x.numpy() for x in bj_prior_params(ra, dec)], 1)
    assert np.allclose(got, _bj_ggd_table(), rtol=1e-6)
    assert [x.item() for x in bj_prior_params([np.nan], [10.0])] == list(BJ_DEFAULT_PARAMS)
    # GGD log_prob matches the closed form, including an extreme pixel
    for L, a, b in [(1000.0, 1.0, 2.0), (2.5e-6, 0.19, 7.1), (620.0, 0.79, 5.7)]:
        for r in (50.0, 500.0, 5000.0):
            want = log(a) - lgamma((b + 1) / a) - (b + 1) * log(L) + b * log(r) - (r / L) ** a
            assert abs(bailer_jones(L, a, b).log_prob(torch.tensor(r)).item() - want) < 1e-3


def test_mixture_fraction_must_be_whole():
    Config(mixture_alpha=0.3, n_theta=10)
    with pytest.raises(ValueError):
        Config(mixture_alpha=0.05, n_theta=10)


def test_stars_without_position_rejected():
    t = ROWS[:1].copy()
    t["ra"], t["dec"] = [np.nan], [np.nan]
    inputs, rejected = build_inputs(t, Config())
    assert len(inputs) == 0 and list(rejected["reason"]) == ["no ra, dec (or L, alpha, beta)"]
    t["L"], t["alpha"], t["beta"] = [500.0], [1.5], [3.0]  # a per-star prior is enough
    inputs, _ = build_inputs(t, Config())
    assert len(inputs) == 1


def test_failed_stars():
    rng = np.random.default_rng(0)
    age = rng.uniform(1, 10, (3, 100))
    age[1] = 5.0                # collapsed: p16 == p50 == p84
    age[2, :60] = 3.0           # collapsed on one side
    assert list(failed_stars(age, np.array([False, False, False]))) == [False, True, True]
    assert list(failed_stars(age[:1], np.array([True]))) == [True]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_percentiles_match_numpy_bit_for_bit(device):
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 8000):
        q = rng.normal(size=(20, n, 3)) * 10 ** rng.uniform(-3, 4, size=(20, 1, 3))
        q[:5] = np.round(q[:5]) # ties
        q[7, rng.integers(0, n), 1] = np.nan
        q[8, :, 2] = 3.0
        for pcts in ((5, 16, 50, 84, 95), (0, 2.5, 50, 97.5, 100), (33.3,)):
            assert np.array_equal(percentiles(q, pcts, device), np.percentile(q, pcts, axis=1), equal_nan=True)


def test_summary_meta_roundtrip(tmp_path):
    cfg = Config(bands=("J", "Ks"))
    n, n_q = 2, 7
    res = {"ids": np.arange(n), "percentiles": np.zeros((n, len(cfg.percentiles), n_q), np.float32),
           "band_used": np.ones((n, 2), bool), "band_err_missing": np.zeros((n, 2), bool),
           **{k: np.zeros(n) for k in ("failed", "uniform_fallback", "ess_frac", "ess_norm_stage1", "frac_valid_samples_pre",
                                       "frac_colour_clipped", "n_negative_extinction", "par_valid", "pseudo_mag_inflated",
                                       "zero_point_applied")}}
    t = summary_table(res, cfg)
    assert "feh_init_p50" in t.colnames and "failed" in t.colnames
    for ext in ("fits", "ecsv"):
        t.write(tmp_path / f"s.{ext}")
        back = Table.read(tmp_path / f"s.{ext}")
        assert Config.from_json(back.meta["CONFIG"]).to_json() == cfg.to_json()
        assert back.meta["DECIMA"] == decima.__version__


def test_parallax_zero_point():
    zpt = pytest.importorskip("zero_point.zpt")
    zpt.load_tables()
    # a 5-parameter and a 6-parameter solution, then one outside the recipe (3-parameter): NaN
    g, nu, pc, lat, sol = [15.0, 17.0, 15.0], [1.5, np.nan, 1.5], [np.nan, 1.45, np.nan], [10.0, -30.0, 10.0], [31, 95, 3]
    got = parallax_zero_point(g, nu, pc, lat, sol)
    a = lambda *v: np.array(v)  # the package needs arrays under numpy 2
    want = zpt.get_zpt(a(15.0, 17.0), a(1.5, 1.5), a(1.5, 1.45), a(10.0, -30.0), a(31, 95))
    assert np.allclose(got[:2], want) and np.isnan(got[2])
    t = ROWS[:1].copy()
    t["G"], t["nu_eff_used_in_astrometry"], t["pseudocolour"], t["ecl_lat"], t["astrometric_params_solved"] = [15.0], [1.5], [np.nan], [10.0], [31]
    inputs, _ = build_inputs(t, Config(parallax_zero_point=True))
    assert inputs.zero_point_applied[0] and np.isclose(inputs.par_obs[0].item(), 2.0 - want[0], rtol=1e-6)


# --- settings errors say how to fix them -----------------------------------------------------------------------------

def test_config_errors_say_how_to_fix():
    with pytest.raises(ValueError, match="0.1, 0.2"):
        Config(mixture_alpha=0.05, n_theta=10)
    with pytest.raises(ValueError, match="did you mean 'F19'"):
        Config(extinction="F99")
    with pytest.raises(ValueError, match="use 'cuda'"):
        Config(device="gpu")
    Config(device="cuda:1")
    with pytest.raises(ValueError, match="did you mean 'n_theta'"):
        Config.from_json('{"n_thetas": 5}')
    assert Config.from_json('{"n_keep": 7}').n_keep == 7  # missing settings keep their defaults


# --- column metadata, suggest_columns, check_inputs ------------------------------------------------------------------

def test_column_info_is_consistent():
    from decima.io import COLUMN_INFO, COLUMNS, REQUIRED
    assert tuple(COLUMN_INFO) == COLUMNS
    assert {c for c, i in COLUMN_INFO.items() if i.group == "required"} == set(REQUIRED) | {"Ks_error"}
    assert all(i.description for i in COLUMN_INFO.values())


def test_suggest_columns_reproduces_the_reference_mapping():
    sug = decima.suggest_columns(Table.read(Path(__file__).parent / "data" / "reference_stars.ecsv"))
    assert dict(sug) == XIANG_COLUMNS and not sug.ambiguous and not sug.missing and not sug.unused


@pytest.mark.parametrize("names,expect", [
    ({"parallax": "Plx", "parallax_error": "e_Plx", "teff": "Teff", "teff_error": "e_Teff"},
     {"parallax": "Plx", "parallax_error": "e_Plx", "teff": "Teff", "teff_error": "e_Teff"}),
    ({"Ks": "Kmag", "Ks_error": "e_Kmag", "feh": "fe_h", "feh_error": "e_fe_h"},
     {"Ks": "Kmag", "Ks_error": "e_Kmag", "feh": "fe_h", "feh_error": "e_fe_h"}),
    ({"Ks": "ks_m", "Ks_error": "ks_msigcom", "J": "j_m", "J_error": "j_msigcom"},
     {"Ks": "ks_m", "Ks_error": "ks_msigcom", "J": "j_m", "J_error": "j_msigcom"}),
])
def test_suggest_columns_patterns(names, expect):
    t = Table({v: [1.0] for v in names.values()})
    assert dict(decima.suggest_columns(t)) == expect


def test_suggest_columns_does_not_guess_between_candidates():
    t = Table({"TEFF": [5800.0], "teff_spec": [5700.0], "FEH": [0.0]})
    sug = decima.suggest_columns(t)
    assert "teff" not in sug and sorted(sug.ambiguous["teff"]) == ["TEFF", "teff_spec"]
    assert sug["feh"] == "FEH"


def test_suggest_columns_already_canonical_and_missing():
    sug = decima.suggest_columns(ROWS)
    assert dict(sug) == {} and "teff" in sug.exact
    sug = decima.suggest_columns(Table({"TEFF": [1.0]}))
    assert "feh" in sug.missing and "ra" in sug.missing


def _broken():
    t = ROWS.copy()
    t["ra"], t["dec"] = [10.0, 200.0, 300.0], [-20.0, 40.0, 10.0]
    t["feh"][2] = 0.1
    t["parallax_error"] = 0.02
    return t


def test_check_inputs_ok_and_counts_rejections():
    rep = decima.check_inputs(_broken())
    assert rep.ok and rep.n_run == 3 and rep.rejected == {}
    t = _broken()
    t["feh"][1] = np.nan
    rep = decima.check_inputs(t)
    assert rep.ok and rep.n_run == 2 and rep.rejected == {"no feh": 1}
    assert "2 of 3 stars can be run" in str(rep)


def test_check_inputs_names_each_problem():
    t = _broken()
    t["teff"] = np.log10(t["teff"])                      # log Teff
    t["parallax"] = t["parallax"] / 1000                 # arcsec
    t["Ks"][0] = 99.0                                    # flag
    t["ra"], t["dec"] = np.radians(t["ra"]), np.radians(t["dec"])  # radians
    t.rename_column("feh", "FEH_x")
    rep = decima.check_inputs(t)                          # no columns file: feh is missing
    assert not rep.ok
    assert any("FEH_x" in e for e in rep.errors)
    t.rename_column("FEH_x", "feh")
    rep = decima.check_inputs(t)
    text = " | ".join(rep.warnings)
    assert rep.ok
    for word in ("Kelvin", "arcseconds", "99", "radians"):
        assert word in text


def test_check_inputs_columns_file_errors():
    t = _broken()
    rep = decima.check_inputs(t, {"tef": "teff"})
    assert any("did you mean 'teff'" in e for e in rep.errors)
    rep = decima.check_inputs(t, {"teff": "TEF"})
    assert any("teff" in e and "'TEF'" in e and "did you mean 'teff'" in e for e in rep.errors)


def test_check_inputs_settings_and_unreadable_table(tmp_path):
    (tmp_path / "bad.json").write_text('{"n_thetas": 5}')
    rep = decima.check_inputs(_broken(), config=tmp_path / "bad.json")
    assert not rep.ok and any("n_theta" in e for e in rep.errors)
    assert not decima.check_inputs(tmp_path / "nope.fits").ok


def test_read_table_names_the_canonical_key():
    with pytest.raises(ValueError, match=r"teff -> 'TEF'.*did you mean 'teff'"):
        read_table(ROWS, {"teff": "TEF"})
    with pytest.raises(ValueError, match="did you mean 'teff'"):
        read_table(ROWS, {"tef": "teff"})


def test_fetch_uses_a_copy_in_decima_data_dir_as_is(tmp_path, monkeypatch):
    from decima.models import fetch
    monkeypatch.setenv("DECIMA_DATA_DIR", str(tmp_path))
    (tmp_path / "npe.pt").write_bytes(b"not the released file")
    assert fetch("npe.pt") == tmp_path / "npe.pt"  # no download, and the copy is not overwritten
    assert (tmp_path / "npe.pt").read_bytes() == b"not the released file"


# --- asymmetric uncertainties (quantile-matched split normal) --------------------------------------------------------

def test_sample_latent_x_quantiles_and_symmetry():
    from decima.inference import _sample_latent_x

    x_obs = torch.tensor([[0.0, 0.1, 3.76, 0.5], [-0.5, 0.2, 3.70, 1.0]])
    err_lo = torch.tensor([[0.05, 0.04, 0.01, 0.02], [0.25, 0.10, 0.03, 0.05]])
    err_hi = torch.tensor([[0.20, 0.04, 0.04, 0.02], [0.05, 0.02, 0.01, 0.05]])

    # symmetric: x_obs_err_hi=None and x_obs_err_hi=err_lo must be bit-for-bit identical
    torch.manual_seed(123)
    s_none = _sample_latent_x(x_obs, err_lo, 500, x_obs_err_hi=None)
    torch.manual_seed(123)
    s_eq = _sample_latent_x(x_obs, err_lo, 500, x_obs_err_hi=err_lo)
    assert torch.equal(s_none, s_eq)

    # empirical 15.87 / 50 / 84.13 percentiles match (m - lo, m, m + hi)
    torch.manual_seed(0)
    draws = _sample_latent_x(x_obs, err_lo, 200_000, x_obs_err_hi=err_hi).numpy()
    p16, p50, p84 = np.percentile(draws, (15.8655, 50.0, 84.1345), axis=1)
    assert np.allclose(p50, x_obs.numpy(), atol=2e-3)
    assert np.allclose(p50 - p16, err_lo.numpy(), rtol=2e-2, atol=1e-3)
    assert np.allclose(p84 - p50, err_hi.numpy(), rtol=2e-2, atol=1e-3)


def test_split_normal_log_prob():
    from torch.distributions import Normal
    from decima.inference import _split_normal_log_prob

    loc = torch.tensor(4.0, dtype=torch.float64)
    lo, hi = torch.tensor(0.05, dtype=torch.float64), torch.tensor(0.15, dtype=torch.float64)

    # integrates to 0.5 on each side and 1.0 overall
    x_left = torch.linspace(3.0, 4.0 - 1e-12, 50_001, dtype=torch.float64)
    x_right = torch.linspace(4.0, 6.0, 100_001, dtype=torch.float64)
    area_left = torch.trapezoid(_split_normal_log_prob(x_left, loc, lo, hi).exp(), x_left).item()
    area_right = torch.trapezoid(_split_normal_log_prob(x_right, loc, lo, hi).exp(), x_right).item()
    assert abs(area_left - 0.5) < 1e-4 and abs(area_right - 0.5) < 1e-4

    # sign direction: x > loc uses hi, x < loc uses lo
    assert torch.isclose(_split_normal_log_prob(torch.tensor(4.15, dtype=torch.float64), loc, lo, hi),
                         Normal(loc, hi).log_prob(torch.tensor(4.15, dtype=torch.float64)))
    assert torch.isclose(_split_normal_log_prob(torch.tensor(3.95, dtype=torch.float64), loc, lo, hi),
                         Normal(loc, lo).log_prob(torch.tensor(3.95, dtype=torch.float64)))

    # symmetric limit matches Normal exactly
    xs = torch.linspace(3.5, 4.5, 11, dtype=torch.float64)
    assert torch.allclose(_split_normal_log_prob(xs, loc, hi, hi), Normal(loc, hi).log_prob(xs))


def test_stage2_logg_asymmetric_weights():
    from decima.inference import _split_normal_log_prob, inference_stage2

    n_stars, n_draws = 4, 6
    iso_logg = torch.tensor([3.85, 3.95, 3.99, 4.01, 4.10, 4.25]).repeat(n_stars, 1)

    class StubGrid:
        def get_columns(self, theta, cols):
            n = len(theta)
            data = {"G": np.full(n, 4.5), "Ks": np.full(n, 3.5), "log_g": iso_logg.reshape(-1).numpy(),
                    "ln_dm_dEEP_prior": np.zeros(n)}
            return {c: data[c] for c in cols}

    stage1 = {
        "theta": torch.zeros(n_stars, n_draws, 4),
        "log_q_theta_x": torch.zeros(n_stars, n_draws),
        "log_q_theta_s": torch.zeros(n_stars, n_draws),
        "log_q_s": torch.zeros(n_stars, n_draws),
    }
    m_obs = torch.tensor([[9.5, 8.5]] * n_stars)
    m_err = torch.tensor([[0.02, 0.03]] * n_stars)
    par_obs, par_err = torch.full((n_stars,), 10.0), torch.full((n_stars,), 0.1)
    L, alpha, beta = torch.full((n_stars,), 1000.0), torch.ones(n_stars), torch.full((n_stars,), 2.0)
    log_g = torch.full((n_stars,), 4.0)
    log_g_err_lo = torch.tensor([0.10, 0.05, 0.05, 0.00])
    log_g_err_hi = torch.tensor([0.10, 0.20, float("nan"), 0.10])

    torch.manual_seed(7)
    out_asym, _ = inference_stage2(
        stage1, m_obs, m_err, par_obs, par_err, L, alpha, beta, StubGrid(), ["G", "Ks"], get_law("SS2018"),
        log_g=log_g, log_g_err=log_g_err_lo, log_g_err_hi=log_g_err_hi,
        return_diagnostics=True, return_terms=True,
    )
    ll_asym = out_asym[-1]["log_w_terms"]["log_likelihood_logg"]

    torch.manual_seed(7)
    out_sym, _ = inference_stage2(
        stage1, m_obs, m_err, par_obs, par_err, L, alpha, beta, StubGrid(), ["G", "Ks"], get_law("SS2018"),
        log_g=log_g[:1], log_g_err=log_g_err_lo[:1],
        return_diagnostics=True, return_terms=True,
    )
    # star 0 (lo == hi == 0.10) matches symmetric Normal
    assert torch.allclose(ll_asym[0], out_sym[-1]["log_w_terms"]["log_likelihood_logg"][0], atol=1e-6)
    # star 1 (lo=0.05, hi=0.20) matches split normal on both sides of 4.0
    want1 = _split_normal_log_prob(iso_logg[1], torch.tensor(4.0), torch.tensor(0.05), torch.tensor(0.20))
    assert torch.allclose(ll_asym[1], want1, atol=1e-6)
    # star 2 (NaN hi) and star 3 (zero lo) skip the log_g term
    assert torch.equal(ll_asym[2], torch.zeros(n_draws))
    assert torch.equal(ll_asym[3], torch.zeros(n_draws))


def test_read_table_asymmetric_and_errors():
    t = ROWS[:2].copy()
    t.remove_column("teff_error")
    t["e_teff_lo"], t["e_teff_hi"] = [60.0, 70.0], [120.0, 140.0]
    got = read_table(t, {"teff_error": ["e_teff_lo", "e_teff_hi"]})
    assert "teff_error_lo" in got.colnames and "teff_error_hi" in got.colnames and "teff_error" not in got.colnames
    assert np.allclose(got["teff_error_lo"], [60.0, 70.0]) and np.allclose(got["teff_error_hi"], [120.0, 140.0])

    # canonical *_error_lo / *_error_hi without columns file
    t_can = ROWS[:1].copy()
    t_can.remove_column("teff_error")
    t_can["teff_error_lo"], t_can["teff_error_hi"] = [60.0], [120.0]
    got_can = read_table(t_can)
    assert "teff_error_lo" in got_can.colnames and "teff_error_hi" in got_can.colnames

    # error cases
    with pytest.raises(ValueError, match="teff_error.*lo_col.*hi_col"):
        read_table(t, {"teff_error_lo": "e_teff_lo"})
    with pytest.raises(ValueError, match="does not support"):
        read_table(t, {"Ks_error": ["e_teff_lo", "e_teff_hi"]})
    with pytest.raises(ValueError, match="2-element list"):
        read_table(t, {"teff_error": ["e_teff_lo"]})
    with pytest.raises(ValueError, match="did you mean 'e_teff_hi'"):
        read_table(t, {"teff_error": ["e_teff_lo", "e_teff_h"]})

    # half-pair and sym+asym conflict
    t_half = t_can.copy()
    t_half.remove_column("teff_error_hi")
    with pytest.raises(ValueError, match="without 'teff_error_hi'"):
        read_table(t_half)
    t_both = t_can.copy()
    t_both["teff_error"] = [80.0]
    with pytest.raises(ValueError, match="both symmetric"):
        read_table(t_both)
    # explicit mapping resolves the conflict
    got_resolved = read_table(t_both, {"teff_error": ["teff_error_lo", "teff_error_hi"]})
    assert "teff_error_lo" in got_resolved.colnames and "teff_error" not in got_resolved.colnames


def test_build_inputs_asymmetric_and_mixed():
    # symmetric inputs leave *_hi as None
    sym_inputs, _ = build_inputs(ROWS[:1], Config(bands=("BP", "Ks"), pseudo_mag_inflate=False))
    assert sym_inputs.x_obs_err_hi is None and sym_inputs.log_g_err_hi is None

    # mixed catalog: asymmetric teff, alpha_fe, logg; symmetric feh
    t = Table({
        "teff": [5800.0, 5000.0, 5500.0, 5600.0],
        "teff_error_lo": [100.0, 5000.0, np.nan, 80.0],
        "teff_error_hi": [200.0, 100.0, 100.0, 120.0],
        "feh": [0.0, -0.2, 0.1, -0.1],
        "feh_error": [0.05, 0.05, 0.05, 0.05],
        "alpha_fe": [0.1, 0.0, 0.0, 0.2],
        "alpha_fe_error_lo": [0.02, 0.02, 0.02, np.nan],
        "alpha_fe_error_hi": [0.06, 0.05, 0.05, 0.05],
        "logg": [4.2, 4.0, 4.1, 4.3],
        "logg_error_lo": [0.05, 0.05, 0.05, 0.04],
        "logg_error_hi": [0.15, 0.10, 0.10, 0.08],
        "parallax": [2.0, 2.0, 2.0, 2.0],
        "parallax_error": [0.02, 0.02, 0.02, 0.02],
        "Ks": [9.0, 9.0, 9.0, 9.0],
        "Ks_error": [0.02, 0.02, 0.02, 0.02],
        "ra": [10.0] * 4, "dec": [-20.0] * 4,
    })
    inputs, rejected = build_inputs(t, Config(bands=("Ks",), pseudo_mag_inflate=False))
    assert list(rejected["row"]) == [1, 2]
    assert list(rejected["reason"]) == ["teff - teff_error_lo <= 0", "no teff_error"]
    assert len(inputs) == 2 and inputs.x_obs_err_hi is not None and inputs.log_g_err_hi is not None

    # star 0: exact quantile log10(Teff) errors; symmetric feh and M_pseudo,K
    assert np.isclose(inputs.x_obs_err[0, 2].item(), np.log10(5800.0) - np.log10(5700.0))
    assert np.isclose(inputs.x_obs_err_hi[0, 2].item(), np.log10(6000.0) - np.log10(5800.0))
    assert inputs.x_obs_err[0, 0].item() == inputs.x_obs_err_hi[0, 0].item() == pytest.approx(0.05)
    assert inputs.x_obs_err[0, 3].item() == inputs.x_obs_err_hi[0, 3].item()
    assert inputs.x_obs_err[0, 1].item() == pytest.approx(0.02) and inputs.x_obs_err_hi[0, 1].item() == pytest.approx(0.06)
    assert inputs.log_g_err[0].item() == pytest.approx(0.05) and inputs.log_g_err_hi[0].item() == pytest.approx(0.15)

    # star 3 (index 1 in inputs): one-sided NaN in alpha_fe_error_lo falls back to fill
    assert inputs.x_obs[1, 1].item() == 0.0
    assert inputs.x_obs_err[1, 1].item() == pytest.approx(0.2) and inputs.x_obs_err_hi[1, 1].item() == pytest.approx(0.2)


def test_star_inputs_slice_and_save_load_backcompat(tmp_path):
    from decima.pipeline import StarInputs

    t = ROWS[:1].copy()
    t.remove_column("teff_error")
    t["teff_error_lo"], t["teff_error_hi"] = [80.0], [160.0]
    t["logg"], t["logg_error_lo"], t["logg_error_hi"] = [4.1], [0.05], [0.15]
    t2 = Table({k: np.concatenate([t[k], t[k]]) for k in t.colnames})
    inputs, _ = build_inputs(t2, Config(bands=("BP", "Ks"), pseudo_mag_inflate=False))

    sl = inputs.slice(0, 1)
    assert len(sl) == 1 and sl.x_obs_err_hi.shape == (1, 4) and sl.log_g_err_hi.shape == (1,)

    p = tmp_path / "asym_inputs.pt"
    inputs.save(p)
    loaded = StarInputs.load(p)
    assert torch.equal(loaded.x_obs_err_hi, inputs.x_obs_err_hi)
    assert torch.equal(loaded.log_g_err_hi, inputs.log_g_err_hi)

    # legacy inputs.pt without optional keys loads cleanly with None
    sym_inputs, _ = build_inputs(ROWS[:1], Config(bands=("BP", "Ks"), pseudo_mag_inflate=False))
    p_sym = tmp_path / "sym_inputs.pt"
    sym_inputs.save(p_sym)
    raw = torch.load(p_sym, weights_only=False)
    assert "x_obs_err_hi" not in raw and "log_g_err_hi" not in raw
    loaded_sym = StarInputs.load(p_sym)
    assert loaded_sym.x_obs_err_hi is None and loaded_sym.log_g_err_hi is None


def test_suggest_columns_asymmetric():
    t = Table({
        "TEFF": [5800.0], "e_teff_lo": [80.0], "e_teff_hi": [120.0],
        "FEH": [0.0], "feh_err_lower": [0.04], "feh_err_upper": [0.06],
        "LOGG": [4.2], "logg_err_minus": [0.05], "logg_err_plus": [0.10],
        "ALPHA_FE": [0.1], "alpha_fe_lo_err": [0.02], "alpha_fe_hi_err": [0.05],
    })
    sug = decima.suggest_columns(t)
    assert sug["teff_error"] == ["e_teff_lo", "e_teff_hi"]
    assert sug["feh_error"] == ["feh_err_lower", "feh_err_upper"]
    assert sug["logg_error"] == ["logg_err_minus", "logg_err_plus"]
    assert sug["alpha_fe_error"] == ["alpha_fe_lo_err", "alpha_fe_hi_err"]
    assert not sug.unused and not sug.ambiguous

    # bare absolute percentile bounds (no error token) must not be auto-mapped as offsets
    t_bounds = Table({"teff": [5800.0], "teff_gspphot_lower": [5720.0], "teff_gspphot_upper": [5920.0]})
    sug_bounds = decima.suggest_columns(t_bounds)
    assert "teff_error" not in sug_bounds and "teff_error" in sug_bounds.missing

    # both symmetric and asymmetric present -> ambiguous
    t_amb = Table({"TEFF": [5800.0], "e_teff": [90.0], "e_teff_lo": [80.0], "e_teff_hi": [120.0]})
    sug_amb = decima.suggest_columns(t_amb)
    assert "teff_error" not in sug_amb and "teff_error" in sug_amb.ambiguous

    # canonical *_error_lo / *_error_hi recognised as exact
    t_can = Table({"teff": [5800.0], "teff_error_lo": [80.0], "teff_error_hi": [120.0]})
    sug_can = decima.suggest_columns(t_can)
    assert "teff_error" in sug_can.exact and not sug_can.unused
    assert "teff_error_lo / teff_error_hi" in str(sug_can)


def test_check_inputs_asymmetric():
    t = _broken()
    t.remove_column("teff_error")
    t["e_teff_lo"], t["e_teff_hi"] = [80.0, 90.0, 70.0], [120.0, 140.0, 110.0]
    t["logg"], t["logg_error_lo"], t["logg_error_hi"] = [4.1, 4.2, 4.3], [0.05, 0.05, 0.05], [0.12, 0.12, 0.12]

    rep = decima.check_inputs(t, {"teff_error": ["e_teff_lo", "e_teff_hi"]})
    assert rep.ok and rep.n_run == 3 and not rep.warnings

    # negative lower offset warns
    t_neg = t.copy()
    t_neg["e_teff_lo"] = [-80.0, -90.0, -70.0]
    rep_neg = decima.check_inputs(t_neg, {"teff_error": ["e_teff_lo", "e_teff_hi"]})
    assert rep_neg.ok and any("positive lower offsets" in w for w in rep_neg.warnings)

    # absolute bounds look-alike warns for teff and logg
    t_bnd = t.copy()
    t_bnd["e_teff_lo"], t_bnd["e_teff_hi"] = [5700.0, 5900.0, 5400.0], [5900.0, 6100.0, 5600.0]
    t_bnd["logg_error_lo"], t_bnd["logg_error_hi"] = [4.0, 4.1, 4.2], [4.2, 4.3, 4.4]
    rep_bnd = decima.check_inputs(t_bnd, {"teff_error": ["e_teff_lo", "e_teff_hi"]})
    assert any("teff_error" in w and "bounds" in w for w in rep_bnd.warnings)
    assert any("logg_error" in w and "bounds" in w for w in rep_bnd.warnings)

    # columns mapping errors
    rep_bad = decima.check_inputs(t, {"Ks_error": ["e_teff_lo", "e_teff_hi"]})
    assert not rep_bad.ok and any("does not support" in e for e in rep_bad.errors)
    rep_key = decima.check_inputs(t, {"teff_error_lo": "e_teff_lo"})
    assert not rep_key.ok and any("teff_error" in e and "lo_col" in e for e in rep_key.errors)

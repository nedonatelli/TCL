"""MATLAB TCL comparison for distributions and four special functions.

Fixtures from ``scripts/matlab_capture/capture_distributions.m`` (R2026a,
matlab-tcl a9acd8f). Only the methods both sides have are compared. pytcl
agrees with MATLAB to rounding except where MATLAB loses precision and pytcl
does not, each pinned below against mpmath: ``ExponentialD`` CDF and invCDF
near 0, ``GaussianD`` CDF in the lower tail and invCDF near 0, ``StudentTD``
CDF in the lower tail, ``VonMisesD`` CDF (Hill's series, 1.7e-13), and
``fallingFactorial``, which returns 0 for non-integer x below n - 1 (#327).
"""

import math
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import scipy

from pytcl.clustering.gaussian_mixture import GaussianComponent, GaussianMixture
from pytcl.core.array_utils import vec
from pytcl.mathematical_functions.special_functions.error_functions import erfi
from pytcl.mathematical_functions.special_functions.gamma_functions import polygamma
from pytcl.mathematical_functions.special_functions.hypergeometric import (
    falling_factorial,
)
from pytcl.mathematical_functions.statistics.distributions import (
    Beta,
    ChiSquared,
    Exponential,
    Gamma,
    Gaussian,
    MultivariateGaussian,
    Poisson,
    StudentT,
    Uniform,
    VonMises,
    Wishart,
)

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured at most 6.8e-15 relative over the univariate values compared.
REL_TOL = 3e-14
# Measured 1.8e-14 relative at the point farthest from the mean.
MVN_RTOL = 8e-14
# MATLAB's Besseli0Inc (Hill's series) is up to 1.7e-13 from quadrature,
# pytcl at most 1.1e-14.
VONMISES_CDF_TOL = 1e-12
# MATLAB's reflection for negative x: 2.6e-14 from mpmath (pytcl 2.7e-16).
# scipy 1.16's t.ppf (pytcl's floor) is 1.4e-11 relative off at p = 0.25 for
# nu = 4.5; scipy 1.17.0 is within 3e-15, as is MATLAB (checked with mpmath).
STUDENT_T_PPF_RTOL = (
    REL_TOL
    if tuple(int(v) for v in scipy.__version__.split(".")[:2]) >= (1, 17)
    else 5e-11
)
POLYGAMMA_RTOL = 1e-13

# (distribution, index) pairs where MATLAB loses precision; see the
# *_matlab_loses_precision tests.
CDF_EXCLUDED = {("expon", 0), ("gauss", 0), ("studentt", 0)}
INVCDF_EXCLUDED = {("expon", 0), ("gauss", 0)}


@cache
def _load(name):
    cases = defaultdict(dict)
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        parts = line.split(",")
        rows, cols = int(parts[2]), int(parts[3])
        values = np.array([float(v) for v in parts[4:]]).reshape(rows, cols)
        cases[parts[0]][parts[1]] = values
    return dict(cases)


def _uni(name):
    return {k: v.ravel() for k, v in _load("dist_univariate.csv")[name].items()}


def _make(name, q):
    """The pytcl distribution for a captured case's MATLAB parameters."""
    if name == "beta":
        return Beta(q[0], q[1])
    if name == "chi2":
        return ChiSquared(q[0])
    if name == "expon":
        return Exponential(q[0])
    if name == "gamma":
        return Gamma(q[0], scale=q[1])
    if name == "gauss":
        return Gaussian(q[0], q[1])
    if name == "poisson":
        return Poisson(q[0])
    if name == "studentt":
        return StudentT(q[0], q[1], q[2])
    if name == "uniform":
        return Uniform(q[0], q[1])
    if name == "vonmises":
        return VonMises(q[0], q[1])
    raise KeyError(name)


UNIVARIATE = sorted(_load("dist_univariate.csv"))
assert len(UNIVARIATE) == 9


def _close(got, want, rtol):
    np.testing.assert_allclose(got, want, rtol=rtol, atol=0)


@pytest.mark.parametrize("name", UNIVARIATE)
def test_pdf_and_logpdf(name):
    c = _uni(name)
    d = _make(name, c["params"])
    _close(d.pdf(c["x"]), c["pdf"], REL_TOL)
    if "logpdf" in c:
        _close(d.logpdf(c["x"]), c["logpdf"], REL_TOL)


@pytest.mark.parametrize("name", [n for n in UNIVARIATE if n != "vonmises"])
def test_cdf(name):
    c = _uni(name)
    d = _make(name, c["params"])
    keep = [i for i in range(len(c["x"])) if (name, i) not in CDF_EXCLUDED]
    _close(d.cdf(c["x"][keep]), c["cdf"][keep], REL_TOL)


@pytest.mark.parametrize("name", [n for n in UNIVARIATE if "invcdf" in _uni(n)])
def test_ppf(name):
    c = _uni(name)
    d = _make(name, c["params"])
    keep = [i for i in range(len(c["p"])) if (name, i) not in INVCDF_EXCLUDED]
    rtol = STUDENT_T_PPF_RTOL if name == "studentt" else REL_TOL
    _close(d.ppf(c["p"][keep]), c["invcdf"][keep], rtol)


@pytest.mark.parametrize("name", UNIVARIATE)
def test_mean_and_var(name):
    c = _uni(name)
    d = _make(name, c["params"])
    if "mean" in c:
        _close(d.mean(), c["mean"][0], REL_TOL)
    _close(d.var(), c["var"][0], REL_TOL)


def test_von_mises_cdf_matches_matlab_convention():
    """Integrated from -pi by default, or from a given start angle, and
    wrapped into [0, 1). Until v2.14 pytcl integrated from mu - pi without
    wrapping, so x = -3 gave -0.0032."""
    c = _uni("vonmises")
    mu = c["params"][0]
    d = _make("vonmises", c["params"])
    np.testing.assert_allclose(d.cdf(c["x"]), c["cdf"], rtol=0, atol=VONMISES_CDF_TOL)
    np.testing.assert_allclose(
        d.cdf(c["x"], start_angle=mu - math.pi),
        c["cdfFromMuMinusPi"],
        rtol=0,
        atol=VONMISES_CDF_TOL,
    )


def test_von_mises_ppf_inverts_cdf():
    rng = np.random.default_rng(5)
    for mu, kappa, start in [(0.8, 2.5, -math.pi), (-2.0, 0.3, 1.0), (3.0, 40, 0)]:
        d = VonMises(mu, kappa)
        q = rng.uniform(0, 1, 100)
        x = d.ppf(q, start_angle=start)
        assert np.all((x >= start) & (x < start + 2 * math.pi))
        np.testing.assert_allclose(d.cdf(x, start_angle=start), q, rtol=0, atol=1e-13)


@pytest.mark.independent_oracle
def test_von_mises_cdf_against_quadrature():
    """pytcl measured at most 1.1e-14 from quadrature; MATLAB's worst point
    is 1.7e-13, which is why VONMISES_CDF_TOL is looser than REL_TOL.

    Reference: 40-digit mpmath quadrature of the von Mises density; inputs: the captured MATLAB points.
    """
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    c = _uni("vonmises")
    mu, kappa = c["params"]
    d = VonMises(mu, kappa)

    def density(t):
        return mp.exp(kappa * mp.cos(t - mu)) / (2 * mp.pi * mp.besseli(0, kappa))

    matlab_worst = 0.0
    for x, matlab in zip(c["x"], c["cdf"], strict=True):
        exact = float(mp.quad(density, [-mp.pi, x])) % 1.0
        assert abs(float(d.cdf(x)) - exact) < 5e-14
        matlab_worst = max(matlab_worst, abs(matlab - exact))
    assert matlab_worst > 1e-13


@pytest.mark.independent_oracle
def test_matlab_loses_precision_in_the_tails():
    """MATLAB evaluates 1 - exp(-lambda x), -log(1 - p), (1 + erf(x)) / 2 and
    erfinv(2p - 1) directly; scipy does not cancel. Measured MATLAB error:
    8.3e-8, 8.3e-8, 0.60, 2.3e-9 and (Student t at -20) 1.7e-13.

    Reference: 50-digit mpmath CDFs and inverses; inputs: x = 1e-10, p = 1e-10 and a Gaussian point 8.35 sigma into the lower tail.
    """
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    cases = []
    c = _uni("expon")
    lam = c["params"][0]
    cases.append(
        (
            Exponential(lam).cdf(c["x"][0]),
            -mp.expm1(-lam * mp.mpf(c["x"][0])),
            c["cdf"][0],
        )
    )
    cases.append(
        (
            Exponential(lam).ppf(c["p"][0]),
            -mp.log1p(-mp.mpf(c["p"][0])) / lam,
            c["invcdf"][0],
        )
    )
    c = _uni("gauss")
    mu, var = c["params"]
    g = Gaussian(mu, var)
    cases.append(
        (
            g.cdf(c["x"][0]),
            mp.ncdf((mp.mpf(c["x"][0]) - mu) / mp.sqrt(var)),
            c["cdf"][0],
        )
    )
    cases.append(
        (
            g.ppf(c["p"][0]),
            mu + mp.sqrt(2 * var) * mp.erfinv(2 * mp.mpf(c["p"][0]) - 1),
            c["invcdf"][0],
        )
    )
    c = _uni("studentt")
    nu, loc, scale = c["params"]
    t = (mp.mpf(c["x"][0]) - loc) / scale
    cases.append(
        (
            StudentT(nu, loc, scale).cdf(c["x"][0]),
            mp.betainc(nu / 2, 0.5, 0, nu / (nu + t**2), regularized=True) / 2,
            c["cdf"][0],
        )
    )
    for pytcl_value, exact, matlab in cases:
        exact = float(exact)
        assert abs(float(pytcl_value) - exact) <= 3e-14 * abs(exact)
        assert abs(matlab - exact) > 1e-13 * abs(exact)


def test_multivariate_gaussian():
    c = _load("dist_multivariate.csv")["mvn"]
    d = MultivariateGaussian(c["mu"].ravel(), c["Sigma"])
    _close(d.pdf(c["z"]), c["pdf"].ravel(), MVN_RTOL)
    np.testing.assert_allclose(
        d.logpdf(c["z"]), c["logpdf"].ravel(), rtol=0, atol=1e-13
    )


def test_gaussian_mixture():
    c = _load("dist_multivariate.csv")["gmm"]
    w = c["w"].ravel()
    mixture = GaussianMixture(
        [GaussianComponent(w[i], c["mu"][i], c[f"Sigma{i + 1}"]) for i in range(2)]
    )
    _close([mixture.pdf(z) for z in c["z"]], c["pdf"].ravel(), REL_TOL)
    np.testing.assert_allclose(mixture.mean, c["mean"].ravel(), rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        mixture.mean, c["meanFromCov"].ravel(), rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(mixture.covariance, c["cov"], rtol=0, atol=1e-15)


def test_wishart():
    c = _load("dist_multivariate.csv")["wishart"]
    d = Wishart(c["nu"][0, 0], c["A"])
    _close(d.pdf(c["X"]), c["pdf"][0, 0], REL_TOL)
    np.testing.assert_allclose(d.mean(), c["mean"], rtol=0, atol=0)


def test_erfi_real():
    c = _load("special_functions.csv")["erfi"]
    got = erfi(c["x"].ravel())
    assert got.dtype == np.float64
    _close(got, c["val"].ravel(), REL_TOL)


def test_erfi_complex():
    """Until v2.14 pytcl dropped the imaginary part with a ComplexWarning."""
    c = _load("special_functions.csv")["erfiComplex"]
    z = c["re"].ravel() + 1j * c["im"].ravel()
    got = erfi(z)
    assert got.dtype == np.complex128
    _close(got, c["valRe"].ravel() + 1j * c["valIm"].ravel(), REL_TOL)


def test_falling_factorial():
    c = _load("special_functions.csv")["falling"]
    for (x, n), want in zip(c["xn"], c["val"].ravel(), strict=True):
        if x - n + 1 < 0 and x != int(x):
            continue
        got = float(falling_factorial(x, n))
        assert got == pytest.approx(want, rel=REL_TOL, abs=0)


@pytest.mark.independent_oracle
def test_falling_factorial_noninteger_below_n_diverges():
    """MATLAB clamps gammaln's argument at 0 and returns 0 for (2.5, 5);
    the product 2.5 * 1.5 * 0.5 * -0.5 * -1.5 is 1.40625.

    Reference: the exact product 2.5 * 1.5 * 0.5 * -0.5 * -1.5; inputs: a non-integer x with x - n + 1 < 0.
    """
    c = _load("special_functions.csv")["falling"]
    row = [i for i, (x, n) in enumerate(c["xn"]) if (x, n) == (2.5, 5.0)]
    assert len(row) == 1
    assert c["val"].ravel()[row[0]] == 0.0
    assert float(falling_factorial(2.5, 5)) == 1.40625


@pytest.mark.parametrize("k", range(4))
def test_polygamma(k):
    c = _load("special_functions.csv")[f"polygamma{k}"]
    _close(polygamma(k, c["x"].ravel()), c["val"].ravel(), POLYGAMMA_RTOL)


def test_vec():
    c = _load("special_functions.csv")["vec"]
    np.testing.assert_array_equal(vec(c["A"]).ravel(), c["val"].ravel())

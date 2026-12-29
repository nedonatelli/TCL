# MATLAB TCL reference fixtures

Value tables captured from the original MATLAB Tracker Component Library,
used to check specific pytcl ports numerically match MATLAB's output at
float64 tolerance. Nothing in the library reads these at runtime; they are
loaded only by the `Test*MatlabFixtures` test classes that pair with each
capture script, which skip gracefully when the corresponding CSV is absent
(and fail loudly instead if `PYTCL_REQUIRE_MATLAB_FIXTURES=1` is set).

Tests that compare against these fixtures carry `@pytest.mark.matlab_validated`.
The `tests/matlab_marker_guard.py` plugin (registered in the root `conftest.py`)
fails any test that opens a file here without it; reads at module import are
allowed. `tests/contract/test_matlab_parity.py` keeps the list of migration-map
rows with no such test in `tests/contract/matlab_parity_baseline.txt`, which may
only shrink unless a row is added deliberately.

This directory holds no golden byte blobs -- every fixture here is a plain
CSV of floating-point values, diffable and regenerable from a documented
MATLAB run.

## seventh_order_alg\<A\>_n\<N\>.csv

Produced by `scripts/matlab_capture/capture_seventh_order.m`, run in MATLAB
against the Tracker Component Library at commit
[`593ce51`](https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary/tree/593ce51)
(the commit `seventh_order_cubature_points` in
`pytcl/mathematical_functions/numerical_integration/cubature_points.py` was
ported from). Consumed by
`TestSeventhOrderMatlabFixtures.test_matches_matlab` in
`tests/unit/test_cubature_points.py`.

**Format:** one row per cubature point; the first `N` columns are the
point's coordinates (matching pytcl's `(num_points, n)` convention -- the
capture script transposes MATLAB's native `n x num_points` layout), the
last column is the point's weight, `%.17g` (17 significant digits, i.e. the
full float64 round-trip precision). MATLAB's `seventhOrderCubPoints`
weights are already normalized to sum to 1 for every algorithm captured
here, matching pytcl's convention; the capture script applies no extra
normalization.

**Coverage:** one file per `(algorithm, n)` pair in
`TestSeventhOrderAlgorithms.CASES`, MINUS algorithms 3 and 8. pytcl's
`_e2_7_2` (algorithm 3) and `_e4_7_1` (algorithm 8) deliberately do not
reproduce MATLAB's numeric output for those two algorithms: MATLAB's
formulas there, even including the corrections documented in
`seventhOrderCubPoints.m`'s own comments, do not actually integrate every
polynomial of total degree <= 7 exactly against the standard normal
(verified with exact symbolic arithmetic -- see the deviation notes in
`_e2_7_2` and `_e4_7_1`'s docstrings for the derivation of the corrected
formulas pytcl uses instead). A MATLAB-parity fixture for those two would
fail by construction and would not indicate a defect in the port, so
`capture_seventh_order.m` does not produce one and
`TestSeventhOrderMatlabFixtures` excludes them from its parametrization.

## lcd_n\<N\>_pts\<P\>\*.csv

Produced by `scripts/matlab_capture/capture_lcd.m`, run in MATLAB against
the Tracker Component Library at commit
[`593ce51`](https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary/tree/593ce51).
Three files per (numDim, numSamples) case: `lcd_n<N>_pts<P>.csv` (coordinates
and weights), `lcd_n<N>_pts<P>_sinit.csv` (seed matrix for optimizer), and
`lcd_n<N>_pts<P>_meta.csv` (metadata including convergence details).

**Format:** `lcd_n<N>_pts<P>.csv` has one row per point; N coordinate columns
followed by a weight column, %.17g (17 significant digits, float64 precision).
`lcd_n<N>_pts<P>_sinit.csv` is the N x floor(P/2) seed matrix in native
(untransposed) layout, %.17g. `lcd_n<N>_pts<P>_meta.csv` contains a header row
and one data row: numDim, numSamples, CvMDistMin, exitCode, and
determinism_max_abs_diff (measuring bit-exact repeatability).

**Status:** Not yet captured -- `TestGaussianLCDSamplesMatlabFixtures` skips
gracefully until a maintainer with MATLAB access (and a compiled
`quasiNewtonLBFGS` MEX binary) runs the capture script and commits the CSVs.

## region_\*\_alg\*\_n\*\*.csv (and region_\*\_order\*.csv)

Produced by `scripts/matlab_capture/capture_region_rules.m`, run in MATLAB
against the Tracker Component Library at commit
[`593ce51`](https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary/tree/593ce51).
Covers four region families (Cube_Space, Simplex, Sphere, Spherical_Surface)
with systematic dimension and algorithm sweeps. File naming pattern varies by
function but follows `region_<region>_<functionName>_n<N>[_alg<A>|_order<O>|...].csv`.

**Format:** One row per cubature point; N coordinate columns followed by a
weight column, %.17g (17 significant digits). Weights are NOT normalized to
sum to 1 -- they encode the true integral over each region's measure (volume
or surface area), per the design spec.

**Status:** Not yet captured -- `TestRegionCubatureMatlabFixtures` skips
gracefully until a maintainer with MATLAB access runs the capture script and
commits the CSVs.

## Regenerating

As of this writing no `seventh_order_alg*_n*.csv`, `lcd_n*_pts*.csv`, or
`region_*.csv` files have been captured yet. To (re)generate the seventh-order
fixtures:

1. Clone the Tracker Component Library and check out the pinned commit:
   ```bash
   git clone https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary
   cd TrackerComponentLibrary && git checkout 593ce51
   ```
2. In MATLAB, run that checkout's path-setup script so
   `seventhOrderCubPoints` and its helpers are on the MATLAB path.
3. From the pytcl repo root, run `scripts/matlab_capture/capture_seventh_order.m`
   in MATLAB (adjust `OUTPUT_DIR` inside the script if running from a
   different working directory).
4. `uv run pytest tests/unit/test_cubature_points.py::TestSeventhOrderMatlabFixtures -q`
   should now exercise the fixtures instead of skipping.

## mixred_\<case\>_\<algorithm\>_\{w,mu,P\}.csv (and mixred_\<case\>_in_\*.csv)

Produced by `scripts/matlab_capture/capture_mixture_reduction.m` against
commit `a9acd8f`. Consumed by `tests/validation/test_mixture_reduction_matlab.py`.
Cases `r1`/`w1` are `RunnalsGaussMixRed`/`WestGaussReduction`'s own
docstring examples; `mv2`, `mv3`, `mv4` are independent 2-D/3-D/4-D
mixtures. `_in_` files hold the inputs (weights as one row, means one
component per row, covariances one component per row, row-major), the
algorithm files hold the reduced mixture in the same layout.
`_west_kl`, `_west_kl_enh` and `_west_ise` are `WestGaussReduction`
with `(distMeas,algorithm)` = (0,0), (0,1), (1,0).

`_runnalls_g<n>[_k<m>]` (r1, mv2, mv3; v2.13) are `RunnalsGaussMixRed`
with `K = 1`, `gammaBound = n / 1000` and, where given, `KMax = m`; the
test passes `gamma = gammaBound / 2`, because MATLAB's `BDist` omits the
1/2 of Runnalls' bound. Case `tie` (six unit-variance 1-D components at
0..5, equal weights) makes every adjacent pair cost the same, so
`_runnalls` (`K = 3`) and `_runnalls_k2` (`K = 2`) pin MATLAB's tie-break.

**`_west_ise_patched_*`** (mv3, mv4) come from `WestGaussReduction.m`
with one line corrected -- `JrrCur(minIdxFull)=...` changed to
`Jrr(minIdxFull)=...` so a merged component's ISE self-term is actually
refreshed. Unmodified MATLAB keeps the stale value and picks different
partners on these cases; pytcl deliberately implements the corrected
behavior (see the `reduce_mixture_west` docstring).


## info_pred_\<case\>.csv

Produced by `scripts/matlab_capture/capture_info_filter_pred.m` with
MATLAB R2026a against commit `a9acd8f` (`infoFilterDiscPred`). Consumed by
`TestSingularYPredictionMatchesMatlab` in
`tests/validation/test_information_filter_guards.py`, which mirrors the
inputs. Row 1 is `yPred'`, the remaining rows are `PInvPred`, `%.17g`.
Cases `q0`, `q1e-6`, `q1e-12`, `q1e-15`, `q1e-2`, `qdiag` predict from
`Y = diag(1, 0)` with the named `Q`; `y0` from `Y = 0`; `4state` from a
rank-2 `Y` with rank-1 `Q`.

## srif_update_\<case\>.csv

Produced by `scripts/matlab_capture/capture_srif_update.m` with MATLAB
R2026a against commit `a9acd8f` (`sqrtInfoFilterUpdate`). Consumed by
`TestSRIFUpdateCorrelatedMeasurement` in
`tests/validation/test_information_filter_guards.py`, which mirrors the
inputs. QR signs differ between LAPACK builds, so each file holds
sign-invariant quantities: row 1 is the updated state `x'`, the remaining
rows the updated information matrix `T'*T`, `%.17g`. Both cases (`2state`,
`3state`) use a non-diagonal measurement covariance.

## qcoordturn_case\<N\>.csv

Produced by `scripts/matlab_capture/capture_qcoordturn.m` with MATLAB
R2026a against commit `a9acd8f` (`QCoordTurn`). Consumed by
`test_2d_matches_qcoordturn` and `test_3d_matches_qcoordturn` in
`tests/unit/test_process_noise.py`. `case5` is the 2-D state
`[x; y; xdot; ydot; omega]`, `case7` the 3-D state
`[x; y; z; xdot; ydot; zdot; omega]`. Each data row is `T`, `sigmaV2`,
`sigmaTurn2`, then `Q` in MATLAB's state order flattened row-major,
`%.17g`, over `T` in {0.1, 1, 3.7}, `sigmaV2` in {1, 4}, `sigmaTurn2` in
{0, 0.01}. `#` lines carry provenance. The linear-acceleration cases (6 and
8) have no pytcl counterpart and are not captured.

## qpolykal_order\<K\>.csv, qpolykaldirectdisc_order\<K\>.csv, qgaussmarkov_order2.csv

Produced by `scripts/matlab_capture/capture_process_noise.m` with MATLAB
R2026a against commit `a9acd8f`. All use `numDim=2`, so MATLAB's state is
derivative-major (`[x; y; vx; vy; ...]`, `kron(Q1, diag(q0))`); pytcl's
state is per-dimension interleaved, and
`tests/unit/test_process_noise.py` permutes the pytcl result to MATLAB's
order as documented in `q_poly_kal`'s docstring. Each data row is the
parameters followed by `Q` flattened row-major, `%.17g`; `#` lines carry
provenance.

| File | MATLAB call | pytcl functions | Row parameters |
|------|-------------|-----------------|----------------|
| `qpolykal_order{0,1,2,3}.csv` | `QPolyKal(T, (K+1)*2, K, q0)` | `q_poly_kal`, `q_continuous_white_noise` | `T`, `q0` over `T` in {0.1, 1, 3.7}, `q0` in {0.5, 4} |
| `qpolykaldirectdisc_order{1,2,3}.csv` | `QPolyKalDirectDisc(T, (K+1)*2, K, sigmaV2)` | `q_discrete_white_noise`, `q_constant_velocity` (K=1), `q_constant_acceleration` (K=2) | `T`, `sigmaV2` over the same grid |
| `qgaussmarkov_order2.csv` | `QGaussMarkov(T, 6, 2*sigmam^2/tau, tau, 2)` | `q_singer`, `q_singer_2d`, `q_singer_3d` | `T`, `tau`, `sigmam` over (T, tau) in {(1, 10), (1, 20), (3.7, 5), (2, 20), (0.5, 5)}, `sigmam` in {0.5, 3} |

`qgaussmarkov_order2.csv` holds `T/tau >= 0.05` only. Below that `q_singer`
switches to a Taylor series, and `QGaussMarkov`'s closed form loses about
three digits to cancellation (its header warns of this), so the Taylor branch
is checked against a 50-digit quadrature instead (see
`test_q_singer_taylor_branch_matches_integral`). `q_coord_turn_polar` has no
MATLAB counterpart (`QPolarCoordTurn2D` is a different model) and is checked
against hand-computed literals.

## cart2ellipse_fukushima.csv

Produced by `scripts/matlab_capture/capture_cart2ellipse.m`, run in MATLAB
R2026a against commit `a9acd8f` (`Cart2Ellipse` algorithm 2, Fukushima's
method). Consumed by `TestFukushimaMatlabFixtures.test_matches_matlab` in
`tests/validation/test_geodetic_oracle.py`.

**Format:** one row per point, `f, x, y, z, lat, lon, alt` (`%.17g`;
`a` is WGS84's). 135 rows each for WGS84 and `f = 1/50`: 81 points on a
latitude by altitude grid (-6300 km to 36000 km) and 54 within `60 e2 a` of
the center. Points with `z = 0` are left out: MATLAB can return
`alt = -b` there, which the port deliberately does not reproduce.

## srif_predict_\<case\>.csv

Produced by `scripts/matlab_capture/capture_srif_predict.m` with MATLAB
R2026a against commit `a9acd8f` (`sqrtInfoFilterDiscPred`, `u = 0`,
`Gamma = I`). Consumed by `TestSrifPredictSingular.test_matches_matlab` in
`tests/validation/test_unidentifiable_covariance.py`, which mirrors the
inputs. Both cases (`2state`, `3state`) have a singular square-root
information matrix, the branch `srif_predict` takes the QR route for. The
state is undefined there and QR signs differ between LAPACK builds, so row 1
is the predicted information vector `T'*ySqrt` and the remaining rows the
predicted information matrix `T'*T`, `%.17g`.

## state_cart2ruv.csv

Produced by `scripts/matlab_capture/capture_state_cart2ruv.m` with MATLAB
R2026a against commit `a9acd8f` (`stateCart2Ruv`). Consumed by
`TestStateCart2Ruv.test_matches_matlab` in
`tests/validation/test_uv_coordinates.py`. Rows 1-9 are five 9-element
Cartesian states (one per column), rows 10-18 the r-u-v states MATLAB
returned, `%.17g`; the 6-element case is the first six rows of each.

## perm.csv

Produced by `scripts/matlab_capture/capture_perm.m` with MATLAB R2026a against
commit `a9acd8f` (`perm`, the matrix permanent). Consumed by
`TestMatrixPermanent.test_matches_matlab` in
`tests/unit/test_combinatorics.py`. One row per case: `m`, `n`, a flag for
skip lists passed (`perm` then takes Ryser's algorithm even when they are
all false), the numbers of skipped rows and columns, the real and imaginary
parts of the permanent, the skipped row and column indices (1-based), then
the entries of `A` column-major, real parts then imaginary parts, `%.17g`, so
the test rebuilds `A` exactly. 20 cases: real square 1x1 to 8x8 (PERMAN),
real rectangular, complex, and skip lists including `perm.m`'s example 2
(494938) in both orientations.

## tria.csv

Produced by `scripts/matlab_capture/capture_tria.m` with MATLAB R2026a against
commit `a9acd8f` (`tria`, the lower triangular square root of `A A'`).
Consumed by `TestTria.test_matches_matlab` in
`tests/unit/test_matrix_decompositions.py`. One block per case: a header row
`n, m`, the `n` rows of the input `A`, then the `n` rows of `tria(A)`
(`n x min(n, m)`), `%.17g`, every row zero-padded to `max(n, m)` entries.
Four cases: square, wide (`3 x 5`) and tall (`4 x 2`, where MATLAB returns
the `4 x 2` factor that pytcl pads to `4 x 4`). A single column is not
captured: `tria.m` errors on it.

## spher_harmonic_eval.csv, spher_harmonic_eval_coeffs.csv

Produced by `scripts/matlab_capture/capture_spher_harmonic_eval.m` with
MATLAB R2026a against commit `a9acd8f` (`spherHarmonicEval`, the `.m` file:
no MEX was on the path). Consumed by `TestMatchesMatlab` in
`tests/validation/test_spher_harmonic_eval.py`. The coefficients file has one
row per degree-8 coefficient: set (1 real, 2 complex), `n`, `m`, real and
imaginary parts of `C` and `S`. The results file has one row per point: case,
coefficient set, point rows (3, or 2 for the terrain form), whether `a` and
`c` were passed, `a`, `c`, `systemType`, `spherDerivs`, `algorithm`, the
point, then `V`, the gradient and the column-major Hessian, real parts then
imaginary parts, `%.17g`. 26 cases (225 points): both coefficient sets, both
system types, spherical and Cartesian derivatives, all three algorithms
(points at 89.5 and -89.9 degrees and the pole exercise Pines' method), the
terrain form, and the EGM2008 defaults at Earth-scale ranges. Each case was
one MATLAB call, so the range/latitude reuse path ran.

## multiple_model.csv, multiple_model_imm_patched.csv

Produced by `scripts/matlab_capture/capture_multiple_model.m` with MATLAB
R2026a against commit `a9acd8f` (`multipleModelPred`/`multipleModelUpdate`).
Consumed by `tests/validation/test_multiple_model_matlab.py`. A 15-step
deterministic scenario with missed detections at steps 6 and 11: IMM, AMM
and GPB2 run three linear models of 4, 5 and 6 states (`numMixDims =
[4;4;6]`, so the 5-state model's last element does not mix); GPB1 runs
three 4-state models. One row per (algorithm, step): algorithm id (1 IMM,
2 AMM, 3 GPB1, 4 GPB2), step, the model probabilities, the merged state and
covariance, then every posterior state and covariance, column-major,
NaN-padded for GPB1, `%.17g`.

**`multiple_model_imm_patched.csv`** repeats the IMM run with one line of
`multipleModelUpdate.m` corrected: on a missed detection the IMM branch
returns `muPost=cBar/sum(cBar)` instead of `muPost=muPrev`. Unmodified
MATLAB keeps the prior probabilities there although the states were mixed,
while its own GPB1 and GPB2 branches propagate them; pytcl deliberately
implements the corrected behavior (see the `multiple_model_update` Notes).

## egm_geoid.csv, egm_ellips_param_to_grav.csv, egm_ellips_harmon.csv, egm_wgs84_t_coeffs.csv

Produced by `scripts/matlab_capture/capture_egm_geoid.m` with MATLAB R2026a
against commit `a9acd8f`, with `spherHarmonicEval` compiled from the in-tree
C++ (the `.m` takes minutes per point at degree 2190; the script checks the
MEX against the `.m` at degree 8 first). Consumed by
`tests/validation/test_egm_geoid_matlab.py`.

- `egm_geoid.csv`: `getEGMGeoidHeight` at 15 points (the 8 GeographicLib
  points of `tests/unit/test_egm_comprehensive.py`, both poles, Everest, the
  Andes, the Dead Sea, (0, 0) and the South Pacific). EGM2008 in all three
  tide systems with and without NGA's approximation, and EGM96 tide free.
  Columns: model (0 EGM2008, 1 EGM96), tideSys, useNGAApprox, patched,
  latitude (deg), longitude (deg), geoid height (m). The `patched=1` rows
  repeat the mean-tide runs with `9.9-26.9` corrected to `9.9-29.6` in a
  temporary copy of `getEGMGeoidHeight.m`; pytcl implements the corrected
  conversion. These need the coefficient files in the data directory.
- `egm_ellips_param_to_grav.csv`: `ellipsParam2Grav` at 6 points (x, y, z,
  U, g), then U0 of WGS84 and W0 of the EGM2008 geoid ellipsoid.
- `egm_ellips_harmon.csv`: `Cart2EllipsHarmon` and `getEllipsHarmAxes` at
  the same 6 points.
- `egm_wgs84_t_coeffs.csv`: `getEGMWGS84TCoeffs` at degree 10 for both
  models, with and without NGA's approximation, next to its input
  `getEGMGravCoeffs(10)`.

The script can also write the coefficient sets as NGA-format text
(`EGM2008.cof`, `EGM96.cof`, `Zeta-to-N_to2160_egm2008`, `corrcoef`) into a
data directory, `%.17g` so each double round-trips.

## egm_gravity.csv

Produced by `scripts/matlab_capture/capture_egm_gravity.m` with MATLAB
R2026a against commit `a9acd8f`, `spherHarmonicEval` compiled from the
in-tree C++ as for `egm_geoid.csv`. MATLAB has no functions for these
quantities, so the script composes them from `getEGMWGS84TCoeffs`,
`spherHarmonicEval`, `ellipsParam2Grav` and `getENUAxes`; the composition is
the definition pytcl implements. Consumed by
`tests/validation/test_egm_gravity.py`. One row per (degree, point): degree
(10, from `getEGMGravCoeffs(10)`, or 2190), latitude (deg), longitude (deg),
height (m), T, the disturbance vector `g - gamma` east/north/up, the scalar
disturbance `|g| - |gamma|` (m/s^2), the free-air anomaly `-dT/dr - 2T/r`
without T's degree-0 term (m/s^2), and the exact deflections xi, eta
(arcsec), `%.17g`. The degree-10 rows run without coefficient files.

## assignment_2d.csv, assignment_hungarian.csv, assignment_kbest.csv, assignment_3d.csv

Produced by `scripts/matlab_capture/capture_assignment.m` with MATLAB R2026a
against commit `a9acd8f`. `assign2D`, `assign2DHungarian`, `assign3D` and
`kBest2DAssign` (through `MurtyData`/`assign2DByCol`) ran their `.m`
implementations; no MEX was compiled. Consumed by
`tests/validation/test_assignment_matlab.py`. Inputs are seeded (`rng(20261217)`)
and stored next to the outputs. One line per quantity, `case,key,nRow,nCol,v...`
with values row-major, `%.17g`, `Inf`/`-Inf` as text. Keys: `C`, `maximize`,
`col4row`, `row4col`, `gain` (and `k` for k-best, whose `col4row`/`row4col`
have one column per solution; `dims`, `tuples`, `fStar`, `qStar`, `exitCode`
for 3D, with `C` flattened to `n1 x (n2*n3)` over the (j, k) pairs). An empty
`col4row` marks an infeasible problem (`gain` -1).

## filters_*.csv

Produced by `scripts/matlab_capture/capture_filters.m` with MATLAB R2026a
against commit `a9acd8f` (rng seed 20261218); every function ran its `.m`
implementation, no MEX. Consumed by `tests/validation/test_filters_matlab.py`.
One file per function, one line per quantity, `case,key,nRow,nCol,v...`
with values row-major and `%.17g`; a hypermatrix is one key per slice
(`H_1`, `H_2`, ...) and an empty matrix has `nRow=0`. Inputs are stored next
to the outputs; only the `h`/`f` function handles are mirrored in the test.

- `filters_kf_update.csv`, `filters_kf_predict.csv`: `KalmanUpdate`,
  `discKalPred`.
- `filters_ekf_update.csv`, `filters_ekf_predict.csv`: `EKFUpdate` (numIter
  0, analytic Jacobian), `discEKFPred`.
- `filters_sqrt_update.csv`, `filters_sqrt_predict.csv`: `sqrtKalmanUpdate`,
  `sqrtDiscKalPred`, including cases whose `SPred`/`SPrev` is rank-deficient
  (names starting `rank`).
- `filters_info_update.csv`, `filters_info_predict.csv`: `infoFilterUpdate`,
  `infoFilterDiscPred` (with and without the control `u`).
- `filters_hinf.csv`: `HInfinityUpdate`, including an `infeasible` case
  where its information matrix is indefinite.
- `filters_cub_update.csv`, `filters_cub_predict.csv`: `cubKalUpdate`,
  `discCubKalPred` with `thirdOrderCubPoints(n, 1)` (`third_*`) and with
  MATLAB's default `fifthOrderCubPoints` (`fifth_*`); `xi`/`w` are the points
  used.
- `filters_fir_coeffs.csv`: `KalmanFIRSmootherCoeffs`, `A`, `B`, `PkN` at
  several `kD`.
- `filters_sqrt_info_smoother.csv`: `sqrtInfoBatchSmoother` as shipped
  (`shipped_*`), with the Rw/Rwx index fixed (`idx_*`) and with the index
  fixed and the control dropped from the smoothing step (`idxu_*`). The
  shipped file returns NaN at its first smoothed step. `y` is `xDim x N` (or
  `xDim x 1` with `kD`), `PInv_k` the `k`-th information root.

## QMC Kalman samplers

Produced by `scripts/matlab_capture/capture_qmc_samplers.m` with MATLAB R2026a
against commit `a9acd8f`; every function ran its `.m` implementation. Consumed
by `tests/validation/test_qmc_kalman.py`. One line per quantity,
`case,key,nRow,nCol,v...`, row-major, `%.17g`; a hypermatrix is one key per
slice. `U` (`U_k` per component) is the `randn(xDim, N)` matrix the MATLAB call
consumed, re-checked at capture time to be the only draw; the tests pass it as
`normal_draws`. Only the `f`/`h` handles and the hooks are mirrored in the test.

- `qmc_samplers_predict.csv`: `discQMCKalPred`.
- `qmc_samplers_update.csv`: `QMCKalUpdate`.
- `qmc_samplers_meas_pred.csv`: `QMCKalMeasPred`, including a two-component
  bank (`bank2`). `PzPred_k`, `Pxz_k` are per-component slices.
- `qmc_samplers_pivot.csv`: `QMCKalUpdate` and `QMCKalMeasPred` on
  `P = [0.1 0.2; 0.2 1]` and on `B*B'` with `B = [.2 0 0; 1 .1 0; .3 .5 .2]`
  (cases `*_pivot3`), where `ldl` pivots. `S` is
  `cholSemiDef(P, 'lower', 1)`, not triangular; the tests pass the raw `U` as
  `normal_draws`.
- `qmc_samplers_factors.csv`: every covariance in the files above (case
  `predict_*`, `update_*`, `meas_pred_<case>_<k>`, `pivot`, `pivot3`) with
  `S0 = cholSemiDef(P, 'lower')` and `S1 = cholSemiDef(P, 'lower', 1)`, which
  pin scipy's `ldl` pivoting to MATLAB's.

## Dynamic models

Produced by `scripts/matlab_capture/capture_dynamic_models.m` with MATLAB R2026a
against commit `a9acd8f`; every function ran its `.m` implementation. Consumed by
`tests/validation/test_dynamic_models_matlab.py`. One line per quantity,
`case,key,nRow,nCol,v...`, row-major, `%.17g`; scalars are 1x1. MATLAB's state
order is derivative-major (`kron(F1, eye(numDim))`; `[x;y;xdot;ydot;omega]` for
`FCoordTurn2D`), pytcl's is interleaved, so the tests reorder.

- `dynamic_models_coord_turn.csv`: `FCoordTurn2D(T, [10;-4;3;-2;omega])` on its
  defaults (`TurnRate`, `discPoint=0`, `tauTurn=Inf`), including `omega` of 0,
  1e-12, 5e-11 and 1e-9. `T`, `omega`, `F` (5x5).
- `dynamic_models_poly_kal.csv`: `FPolyKal(T, (order+1)*numDim, order)` for
  `order` 0-3 and `numDim` 1-3. `T`, `order`, `numDim`, `F`.
- `dynamic_models_gauss_markov.csv`: `FGaussMarkov(T, 3*numDim, tau, 2)`,
  including `T=0` (identity) and small `T/tau`. `T`, `tau`, `numDim`, `F`.

## Gaussian cubature points

Produced by `scripts/matlab_capture/capture_gauss_cubature.m` with MATLAB R2026a
against commit `a9acd8f`; every function ran its `.m` implementation. Consumed
by the `*AgainstMatlab` classes in `tests/unit/test_cubature_points.py`. Same line
format as above. `xi` is `numDim x numPoints` and `w` is `numPoints x 1`.
`randomize` is always false.

- `cubature_second_order.csv`: `secondOrderCubPoints(numDim, w0, alpha)`; the
  defaults are written out (`w0=1/3`, `alpha=1`).
- `cubature_fifth_order.csv`: `fifthOrderCubPoints(numDim, 3)`, Stroud's
  E_n^{r^2} 5-2, for `numDim` 2-6. MATLAB's default algorithm is a different
  rule, and algorithm 3 errors at `numDim=1`.
- `cubature_fourteenth_order.csv`: `fourteenthOrderCubPoints(3, beta)`; `ftodef`
  is the default `beta`.
- `cubature_spher_surf.csv`: `spherSurfPoints2GaussPoints(xiSurf, wSurf, order,
  beta)` on MATLAB's own `thirdOrderSpherSurfCubPoints`,
  `fifthOrderSpherSurfCubPoints`, `seventhOrderSpherSurfCubPoints` and
  `fourteenthOrderSpherSurfCubPoints`. `wSurf` sums to the sphere's area. Cases
  with `ceil((order+1)/2)` odd (`order` 5) have a zero radial node and weights
  that do not sum to the weighting function's mass; that is MATLAB's, kept as
  captured.
- `cubature_arb_order.csv`: `arbOrderGaussCubPoints(numDim, n, beta, algorithm)`
  for algorithms 0 and 1; `ao14` and `ao15` (algorithm 1, odd `n`) show the same
  mass defect.
- `cubature_student_t.csv`: `thirdOrderStudentTCubPoints(mu, SR, nu)`.
- `cubature_genz_keister.csv`: `GenzKeisterPoints(numDim, m, algorithm, epsVal)`
  for both tabulated generators, including `epsVal` of 1e-3, 1e-2 and 0;
  `epsVal` is written as `eps(1)` where MATLAB's default applies. `gkdef` is the
  default algorithm.
- `cubature_transform.csv`: `transformCubPoints(xi, mu, S)`; `xiT` is the output.
- `cubature_moments.csv`: `calcCubPointMoments(z, S, h, xi, w)` for four maps
  mirrored in the test. `cm4` passes `xi=[]`, so MATLAB used its default
  `fifthOrderCubPoints(numDim)` points (written as `xi`, `w`, `default=1`).

## Atmosphere, gravity, time scales, rotations, coordinates and orbits

Produced by `scripts/matlab_capture/capture_geo_tier2.m` with MATLAB R2026a
against commit `a9acd8f`. Consumed by `tests/validation/test_geo_tier2_matlab.py`.
Same line format as above, except the `gasNames` rows, whose values are
strings. The quaternion, coordinate, Kepler-equation and orbit fixtures
(the last five entries) call plain `.m` files and no MEX. For the atmosphere
and time-scale fixtures, several of those functions are stubs in the MATLAB
tree ("only implemented as a mexed C function"), so the capture used compiled
MEX files:
`NRLMSISE00GasTemp` is the MEX shipped in `0_Compiled_Code`; `TT2GMST`,
`TT2GAST`, `ITRS2TIRS`, `GCRS2ITRS`, `TT2TDB`, the UTC/TAI/TT conversions
and `UTC2Cal`/`cumLeapSec` were compiled from the in-tree C sources and SOFA
into a scratch folder (recipe in the script header).

- `geo_sidereal_gmst_gast.csv`: `TT2GMST` and `TT2GAST` (version 2006,
  `deltaT` given) at 12 epochs from 1962 to 2050 and `deltaT` of 0, 69.184 and
  -3.2 s. `Jul`, `deltaT`, `GMST`, `GAST`.
- `geo_sidereal_local.csv`: `TT2LMST` and `TT2LAST` for `rObsITRS =
  ellips2Cart([lat;lon;120])` with `xpyp=[0;0]`. `Jul`, `deltaT`, `latLonAlt`,
  `LMST`, `LAST`. MATLAB wraps to [-pi, pi).
- `geo_sidereal_polar.csv`: the same with nonzero `xpyp`, to size what pytcl's
  longitude-only form leaves out. Adds `xpyp`.
- `geo_msis_gas_temp.csv`: `NRLMSISE00GasTemp(day, sec, lla)` at defaults over
  five days, five seconds (including 90000, clipped) and six locations from
  0 to 1000 km. `day`, `sec`, `lla`, `t` (2), `d` (9), `gas` (8) and
  `gasNames`. The `msisign*` cases also pass `AP`, `F107`, `F107A` (`apF107F107A`);
  their output equals the defaults, because the MEX ignores them.
- `geo_zeta_to_n.csv`: `getEGMZeta2NCoeffs(M, modelType)` for EGM2008
  (`M=2160`) and EGM96 (`M=360`), as `(n, m)` pairs `nm` (2 x K) with `C` and
  `S` (1 x K): every pair to degree 20 plus high-degree samples up to the
  maximum. MATLAB read its `.mat` cache of NGA's file. The capture asserts that
  `M=20` equals the prefix of the full vector.
- `geo_zeta_egm2008_to20.txt`, `geo_zeta_egm96_to20.txt`: the first 231 lines
  (degrees 0-20) of NGA's `Zeta-to-N_to2160_egm2008` and `corrcoef`, verbatim,
  so the pytcl file parser is tested without the 130 MB file.
- `geo_jacchia_e2e.csv`: `jacchiaAtmosParam` end to end, run from a patched
  copy (as shipped it reads `deltaTTUT1`, `xpyp` and `dXdY` that it never
  assigns; the copy fills them from `getEOP`) with `readJPLEphem` reading JPL
  DE440. `Jul` (UTC), `point`, `flux` (F10, F10b, Kp), `out` (`rho`, `P` in kPa,
  `T`, `Te`, solar declination, local hour angle).
- `geo_quaternion.csv`: `quat2RotMat(q, 'right')` and `rotMat2Quat(R, 'right')`.
  `qm*` cases: 16 unit quaternions `q`, `R`, and `qBack = rotMat2Quat(R)`; `rm*`
  cases: 99 axis-angle rotations (9 axes, 11 angles including `pi - 1e-6`,
  `pi - 1e-9`, `pi`) with `axis`, `angle`, `Rin` and `qOut`.
- `geo_coordinates.csv`: `Cart2Sphere` (`systemType` 0 to 3), `Cart2Pol`
  (0, 1), `pol2Cart` (0, 1), `ellips2Cart` (WGS-84 and a Hayford ellipsoid),
  and `ECEF2ENU`, `ECEF2NED`, `ENU2ECEF`, `NED2ECEF` about eight references
  (`frame0` to `frame7`: equator, mid-latitudes, 1e-9 and 1e-7 rad from the
  poles, exactly the pole, a negative and a high height, one Hayford).
  Cases `sphere`, `pol`, `polcart` (inputs `pts`, outputs `sys<n>`),
  `ellips`, and `frame<k>` (`ref`, `a`, `f`, `ecef`, `enu`, `ned`, `M`,
  `localIn`, `ecefFromEnu`, `ecefFromNed`).
- `geo_kepler_equation.csv`: `solveKeplersEq(M, e)` with the default equation:
  nine elliptic eccentricities from 0 to `1 - 1e-9` (`ell*`, 20 values of `M`
  including negative and above `2*pi`) and six hyperbolic ones from `1 + 1e-9`
  to 50 (`hyp*`, 14 values of `M` from -1e5 to 1e5). `e`, `M`, `E`.
- `geo_orbits.csv`: 18 orbits (`orb*`). `cls` = `[a (km); e; i; Omega; omega;
  nu]` (negative `a` for hyperbolas), `univIn` = Gooding universal elements
  `[GM/a; a(1-e); i; Omega; omega; tau]` in meters built from it with
  `GM = 3.986004418e14`, `state` = `orbEls2State(univIn, dT)` for `dT`,
  `univOut` and `nuOut` = `state2OrbEls` of the first state and its true
  anomaly, `prop` = `propagateOrbitKepler(state0, dTprop)`.
- `geo_orbits_degenerate.csv`: eight exactly equatorial states (z = 0;
  prograde and retrograde, circular and eccentric): `state`, `retro`,
  `univOut`, `nuOut`, `dTprop`, `prop`.

## Tier 3 (special functions, polynomials, matrix routines)

Producer: `scripts/matlab_capture/capture_tier3.m` (MATLAB R2026a, matlab-tcl
a9acd8f, no MEX: `wrapRange`, `NALegendreCosRat`, `normHelmholtz`,
`matrixRank`, `BellNumber`, `CatalanNumber`, `subfactorial`,
`triangleArea`, `NMEAChecksum`, `calcNEES` and
`calcRMSE` ran as `.m`). Consumer: `tests/validation/test_tier3_matlab.py`.
Format: `case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`.

- `tier3_jacobi.csv`: `JacobiEllipticFuncVals(x, m)` for 11 values of `m`
  (including `m < 0`, `m > 1`, `m = 1`, `1 - 1e-9`) and 11 values of `x` from
  -5 to 5. `m`, `x`, `sn`, `cn`, `dn`.
- `tier3_na_legendre.csv`: `NALegendreCosRat(theta, M, scal)`, 12 cases
  (`M` 0 to 60, `scal` 1, 1e-100, 1e-280). `args`, `P`, `dP`, `d2P`, each
  `(M+1) x (M+1)` with zeros above the diagonal in `n`.
- `tier3_norm_helmholtz.csv`: `normHelmholtz(u, M, scal)`, 10 cases. `args`,
  `H`, `dH`, `d2H`, `d3H`.
- `tier3_wrap_range.csv`: `wrapRange(vals, lo, hi)` (`mirrorWrap=false`) over
  7 ranges, with values at and one ulp around both bounds, large multiples,
  `Inf` and `NaN`. `range`, `vals`, `out`.
- `tier3_marcum_q.csv`: one case `grid` of 342 points `(mu, alpha, beta)`
  with integer `mu` in {1, 2, 5, 20}, `alpha` 0 to 1000 and `beta` from
  `alpha - 8` to `alpha + 40`. `Q`, `oneMinus` (`returnOneMinus=true`) and
  `warned` (1 when MATLAB warned about iterations).
- `tier3_debye.csv`: `Debye(x, n)` (kind 1: the raw integral) for `n` in
  {1, 2, 3, 4, 5, 8, 12} and 15 values of `x` from -20 to 700.
- `tier3_chol_semi_def.csv`: `cholSemiDef(A, 'lower')` and `'upper'` (method
  0) for 15 matrices: positive definite, ill conditioned (`hilb`), rank
  deficient, slightly indefinite and indefinite.
- `tier3_nullspace.csv`: `nullspace(A)` (`R`, `L`) and `nullspace(A, 3)`
  (`R3`, `L3`) for 8 matrices. `nullspace` of a single row errors in MATLAB
  (`matrixRank.m` line 41); the capture asserts the error.
- `tier3_tls.csv`: `totalLeastSquares(A, b)` (`X`, `E0`, `R0`) for 5 cases.
- `tier3_matrix_ops.csv`: `commutationMatrix(m, n)` (`K_m_n`),
  `duplicationMatrix(n)` (`D_n`), `eliminationMatrix(n)` (`L_n`).
- `tier3_combinatorics.csv`: `BellNumber(n)` for 49 values of `n` (0 to 40, 60
  to 250; `Inf` from 219), `CatalanNumber(n)` for 44 and `subfactorial(n)` for
  45 values. Cases `bell`, `catalan`, `subfactorial`; `n`, `val`. All three
  ran as `.m`.
- `tier3_triangle_area.csv`: `triangleArea` for 10 triangles (ccw, cw,
  degenerate, far from the origin, tiny): `v1`, `v2`, `v3`, `A`, `Apos`
  (`onlyPositive = true`), `dAdv1` and `dAdv1pos` (gradient, signed and
  `onlyPositive`).
- `tier3_nmea.csv`: `NMEAChecksum` for 17 sentences, as character codes
  (`sentence`, `checksum`; an empty `checksum` is MATLAB's `[]`).
- `tier3_nees_rmse.csv`: `calcNEES` and `calcRMSE` for four cases from
  `rng(5)`: `col` (one run, column truth, constant `P`), `per` (per-sample
  truth and `P`), `runs` (2 runs by 4 samples), `singular` (`calcNEES` only,
  rank-deficient `P`). 3-D arrays are stored as `xDim x (N*S)` with column
  `s*N + n`.

## Time scales

Producer: `scripts/matlab_capture/capture_time_scales.m` (MATLAB R2026a,
matlab-tcl a9acd8f). `UTC2TAI`, `TAI2UTC`, `TAI2TT`, `TT2TAI`, `TT2TDB`,
`TDB2TT`, `TT2TCG`, `TCG2TT`, `TDB2TCB`, `TCB2TDB`, `BesselEpoch2TDB`,
`TDB2BesselEpoch`, `JulDate2JulEpoch`, `JulEpoch2JulDate` and `Cal2UTC` are
MEX-only and were compiled from the in-tree SOFA sources into a scratch folder
(recipe in the script header); `UTC2TT`, `TT2UTC`, `UTC2GPS`, `GPS2UTC`,
`TAI2GPS` and `GPS2TAI` ran as `.m`. Consumer:
`tests/validation/test_time_scales_matlab.py`. Format:
`case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`.

- `time_utc_chain.csv`: 14 UTC two-part dates (the 2016-12-31 leap-second day,
  including inside the leap second, 1965 drift era, 1972-01-01 and just before,
  split variants, dubious years 1959-11-27 and 2050): `utc`, `warned`, `tai`,
  `tt`, `gps`, and `utc_from_tai`, `utc_from_tt`, `utc_from_gps` back.
- `time_tai_tt_gps.csv`: 7 two-part dates through `TAI2TT`, `TT2TAI`,
  `TAI2GPS`, `GPS2TAI` (each applied to the same input).
- `time_relativistic.csv`: 7 TT dates by `deltaTTUT1` in {0, 69.184} by three
  clocks (geocenter, equator at 90 E, 40 N 105 W) through `TT2TDB` and
  `TDB2TT` (`jul`, `deltaT`, `clock` as a TIRS position in meters, `tdb`,
  `tt_from_tdb_input`), and each date through `TT2TCG`, `TCG2TT`, `TDB2TCB`,
  `TCB2TDB`. The MEX files divide `clockLoc` by 1000 in place, so each call was
  given a fresh copy.
- `time_epochs.csv`: `BesselEpoch2TDB` (`bes*`), `JulEpoch2JulDate` (`jep*`)
  and `TDB2BesselEpoch`, `JulDate2JulEpoch` (`dat*`).
- `time_cal2utc.csv`: `Cal2UTC` for 8 calendar times, including 23:59:60.5 on
  2016-12-31.

## Navigation

Producer: `scripts/matlab_capture/capture_navigation.m` (MATLAB R2026a,
matlab-tcl a9acd8f; every function is a `.m` and ran as shipped). Consumer:
`tests/validation/test_navigation_matlab.py`. Format:
`case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`; a 0x0 quantity is an empty
MATLAB result. WGS84 and a 6,371,000 m sphere, passed explicitly.

- `nav_geodetic.csv`: 13 `indirectGeodeticProb` pairs (`inv*`, `in` = lat1,
  lon1, lat2, lon2: `az1`, `dist`, `az2`) and 8 `directGeodeticProb` cases
  (`dir*`, `in` = lat, lon, az, dist: `latLon`, `azEnd`), plus 2 indirect
  pairs on a prolate ellipsoid with f = -1/300 (`pinv*`). MATLAB is wrong on
  `inv12`, `inv13` (nearly antipodal, lat2 = -lat1) and both `pinv*`.
- `nav_rhumb.csv`: 7 `directRhumbProblem` (algorithm 0, `carlton`) and
  `directRhumbSpherProblem` (`spher`) cases (`rdir*`, `in` = lat, lon, az,
  dist), including a 270-degree and an 89.9999-degree heading; 8
  `indirectRhumbProblem` (height 0: `az`, `dist`) and
  `indirectRhumbSpherProblem` (`sphAz`, `sphDist`) pairs (`rinv*`).
- `nav_great_circle.csv`: 8 `greatCircleAzimuth` (algorithm 2: `azStart`,
  `azEnd`) and `greatCircleDistance` (formula 0: `dist`) pairs (`gc*`), and 5
  `greatCircleIntersect` cases (`gcx*`, `in` = lat1, lon1, az1, lat2, lon2,
  az2: `latLon`, `sAX`, `sCX`).
- `nav_rhumb_intersect.csv`: 8 `rhumbIntersect` cases (`rx*`). `rx6`
  (parallel headings) and `rx7` (lines that meet only backward) have no
  intersection; `rx8` meets east of the antimeridian.

## Distributions and special functions

Producer: `scripts/matlab_capture/capture_distributions.m` (MATLAB R2026a,
matlab-tcl a9acd8f; every function is a `.m` and ran as shipped). Consumer:
`tests/validation/test_distributions_matlab.py`. Format:
`case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`. Only methods pytcl also
has are captured; MATLAB's noncentral and generalized parameters stay at
their central defaults.

- `dist_univariate.csv`: one case per distribution (`beta`, `chi2`, `expon`,
  `gamma`, `gauss`, `poisson`, `studentt`, `uniform`, `vonmises`) with
  `params` (MATLAB's argument order), `x`, `pdf` (PMF for Poisson), `cdf`,
  `p`, `invcdf`, `mean` and `var` where MATLAB has the method. `vonmises`
  also has `cdfFromMuMinusPi`, the CDF with start angle mu - pi.
- `dist_multivariate.csv`: `GaussianD` PDF and logPDF in 2-D (`mvn`),
  `GaussianMixtureD` PDF, mean and covariance (`gmm`), and `WishartD` PDF
  and mean (`wishart`).
- `special_functions.csv`: `erfI` on real (`erfi`) and complex
  (`erfiComplex`) arguments, `fallingFactorial` (`falling`, `xn` = x, n;
  MATLAB rejects x < -1), `polygamma` orders 0-3 including negative
  arguments (`polygamma0`..`polygamma3`), and `vec`.

## Geomagnetic coefficients, UTM zones and NRLMSISE-00 pressure altitude

Producer: `scripts/matlab_capture/capture_coeffs_utm_msis.m` (MATLAB R2026a,
matlab-tcl a9acd8f; `getIGRFCoeffs`, `getWMMCoeffs` and `findUTMZone` are
`.m` files; `NRLMSISE00Alt4Pres` is the MEX in `0_Compiled_Code`). Consumer:
`tests/validation/test_coeffs_utm_msis_matlab.py`. Format:
`case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`.

- `magnetic_coeffs.csv`: `getIGRFCoeffs(year, false)` at 10 years (`igrf*`,
  including 1895 and 2031), `getWMMCoeffs(year, false, 0)` at 3 (`wmm*`) and
  `getWMMCoeffs(year, false, 1)` at 2 (`wmmhr*`), each `C` and `S` in Tesla
  in ClusterSet order (n = 0..M, m = 0..n). The WMMHR rows keep degrees
  0-20 and 133, with their 1-based indices in `idx`.
- `utm_zone.csv`: 30 points (`utm*`, `latLon` in radians) with `zone`
  (`hemisphereFlip` false), `zoneFlip` (true) and `invalidLat`.
- `nrlmsise_alt4pres.csv`: 5 cases (`msis*`, `in` = day, second, pressure
  in Pa, lat, lon in radians, Ap, F107, F107A) with `altitude`, `t` and `d`.
  The MEX solves for 1e4 times the pressure and ignores F107 and F107A
  (#329).

## SGP4

Producer: `scripts/matlab_capture/capture_sgp4.m` (MATLAB R2026a,
matlab-tcl a9acd8f; `propagateOrbitSGP4` is a MEX built from the in-tree
Vallado `SGP4.cpp` with a force-included shim for its MSVC-only calls, as
the script header describes; `TLE2SGP4OrbEls` needs the time-scale MEX
files). Consumer: `tests/validation/test_sgp4_matlab.py`, which also holds
the TLE lines. Format: `case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`.

- `sgp4.csv`: 8 TLEs (near-earth, sub-220 km perigee, GEO, Molniya, GPS,
  two non-resonant deep-space orbits, Vallado's 11801) with `el` (the
  `TLE2SGP4OrbEls` elements), `dt` (seconds, -1 to +3 days), and 6xN TEME
  states in m and m/s with error codes for MATLAB's TT epoch (`xTT`,
  `errTT`) and the TLE's UTC epoch (`xUTC`, `errUTC`); `opsMode=1`,
  `gravityModel=0`. MATLAB ignores BSTAR (#331).

## k-d tree, metric tree and k-means

Producer: `scripts/matlab_capture/capture_containers_kmeans.m` (MATLAB
R2026a, matlab-tcl a9acd8f; the MATLAB implementations of `kdTree` and
`metricTree`, with no C++ MEX compiled; `kMeanspp` is a `.m`). Consumer:
`tests/validation/test_containers_kmeans_matlab.py`. Format:
`case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`; indices are 0-based and
an empty result is a 0x0 quantity.

- `kdtree.csv`: a Gaussian 3-D set (`gauss3`) and an integer-valued 2-D set
  (`grid2`, with ties and points on box faces), each with `findmBestNN`
  (`queries`, `m`, `knnIdx`, `knnDistSq`) and 4 boxes (`boxMin`, `boxMax`
  rows; sorted `rangeQuery` indices `box1`..`box4`; `rangeCount` `counts`).
- `metrictree.csv`: `searchRadius` on 250 3-D points (`vp`: `data`,
  `queries`, `radius`, sorted `found1`..`found5`).
- `kmeans.csv`: `kMeanspp` on four well-separated 2-D clusters (`km`:
  `data`, `K`, `mu` sorted by first coordinate, `w`, `cost`, `labels`
  matching that order, covariances `P1`..`P4`).

## JPL DE440 ephemeris

Producer: `scripts/matlab_capture/capture_jpl_ephem.m` (MATLAB R2026a,
matlab-tcl a9acd8f; `readJPLEphem` is a `.m`, run on JPL's raw binary
DE440t file `linux_p1550p2650.440t`, which is not committed; its source and
size are in the script header). Consumer:
`tests/validation/test_jpl_ephem_matlab.py`, which needs `de440.bsp` in
`~/.jplephem`. Format: `case,key,nRow,nCol,v1,v2,...` row-major, `%.17g`.

- `jpl_ephem.csv`: `epochs` (`tdb`, five two-part TDB dates from 1600 to
  2600, one of them fractional) and, for 10 object/center pairs
  (`obj<n>_ctr<m>`: Mercury, Venus, Earth, Mars, Jupiter, Neptune, the Moon,
  the Sun and the Earth-Moon barycenter from the solar system barycenter, and
  the Moon from the Earth), `pv`, 6x5 position and velocity in AU and
  AU/day.

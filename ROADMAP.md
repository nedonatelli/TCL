# TCL (Tracker Component Library) - Development Roadmap

**Current Version:** v2.13.0, released 15 December 2026
**Test Suite:** 13,000+ tests passing, ty-checked; every exported function is reached by a test with no standing exemptions (enforced by `tests/contract/test_public_api_coverage.py`, so the count tracks the surface automatically)
**Status:** MATLAB parity is the project's focus. The core tracking
workflow (filter, associate, track, evaluate, in Earth-referenced
coordinates) is ported and oracle-validated, but only 310 of the MATLAB
library's 1,841 files (17%) have a declared port (a lower bound on
coverage), each compared against MATLAB's own output. The per-area accounting
is `docs/matlab_parity_inventory.rst`, which supersedes any
"feature-complete parity" phrasing; the backlog below lists what is still
absent, weak or divergent, by MATLAB directory. Per-release feature
summaries live in the CHANGELOG, not here.

This document covers **planned and future work only**. For what has already shipped, see
[CHANGELOG.md](CHANGELOG.md), the [GitHub releases](https://github.com/nedonatelli/TCL/releases),
and git history.

---

## Table of Contents

1. [Next Release](#next-release)
2. [Parity Backlog by MATLAB Area](#parity-backlog-by-matlab-area)
3. [Beyond Parity (Not Scheduled)](#beyond-parity-not-scheduled)
4. [Known Issues & Planned Fixes](#known-issues--planned-fixes)
5. [Long-Term Vision](#long-term-vision)
6. [Community Contribution Priorities](#community-contribution-priorities)
7. [Contributing](#contributing)

---

## Next Release

### v2.14.0 -- in progress

<!-- docs/roadmap.rst includes everything from here to the end marker. -->
<!-- roadmap-next:start -->

The v2.14.0 release is about MATLAB parity. What has landed so far is in
the CHANGELOG's [Unreleased] section. Still open for it:

- **MATLAB comparisons for the remaining ports.** 56 ported functions
  have no test comparing them against MATLAB yet; they are listed in
  `tests/contract/matlab_parity_baseline.txt`, which the CI gate keeps
  from growing.
- **IRI via a PyIRI port** (#282), replacing `simple_iri`, whose TEC is
  up to 12.4x off PyIRI. The port covers PyIRI's legacy CCIR/URSI path
  (MIT): F2/F1/E/Es parameters, the Epstein electron density profile and
  vertical TEC, about 1,800 lines plus ~3 MB of ASCII coefficients, with
  modip from pytcl's existing IGRF. PyIRI's newer spherical-harmonic
  models (netCDF coefficients) are a separate step.
- **`generalized_hypergeometric` overflow** (#308): it returns `inf`
  for a finite value near 1e307.

<!-- roadmap-next:end -->

---

## Parity Backlog by MATLAB Area

Each entry is a MATLAB TCL function or directory (at commit `a9acd8f`)
with no pytcl counterpart, or with one that is weak or divergent. Every
gap was checked against `pytcl/` by name and by synonym; the MATLAB
source is the spec. No dates are attached because none have been decided.

### Cross-cutting

- **MATLAB comparisons for ported functions.** The 56 entries of
  `tests/contract/matlab_parity_baseline.txt` (v2.14.0 above).
- **Refresh `docs/matlab_parity_inventory.rst`.** Some of its "Missing"
  notes predate ports from v2.9.0 on; this backlog is the checked list.

### Dynamic_Estimation

- **Absent filter families:** progressive Gaussian update
  (`progressivGaussUpdate.m`), pure propagation (`purePropUpdate.m`,
  `purePropDiscPred.m`), reduced-state and separated-covariance filters
  (`reducedState*.m`, `separatedCov*.m`), divided-difference filters
  (`sqrtDDF*.m`), the square-root EKF (`sqrtEKFUpdate.m`,
  `sqrtDiscEKFPred.m`), extended and cubature information filters
  (`EIFUpdate.m`, `discEIFPred.m`, `cubInfoUpdate.m`,
  `discCubInfoPred.m`), the Gaussian particle filter
  (`GaussPartFilterUpdate.m`, `GaussPartFilterPred.m`) and the
  non-additive square-root cubature filter
  (`sqrtCubKalNonAdditiveUpdate.m`, `sqrtDiscCubKalNonAdditivePred.m`).
- **`Measurement_Update/Update_Parts`:** 27 of its 30 files (separate gain,
  measurement-prediction and update-with-prediction entry points); only
  the three QMC files are ported.
- **Continuous-time propagation:** all six `State_Propagation/Continuous_Time`
  files (`CDEKFPred.m`, `sqrtCDEKFPred.m`, `momentMatchPred.m` and the
  stochastic Taylor cubature predictors).
- **Smaller pieces:** `onePointCartInit.m`, `fixedGainUpdate.m`,
  `findAsymptoticGain.m`, `calcMissedGateCov.m`, and
  `polyMeasConvertAsync.m` (needs the external-solver bridge; see
  Static_Estimation).

### Dynamic_Models

- **Gauss-Markov at orders other than 2.** `FGaussMarkov.m` and
  `QGaussMarkov.m` are arbitrary-order; pytcl has only the order-2 Singer
  case, with no `order` argument. `aGaussMarkov.m` is unported.
- **Maneuver and drift models:** weave (`aWeave.m` and its helpers),
  spiral (`aSpiral.m`, `aSpiralSimp.m`), `aCircTurn.m`,
  `aSpherManeuver.m`, the non-Cartesian constant-velocity drifts
  (`aCVPolar.m`, `aCVRu2D.m`, `aCVRuv.m`, `aCVSpherical.m`), J1/J2
  gravity drifts and geodesic Brownian motion (`aGeoBrownian.m`).
- **Discrete models:** Van Keuk (`FVanKeuk.m`, `QVanKeuk.m`), Taylor
  series (`FTaylor.m`, `QTaylor.m`, `HessTaylor.m`) and the 2D
  polar-linear family (`FPolarLin2D.m`, `QPolarLin2D.m` and relatives).
- **Divergent polar coordinated turn:** `f_coord_turn_polar` is not the
  Jacobian of the polar coordinated-turn propagation (gh-25);
  `FPolarCoordTurn2D.m`, `JacobPolarCoordTurn2D.m` and
  `QPolarCoordTurn2D.m` are unported.
- **Flat-to-curved-Earth dynamics:** `aDynFlat2CurvedUDet.m`,
  `aDynFlat2CurvedUDyn.m`, `flatEarthPropagationBias.m`,
  `makeConstSpeedLevelCurvedEarthTraj.m`.
- **Tooling:** constrained-endpoint trajectory generators
  (`meanLinTrajConstEnds.m`, `randLinTrajConstEnds.m`),
  `processNoiseSuggest.m`, process-noise covariance estimation
  (`ICMCovEst.m`, `MDCMCovEst.m`), `sampleDiscProp.m`.

### Assignment_Algorithms

- **Other assignment problems:** bottleneck (`linBottleneckAssign.m`,
  `lexBottleneckAssign.m`), `knapsack01DP.m`,
  `solveTransportationProblem.m`, the stable-matching family
  (`assign2DStable.m`, `assignStableRoommates.m`, `stableHouseAlloc.m`),
  `unifStaticWeapon2TarAssign.m`.
- **2D/3D variants:** `kCard2DAssign.m`, `invAssign2D.m`,
  `semiAssign2D.m`, `assign3DBB.m`, `assign3DBF.m`, `assign3DLB.m`,
  `assign3DTrans.m`, and the hypothesis counters (`num2DTarMeasHyps.m`
  family).
- **Cost matrices and association probabilities:** the missed-detection
  likelihood-ratio builders (`makeStandardLRMatHyps.m`,
  `makeStandardCartOnlyLRMatHyps.m`), probabilities beyond JPDA
  (`calc2DAssignmentProbs.m`, `calc2DAssignmentProbsApprox.m`,
  `calcStarBetasBF.m`, `calcStarBetaskBest.m`), Set JPDA
  (`calcSetJPDAUpdate.m`; `jpda_update` is plain JPDA), and
  `singleScanUpdate.m` / `singleScanUpdateWithExistence.m`.

### Coordinate_Systems

- **Time:** the calendar and timezone utilities (`getTimeZoneInfo.m`,
  `getTimeZoneList.m`, `dateOfEaster.m`, `dayOfWeek4Cal.m`,
  `isLeapYear.m` and relatives).
- **Projections:** bipolar (`Cart2Bipolar.m`), gnomonic
  (`spher2GnomonicProj.m`, `Cart2RSpherGnomonicProj.m`), orthographic and
  perspective (`spher2OrthographicProj.m`, `ellips2PerspectiveProj.m`),
  and the projection Jacobians (`calcAzEquidistantCartJacob.m`,
  `calcPolarAzEquidistJacob.m`, `calcSpherGnomonicCartJacob.m`).
- **Coordinate systems:** `Latitude_Conversion` (conformal, isometric,
  reduced and spherical latitudes; pytcl has only private helpers), the
  generalized barycentric coordinates (Wachspress, mean-value,
  maximum-entropy, complex; pytcl has triangle barycentric only), TDOA
  coordinates (`Cart2TDOASphere.m`, `TDOASpher2Cart.m` and the 2D polar
  pair), hyperspherical coordinates and the `Beams` directory.
- **State conversions** other than r-u-v (`stateCart2Sphere.m`,
  `stateCart2Pol.m`, `stateCart2Ru2D.m` and inverses; `state2SpherRR.m`
  and relatives).
- **Relativity:** the Lorentz transforms with their gradients and
  Hessians, and `relVecAdd.m`.
- **Celestial and terrestrial frames:** the CIRS/TIRS, BCRS and
  galactic/ecliptic transforms (`GCRS2CIRS.m`, `GCRS2BCRS.m`, `ICRS2G.m`
  and relatives). pytcl's GCRF/ITRF/TEME chain is its own IAU 1976/1980
  implementation, not a port.
- **Other:** RF transform-parameter estimation (`findRFTransParam*.m`,
  `findTransParam.m`) and four of the five `Osculating_Coordinates` files.

### Mathematical_Functions

- **Cubature points remainder.** Within the ported region-cubature subset
  (Cube_Space / Simplex / Sphere / Spherical_Surface), the 48
  dimension-specialized subdirectory files (fixed 2D/3D formulas in Cube/,
  Square/, Tetrahedra/, Triangles/), deferred pending a consumer that
  needs their smaller point counts. Outside it, `Prism` (10 files),
  `Pyramid` (10), `Cross_Polytope` (3), `Exp_Weight` (3),
  `Weighted_Ellipse` (3), `Hexagon` (2) and `Spherical_Shell` (2), none
  ported, plus the loose single-region rules `thirdOrderTorusCubPoints.m`
  and `thirdOrderNDimShellCubPoints.m` and the remaining 1-D quadrature
  helpers.
- **Polynomials:** the remainder of the 55-file directory beyond the
  multivariate-system solvers in `polynomials/multivariate.py`.
- **Signal processing:** the 17-file `Array_Processing` subtree
  (tapering, beam patterns, subarray weights).
- **Basic matrix operations:** the `Joint_Matrix_Diagonalization` and
  `Tensors` subtrees and most of the remaining files.
- **Combinatorics:** `getNextPermutation.m` (Heap's order with a state
  struct; `next_permutation` is a different algorithm) and most of the
  113 files.
- **Statistics:** 11 distribution classes (plus the base class) against
  the 54 files in `Statistics/Distributions`.
- **Graph algorithms** other than min-cost flow (`DijkstraAlg.m`,
  `BellmanFordAlg.m`, `ViterbiAlg.m`, `solveMaxFlowEdmondsKarp.m`,
  `maxCardBipartMatching.m` and relatives).
- **Whole directories with no port:** `Differential_Equations`
  (Runge-Kutta, Runge-Kutta-Nystrom and Rosenbrock integrators),
  `Continuous_Optimization`, `Discrete_Optimization`,
  `Accurate_Arithmetic`, `Dual_Quaternions`, `Homotopy`,
  `Operations_on_Sequences`, `Random_Graphs` and `Slope_Functions`.
  (`Sorting` and `Searching` are superseded by numpy.)
- **Thin:** geometry beyond basics and most specific integrals and
  derivatives.

### Astronomical_Code

- **Absent:** `getHipparcosCat.m`, star-catalog observation
  (`starCat2Obs.m`, `changeEpoch.m`), aberration and light deflection
  (`aberCorr.m`, `lightDeflectCorr.m`), EOP acquisition (`getEOP.m`;
  pytcl defaults `deltaT` and polar motion to 0), angles-only initial
  orbit determination (`orbDet3Dir.m`), `solveEquinoctialKeplersEq.m`,
  `find2ImpTransferOrb.m`, `DelaunayVar.m`,
  `approxGeoSyncVisibleRange.m`, `spher2CartOrbitCubature.m`,
  `EGM08EarthAccel.m`.
- **Divergent:** pytcl solves Lambert's problem with its own algorithms
  (`lambert_universal`, `lambert_izzo`), not `orbVelDet2Pt.m` and its
  ECEF option; equinoctial elements, parabolic and rectilinear orbits,
  and `solveKeplersEq`'s `eqSel` 2 and 3 are unported.

### Atmosphere_and_Refraction

- `standardAtmosParam.m` (refractivity, density and pressure from
  NRLMSISE-00), `atmosParam4GasTemp.m`, `extrapMSLPresTemp.m`, and the
  three `Design_of_Lenses` files.

### Gravity

- Lunar gravity coefficients (`getMoonGravCoeffs.m`), the polar-motion and
  drift coefficient adjustments (`getAdjustedGravCoeffs4PolarMotion.m`,
  `getGravCoeffOffset4Drift.m`), and the coefficient tide offsets
  (`gravSolidTideOffset.m`, `gravOceanTideOffset.m`,
  `gravPoleTideOffset.m`, `addTideOffset.m`). pytcl's tide functions
  return station displacements, a different quantity.

### Navigation

- Geodesic (ellipsoidal) intersection (`geodesicIntersect.m`),
  `surfaceAngleBetweenPoints.m`, the fixed-height generalizations
  (`directGeodeticProbGen.m`, `indirectGeodeticProbGen.m`,
  `directRhumbProbGen.m`), `midpointOnGeodesic.m`,
  `nearestGreatCirclePoint.m`, and standalone pseudorange localization
  (`pseudoRangeLoc.m`).

### Static_Estimation

- **The two `Uses_External_Solver` files** (`DopplerOnlyInit6D.m`,
  `polyMeasConvert.m`). Both build 6-7-variable multivariate polynomial
  systems and call an external homotopy-continuation solver
  (Bertini/PHCpack/Macaulay2) through `solvePolySysWithExtProg.m`, beyond
  `poly_roots_multi_dim`'s <=3-variable envelope. A port means the system
  construction plus that bridge, with the solvers as optional external
  tools (tests skipping when absent, like the terrain data files);
  `polyMeasConvertAsync.m` in Dynamic_Estimation shares the bridge.

### Clustering_and_Mixture_Reduction

- ISE-based reduction and its gradients (`computeGaussMixISE.m`,
  `GaussMixISEMeanGrads.m`, `GaussMixISEWeightGrads.m`,
  `GaussMixISELTCovGrads.m`), `bruteForceGaussMixRed.m`,
  `kMeansGaussReduction.m`, `EMAlgGaussClust.m`,
  `distBasedClustering.m`, `GaussianSimilarity.m`,
  `windowedGridCentroiding2D.m`.

### Container_Classes

- `AVLTree.m`, `BinaryHeap.m`, `BinaryHeapOfIndices.m`, `DisjointSet.m`,
  `DisjointSetM.m`, `CircularlyLinkedList.m`, `Interval.m`,
  `BSplineClass.m`, `CountingClusterSet.m`. Mostly idiomatic-Python
  non-goals; port one when a consumer needs it.

### Performance_Evaluation

- `calcAEE.m`, `calcGAE.m`, `calcJitter.m`, `calcMERF.m`,
  `calcNoncredIndex.m`, `calcMSE.m`, `identVarGauss.m`.

### Terrain

- `getEarth2014TerrainCoeffs.m` and `getEGM2008TerrainCoeffs.m`, which
  return degree-2160 spherical-harmonic coefficients; pytcl reads the
  gridded Earth2014 products and has no `.bshc` parser.

### Physical_Values

- `Constants.m` families: WGS72, EGM96, the EGM2008 values beyond GM, the
  lunar GL0900C/JPL radius, flattening and rotation
  values, and the atomic and electromagnetic constants
  (electron and proton mass, fine structure, Rydberg, Faraday).
- `RadarBands.m`, `freshwaterRelPermittivity.m`,
  `seawaterRelPermittivity.m`, `reflectionCoeffs.m`,
  `reflectionCoeffsVec.m`.
- `Constants.gasProp` and `elementAMU` data exist only in the private
  `atmosphere/_gas_properties.py`, with no public counterpart.

### Misc

- GSHHG coastline access (`getGSHHGBoundaryData.m`) and `pointIsOnLand.m`.
  The rest of the directory (bit manipulation, plotting, file utilities)
  is superseded by numpy, matplotlib and the standard library.

### Magnetism, Scheduling, Transponders

- No function-level gaps are recorded.

---

## Beyond Parity (Not Scheduled)

Not MATLAB TCL functions; none is planned.

- RAPIDS integration (cuML clustering, cuDF data) and multi-GPU distributed filtering.
- Additional GPU backends (oneAPI, ROCm, Vulkan) with automatic backend selection.
- Mixed-precision Kalman filtering and covariance compression for edge devices.
- PHD/CPHD filters and a generalized labeled multi-Bernoulli (GLMB) tracker, with intensity visualization.
- Manifold estimation: a geodesic distance for rotation matrices and Lie-group integration for orientation tracking.
- Apache Arrow integration for inter-process communication.
- An optional ROS 2 plugin (node wrappers, /tf handling, sensor plugins).
- Benchmark CI on GPU and Apple Silicon runners, profiling dashboards, and comparisons with FilterPy and Stone Soup.
- Interactive diagnostic dashboards over `pytcl.plotting`, and anomaly detection in tracking results.
- A case-study library (air traffic, vehicle fleets, maritime radar/AIS fusion, counter-UAS, space debris).
- Tutorials, a glossary, an interactive filter playground and vetted community examples.
- The `[visualization-xy]` extra for large-dataset plotting, gated on a stable xy release.
- HDF5 `states_only` covariance-transform mode: a ~6.3x compression ceiling, but it touches every read path and breaks the bit-exact round-trip contract.

---

## Known Issues & Planned Fixes

Resolved issues live in [CHANGELOG.md](CHANGELOG.md); this section lists only
what is still open.

### Open

| Issue | Status |
|-------|--------|
| CuPy tests skip on machines without an NVIDIA GPU | By design; exercised manually on real NVIDIA hardware for 2.0.0 and 2.1.0 (see the CHANGELOG). The manual `GPU` workflow (`.github/workflows/gpu.yml`) has no default runner: `workflow_dispatch` requires a `runner` input, the label of a registered self-hosted runner on an NVIDIA machine, and the job runs on `runs-on: ${{ inputs.runner }}`. No GitHub-hosted GPU runner is provisioned for this repository and no self-hosted runner is registered, so the workflow cannot run yet; the one run against the old `gpu-t4-4-core` default queued and was canceled. Every hardware run to date remains ad hoc |
| Debye functions are 20-30x slower on large arrays at large x | Open; not claimed by a release |
| `lambert_w_real` is 1 ulp inside -1/e (2.9e-9 / 1.5e-8 relative) | Inherited from scipy; open |
| `generalized_hypergeometric` returns `inf` for a finite value near 1e307 (#308) | Open; planned for v2.14.0 |
| `us_standard_atmosphere_1976` clamps above 86 km | Open; documented as clamping since v2.13.0 |
| State-ordering converter | Open; carried from the audit, not claimed by a release |
| The INS 15x15 error-state model rebuild | Open; the strict-xfail inventory in `tests/validation/test_ins_error_matrix.py` is the acceptance list |
| The GEBCO mask channel | Open; carried from the audit, not claimed by a release |

### Performance Limitations

- **Very large arrays (>10GB)**: Out-of-core support not implemented (could use HDF5 chunking)
- **Thread safety**: Most functions thread-safe, but some caches are global (mitigated by clearing)
- **Real-time hard deadlines**: Python GC unpredictability (mitigated by profiling tools)

---

## Long-Term Vision

### v3.0.0 Vision

- Full async/await support for real-time systems
- `geodetic2ecef` returns `(3,) + broadcast_shape` for array input, so
  size-1 array input gives `(3, 1)`; scalars stay `(3,)`. Breaking for a
  STABLE module; also requires the four `float(ecef[2])` callers in
  `gravity/models.py:293`, `gravity/egm.py:494,632`,
  `gravity/clenshaw.py:499` to take `.item()`.

---

## Community Contribution Priorities

### Parity Gaps (Main Opportunity)

The parity backlog above is the main place to contribute. Each entry is a
self-contained port with the MATLAB source as the spec: transcribe it, do
not reinvent it. A port lands with a row in `docs/matlab_migration_map.rst`
and, where MATLAB is available to capture fixtures
(`scripts/matlab_capture/`), a test marked `matlab_validated` that compares
it against MATLAB output. Comparing the 56 already-ported functions in
`tests/contract/matlab_parity_baseline.txt` needs MATLAB access but no
porting. Open an issue naming the MATLAB file(s) before starting one.

The Beyond Parity items are open to contributors too, but are not
reviewed ahead of parity work.

### Getting Started for Potential Contributors

**Repositories:**
- Python port (this repo): https://github.com/nedonatelli/TCL — published on PyPI as `nrl-tracker`
- MATLAB reference: https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary

**Development setup:**
```bash
git clone https://github.com/nedonatelli/TCL.git
cd TCL
uv sync
uv run pytest
```

---

## Contributing

Contributions are welcome! If you'd like to work on any of these features:

1. Open an issue to discuss your planned implementation
2. Fork the repository and create a feature branch
3. Follow the existing code style (ruff formatting, NumPy docstrings)
4. Add tests for new functionality (CI enforces >=90% patch coverage)
5. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines and the
[original MATLAB library](https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary)
for reference implementations.

---

**Next:** v2.14.0 above, then the parity backlog by MATLAB area.
No dates are attached to anything in this document: none have been decided.

MATLAB Divergences
==================

If you move code from the MATLAB Tracker Component Library to pytcl, nearly
every function gives you the same numbers. This page lists the exceptions:
the functions where MATLAB returns a wrong answer for some inputs and pytcl
returns the right one. If your pytcl results differ from your MATLAB results,
check here first.

Each row names the MATLAB function, the inputs where it goes wrong and by how
much, the pytcl function to call and what it returns instead, and the
reference pytcl is checked against. That reference is never MATLAB: it is a
closed form, an exact or high-precision computation, or another library. The
last two columns name the test that runs the check and the GitHub issue
(label ``differs-from-matlab``) with the measurements. Outside the inputs a
row describes, the two libraries agree.

The MATLAB source compared is matlab-tcl at ``a9acd8f``.
:doc:`matlab_migration_map` gives the full path of every pytcl function
named here. A contract test (``tests/contract/test_matlab_divergences.py``)
fails if a test named here is removed or stops being checked against its
reference.

MATLAB TCL
----------

.. list-table::
   :header-rows: 1
   :widths: 14 30 22 16 12 6

   * - MATLAB function
     - What MATLAB does
     - What pytcl does
     - Checked against
     - Test
     - Issue
   * - ``Cart2Ellipse``
     - Algorithm 2 divides 0 by 0 in the equatorial plane and returns
       ``alt = -b``, 2.1e4 m wrong on WGS84.
     - ``ecef2geodetic`` returns the exact ``lat = 0``, ``alt = p - a``.
     - The exact equatorial solution
     - ``tests/validation/test_geodetic_oracle.py::test_fukushima_equatorial_plane_is_exact``
     - :issue:`237`
   * - ``multipleModelUpdate``
     - The IMM branch returns the prior model probabilities on a missed
       detection, dropping one Markov transition while the states take it.
     - ``multiple_model_update`` propagates the probabilities, ``Lambda' mu``
       normalized, as MATLAB's own GPB branches do.
     - Exact rational Markov propagation
     - ``tests/validation/test_multiple_model_matlab.py::test_imm_missed_detection_propagates_the_model_probabilities``
     - :issue:`256`
   * - ``getEGMGeoidHeight``
     - The mean-tide conversion uses 26.9 where its zero-tide line and the
       formula use 29.6: up to 3.5 cm at the poles.
     - ``geoid_height`` and ``geoid_heights`` use 29.6.
     - NGA's permanent-tide conversion
     - ``tests/validation/test_geoid_oracle.py::test_tide_system_offsets_follow_the_permanent_tide_formula``
     - :issue:`263`
   * - ``indirectRhumbProblem``
     - The ``dlat / dpsi`` ratio cancels on nearly east-west legs, losing
       every digit (kilometers on long legs).
     - ``indirect_rhumb`` uses a cancellation-free form, accurate to 4.3e-16.
     - 40-digit mpmath meridian arc
     - ``tests/unit/test_rhumb.py::TestRhumbExactOracle::test_distance_near_east_west_ellipsoidal``
     - :issue:`269`
   * - ``directRhumbProblem``
     - The same cancellation on nearly east-west legs (1.6e-10 rad at
       89.9999 deg), and a latitude beyond 90 deg past a pole.
     - ``direct_rhumb`` uses a cancellation-free form and returns NaN past a
       pole.
     - 40-digit mpmath rhumb direct problem
     - ``tests/unit/test_rhumb.py::TestRhumbExactOracle::test_direct_near_east_west``
     - :issue:`269`, :issue:`323`
   * - ``directRhumbSpherProblem``
     - A 270 deg heading misses the east-west branch (the azimuth is not
       wrapped) and returns the start longitude.
     - ``direct_rhumb_spherical`` returns the due-west longitude.
     - The closed-form due-west longitude
     - ``tests/validation/test_navigation_matlab.py::test_direct_rhumb_spherical_270_degrees_diverges``
     - :issue:`323`
   * - ``directRhumbSpherProblem``
     - Just outside the east-west branch, ``tan(az) (psi - psi0)`` cancels:
       9.5e-11 rad off.
     - ``direct_rhumb_spherical`` is accurate to 2e-16 rad.
     - 40-digit mpmath closed form
     - ``tests/validation/test_navigation_matlab.py::test_direct_rhumb_spherical_near_east_west_matches_closed_form``
     - :issue:`323`
   * - ``greatCircleIntersect``
     - The spherical-triangle formula assumes both bearings point to the
       same side of the baseline; otherwise the point is 0.062 rad off the
       second circle.
     - ``great_circle_intersect`` intersects the circle planes, so both
       points lie on both circles.
     - The circle normals, from their definition
     - ``tests/validation/test_navigation_matlab.py::test_great_circle_intersect_opposite_sides_diverges``
     - :issue:`323`
   * - ``indirectGeodeticProb``
     - The bisection bracket stores the unevaluated Newton update, on the
       wrong side, and cos^2 beta2 - cos^2 beta1 cancels near the equator:
       nearly antipodal pairs come out 2e7 m short.
     - ``inverse_geodetic`` runs Karney's algorithm with a correct bracket
       and forms the difference without cancellation.
     - geographiclib
     - ``tests/validation/test_navigation_matlab.py::test_inverse_geodetic_nearly_antipodal_diverges``
     - :issue:`325`
   * - ``indirectGeodeticProb``
     - On prolate ellipsoids the nearly antipodal starting estimate leaves it
       1.97e7 m off.
     - ``inverse_geodetic`` converges on prolate ellipsoids.
     - geographiclib
     - ``tests/validation/test_navigation_matlab.py::test_inverse_geodetic_prolate_diverges``
     - :issue:`325`
   * - ``solveKeplersEq``
     - The hyperbolic branch forms ``1 - 1/e``, which carries the rounding
       of ``1/e``: H 6.4e-11 off at e = 1 + 1e-9.
     - ``mean_to_hyperbolic_anomaly`` forms ``(e - 1) / e``: below 4e-16
       relative.
     - 50-digit mpmath roots
     - ``tests/validation/test_astro_audit.py::TestAnomalyConversions::test_hyperbolic_kepler_vs_mpmath``
     - :issue:`269`
   * - ``EnKFUpdate``
     - Type 2 leaves the perturbed-measurement covariance out of the
       innovation covariance: gain 1.0 where the Kalman gain is 1/3.
     - ``enkf_update`` adds the term.
     - The closed-form Kalman gain
     - ``tests/validation/test_enkf_esrif.py::TestEnKFConvergesToKalman::test_large_ensemble_gain_matches_kf``
     - :issue:`273`
   * - ``wrapRange``
     - Returns ``maxBound`` when the result rounds to it, though it
       documents ``minBound <= wrapVals < maxBound``.
     - ``wrap_to_range`` returns ``minBound``.
     - Hand-derived half-open values
     - ``tests/validation/test_core_terrain_audit.py::TestArrayUtilsGroundTruth::test_wrap_to_range_is_half_open``
     - :issue:`275`
   * - ``tria``
     - Errors on a single-column matrix (``diag`` of an n x 1 factor builds
       a matrix).
     - ``tria`` returns the factor.
     - The closed form S = abs(A)
     - ``tests/unit/test_matrix_decompositions.py::TestTria::test_single_column``
     - :issue:`279`
   * - ``cholSemiDef``
     - Floors a negative pivot and returns a factor with L L' far from an
       indefinite A.
     - ``chol_semi_def`` raises ``LinAlgError``.
     - scipy ``eigvalsh`` (A has a negative eigenvalue)
     - ``tests/validation/test_tier3_matlab.py::TestCholSemiDefAgainstMatlab::test_indefinite_raises_where_matlab_returns_a_wrong_factor``
     - :issue:`291`
   * - ``FCoordTurn2D``
     - ``(1 - cos(omega T)) / omega`` rounds to 0 for omega below about
       1e-9: a 100% relative error.
     - ``f_coord_turn_2d`` uses cancellation-free forms, accurate to 1.2e-16
       relative.
     - 60-digit mpmath
     - ``tests/validation/test_dynamic_models_matlab.py::TestFCoordTurn2DAgainstMatlab::test_small_omega_matlab_error_is_cancellation``
     - :issue:`292`
   * - ``Cart2Sphere``
     - ``pi/2 - atan2(z, hypot(x, y))`` cancels near the +z axis: 1.3e-4
       relative at a polar angle of 1e-12.
     - ``cart2sphere`` uses ``atan2(hypot(x, y), z)``, a few ulp everywhere.
     - 60-digit mpmath
     - ``tests/unit/test_coordinate_systems.py::TestSphericalConversions::test_cart2sphere_standard_polar_angle_relative_accuracy``
     - :issue:`294`
   * - ``TT2TDB``, ``TDB2TT``
     - The topocentric terms take UT1 from noon where SOFA's ``dtdb``
       expects it from midnight: up to 4.3 us off.
     - ``tt2tdb`` and ``tdb2tt`` take midnight-based UT1 from both parts of
       the date.
     - pyerfa ``dtdb``
     - ``tests/validation/test_time_scales_matlab.py::TestRelativistic::test_topocentric_tdb_differs_only_by_noon_based_ut1``
     - :issue:`321`
   * - ``ExponentialD``
     - ``CDF`` and ``invCDF`` evaluate ``1 - exp(-lambda x)`` and
       ``-log(1 - p)`` directly: 8.3e-8 relative at 1e-10.
     - ``Exponential`` uses ``expm1`` and ``log1p`` forms.
     - 50-digit mpmath
     - ``tests/validation/test_distributions_matlab.py::test_matlab_loses_precision_in_the_tails``
     - :issue:`327`
   * - ``GaussianD``
     - ``CDF`` cancels in the lower tail (60% off at -8.35 sigma) and
       ``invCDF`` is 2.3e-9 relative off at p = 1e-10.
     - ``Gaussian`` uses tail-accurate forms.
     - 50-digit mpmath
     - ``tests/validation/test_distributions_matlab.py::test_matlab_loses_precision_in_the_tails``
     - :issue:`327`
   * - ``StudentTD``
     - ``CDF`` is 1.7e-13 relative off at x = -20.
     - ``StudentT`` is accurate to rounding.
     - 50-digit mpmath
     - ``tests/validation/test_distributions_matlab.py::test_matlab_loses_precision_in_the_tails``
     - :issue:`327`
   * - ``VonMisesD``
     - ``CDF`` (Hill's series) is up to 1.7e-13 from quadrature.
     - ``VonMises`` is within 1.1e-14.
     - 40-digit mpmath quadrature
     - ``tests/validation/test_distributions_matlab.py::test_von_mises_cdf_against_quadrature``
     - :issue:`327`
   * - ``fallingFactorial``
     - Clamps ``gammaln``'s argument at 0, so (2.5, 5) returns 0; errors for
       x < -1.
     - ``falling_factorial`` returns the product, 1.40625.
     - The exact product
     - ``tests/validation/test_distributions_matlab.py::test_falling_factorial_noninteger_below_n_diverges``
     - :issue:`327`
   * - ``NRLMSISE00Alt4Pres``
     - Multiplies Pascals by 100 where the millibar conversion divides: it
       solves for 10,000 times the pressure (-24,986 m at sea level).
     - ``nrlmsise00_pressure_altitude`` divides by 100.
     - Sea-level pressure lies near the surface (loose bound)
     - ``tests/validation/test_coeffs_utm_msis_matlab.py::test_pressure_altitude_diverges_at_sea_level``
     - :issue:`329`
   * - ``findUTMZone``
     - Flags latitudes of 84 deg and above as invalid yet applies the
       Svalbard exception there.
     - ``utm_zone`` uses band X as the standard defines it, 72 <= lat < 84.
     - The UTM standard's band X
     - ``tests/validation/test_coeffs_utm_msis_matlab.py::test_utm_zone_above_84_degrees_diverges``
     - :issue:`329`
   * - ``propagateOrbitSGP4``
     - Passes BSTAR as ``xnddot``, so no propagation has drag.
     - ``sgp4_propagate`` applies BSTAR.
     - The sgp4 package (Vallado's code)
     - ``tests/validation/test_sgp4_matlab.py::test_drag_diverges_and_pytcl_matches_reference_sgp4``
     - :issue:`331`
   * - ``TLE2SGP4OrbEls`` (unmapped)
     - Returns the element epoch in TT; deep-space terms read it, moving
       orbits by up to 300 m over days.
     - ``sgp4_propagate`` uses the TLE's UTC epoch, as Vallado's code does.
     - The sgp4 package (Vallado's code)
     - ``tests/validation/test_sgp4_matlab.py::test_drag_diverges_and_pytcl_matches_reference_sgp4``
     - :issue:`331`
   * - ``PCRLBPredAdd``
     - Tests ``nargin<8`` in a seven-argument function, so cubature points
       you pass are always discarded for its default rule (41% off on the
       test case).
     - ``pcrlb_pred_add`` uses the points you pass.
     - Tichavsky's PCRLB recursion in exact fractions
     - ``tests/validation/test_performance_prediction.py::TestAgainstIndependentReferences::test_pcrlb_pred_add_uses_the_given_cubature_point``
     - :issue:`350`
   * - ``trackPurityLinApprox``
     - Its initial update ``PInvInit+H'*R\H`` parses as ``(H'*R)\H``: a
       dimension error whenever the measurement and state dimensions differ.
     - ``track_purity_lin_approx`` forms ``H' R^-1 H``, as its own loop does.
     - The covariance-form Kalman filter (no clutter) in exact fractions
     - ``tests/validation/test_performance_prediction.py::TestAgainstIndependentReferences::test_track_purity_without_clutter_is_the_kalman_filter``
     - :issue:`350`
   * - ``RiccatiPostNoClutter``
     - Errors when called with exactly six arguments: it tests ``AbsTol``
       before ``AbsTol`` exists.
     - ``riccati_post_no_clutter`` takes ``rel_tol`` and ``abs_tol`` by
       keyword.
     - The posterior modified Riccati fixed point, 40-digit mpmath
     - ``tests/validation/test_performance_prediction.py::TestAgainstIndependentReferences::test_riccati_post_with_a_relative_tolerance_is_the_fixed_point``
     - :issue:`350`
   * - ``EnKFDiscPred``
     - Asking for the predicted mean and covariance crashes: that branch
       calls ``stateAvgFun``, which is not one of its parameters.
     - ``enkf_predict`` returns the ensemble mean and covariance.
     - Exact sample moments
     - ``tests/validation/test_enkf_esrif.py::TestEnKFPredictAgainstExactMoments::test_predicted_mean_and_covariance_are_the_sample_moments``
     - :issue:`350`
   * - ``batchLSNonlinMeasNonlinDynLM``
     - The covariance inverts the stacked Cholesky factors of R instead of R,
       so it is wrong whenever R is not the identity and disagrees with its
       Gauss-Newton sibling.
     - ``batch_ls_nonlin_meas_nonlin_dyn_lm`` uses R inverse.
     - The closed-form inverse information in exact fractions
     - ``tests/validation/test_batch_ls.py::TestLMCovarianceAgainstClosedForm::test_nonlin_dyn_lm_covariance_is_the_inverse_information``
     - :issue:`350`
   * - ``sqrtInfoBatchSmoother``
     - The backward pass reads its stored prediction factors one index low
       (the first smoothed step uses never-written zeros), and control inputs
       go in the wrong column of the smoothing QR.
     - ``sqrt_info_batch_smoother`` returns the batch optimum, controls
       included.
     - Whitened batch least squares (scipy ``lstsq``)
     - ``tests/validation/test_batch_smoothers.py::TestSqrtInfoSmootherAgainstBatchLeastSquares::test_smoothed_estimates_solve_the_batch_normal_equations``
     - :issue:`350`
   * - ``directionOnlyStaticLocEst``
     - Algorithm 2 (``triangulateKnownR``) overwrites ``RInv`` with
       ``eye(3)``: your weights are discarded in 3-D (27 m on the test case),
       and every 2-D call errors.
     - ``direction_only_static_loc_est`` honors ``r_inv`` in 2-D and 3-D.
     - The exact weighted mean of the range points
     - ``tests/validation/test_static_localization.py::TestKnownRangeTriangulationAgainstExactWeights::test_2d_weighted_known_range_is_the_weighted_mean``
     - :issue:`350`
   * - ``WestGaussReduction``
     - With the ISE distance, a merged component keeps its pre-merge
       self-term (the refreshed value goes to a local, not the cache), which
       can change later merges (a weight off by 0.11 on the test mixture).
     - ``reduce_mixture_west`` refreshes it.
     - West's reduction with the full ISE, 40-digit mpmath
     - ``tests/validation/test_mixture_reduction_matlab.py::TestWestISEAgainstFullISE::test_merged_component_uses_its_own_ise_self_term``
     - :issue:`350`
   * - ``monostatRuv2CartTaylor``
     - Given several two-way ranges (``useHalfRange=false``), halves only the
       first, so measurements 2 to N come out at twice their range.
     - ``monostat_ruv2cart_taylor`` halves every range.
     - The noise-free point (r/2)(u, v, w) in exact fractions
     - ``tests/validation/test_covariance_conversions.py::TestMonostatTaylorHalvesEveryRange::test_noise_free_batch_is_half_range_times_direction``
     - :issue:`352`
   * - ``ruv2CartStdRefrac``
     - A near-vertical measurement aborts the whole measurement loop, so the
       measurements after it are never converted.
     - ``ruv2cart_std_refrac`` converts every measurement.
     - The vertical-path refractive index integral, mpmath quadrature
     - ``tests/unit/test_atmosphere_exp_refraction.py::TestNearVerticalBatchAgainstQuadrature::test_every_near_vertical_measurement_is_converted``
     - :issue:`352`
   * - ``uPolar2DCrossGrad``
     - Passing the rotation arguments ``MP`` or ``MU`` errors: it calls
       ``rotMat2D2Angle``, which is defined nowhere in the library.
     - ``u_polar_2d_cross_grad`` accepts them (the inverse of the library's
       ``rotMat2D``).
     - The derivative of the composed rotations, mpmath
     - ``tests/validation/test_measurement_hessians.py::TestUPolar2DCrossGradRotations::test_rotation_matrices_give_the_composed_derivative``
     - :issue:`352`
   * - ``NRLMSISE00GasTemp``
     - The MEX wrapper hardcodes local solar time 16 and ignores its Ap,
       F10.7 and F10.7A inputs (it tests ``nlhs`` for them): 1250.5 K where
       the model gives 1116.4 K at local time 4.
     - ``nrlmsise00_gas_temp`` honors every input and computes local time
       from time and longitude.
     - The NRL C reference's published self-test output
     - ``tests/validation/test_nrlmsise00.py::TestGasTempAgainstPublishedSelfTest::test_inputs_reach_the_model``
     - :issue:`352`
   * - ``conformMapQuadPts1D``
     - Mapping 3 replaces the weights of the first and last stored nodes,
       which on a Gauss-Legendre base are an extreme and an interior node:
       18% off for the integral of exp(x).
     - ``conform_map_quad_pts_1d`` corrects only the nodes at plus and minus
       1.
     - mpmath integrals of analytic functions
     - ``tests/validation/test_quadrature_1d.py::TestConformMapStripGaussLegendre::test_strip_map_on_gauss_legendre_integrates_analytic_functions``
     - :issue:`352`
   * - ``firstOrderNDimCubPoints``
     - The default algorithm builds n weights for 2^n points, so its points
       and weights do not fit together (an error).
     - ``cube_cubature_points(n, 1)`` weights each vertex V / 2^n.
     - Exact monomial integrals over the cube
     - ``tests/unit/test_region_cubature.py::TestCubeDegree1::test_algorithm1_exact_through_degree_1``
     - :issue:`352`
   * - ``thirdOrderNDimCubPoints``
     - For odd n, the default algorithm fills its last row one column late,
       so points and weights do not fit together (an error).
     - ``cube_cubature_points(n, 3)`` fills the row in place.
     - Exact monomial integrals over the cube
     - ``tests/unit/test_region_cubature.py::TestCubeDegree3::test_algorithm0_exact_through_degree_3``
     - :issue:`352`
   * - ``thirdOrderSimplexCubPoints``
     - Algorithm 3 at n = 2: both real roots of its parameter cubic make the
       weights 0/0, so every weight is NaN.
     - ``simplex_cubature_points(2, 3, algorithm=3)`` raises.
     - An exact-fraction proof of the 0/0
     - ``tests/unit/test_region_cubature.py::TestSimplexDegree3Algorithm3Defect::test_n2_raises_instead_of_returning_nan``
     - :issue:`352`

PyIRI
-----

:mod:`pytcl.atmosphere.pyiri` ports PyIRI 0.1.7. Where PyIRI is wrong,
pytcl differs from it the same way (label ``differs-from-reference``).

.. list-table::
   :header-rows: 1
   :widths: 14 30 22 16 12 6

   * - PyIRI function
     - What MATLAB does
     - What pytcl does
     - Checked against
     - Test
     - Issue
   * - ``igrf_library.legendre_poly`` (unmapped)
     - Differentiates the Legendre functions wrongly for every term with
       m >= 2 and n >= 3: inclination up to 1.4 deg off, foF2 up to 3.2%.
     - ``pyiri_parameters`` takes the inclination from pytcl's IGRF.
     - IRI-2020 (iricore)
     - ``tests/validation/test_pyiri.py::test_iri2020_ratios_match_the_docstring_table``
     - :issue:`339`
   * - ``Probability_F1`` (unmapped)
     - Normalizes the F1 weight by its maximum over the request, so a
       point's foF1 depends on the other points.
     - ``pyiri_parameters`` normalizes by the cap.
     - Grid invariance
     - ``tests/validation/test_pyiri.py::test_fof1_does_not_depend_on_other_requested_points``
     - :issue:`339`

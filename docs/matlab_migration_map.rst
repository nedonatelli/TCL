MATLAB-to-pytcl migration map
=============================

The explicit function mappings and calling-convention differences between the
MATLAB `Tracker Component Library
<https://github.com/USNavalResearchLaboratory/TrackerComponentLibrary>`_ and
pytcl. Companion to :doc:`matlab_parity_inventory`, which says *what* is
ported; this says *how to call it*.

Every pytcl target in the tables below imports, and every MATLAB function a
pytcl docstring says it ports has a row: ``tests/contract/test_migration_map.py``
checks both. Tables are grouped by the MATLAB library's top-level directory.
Signature examples are quoted from the sources of both libraries.

Where a MATLAB function computes a wrong answer, pytcl does not copy it;
:doc:`matlab_divergences` lists each such defect and the test that holds
pytcl to an independent reference.

Calling conventions
-------------------

**Naming.** MATLAB ``camelCase`` becomes ``snake_case``. Families rename
systematically: ``Kalman*`` → ``kf_*``, ``disc*Pred`` → ``*_predict``,
``*Update`` → ``*_update``, ``calc*``/``get*`` prefixes are dropped, and the
MATLAB distribution-class suffix ``D`` disappears (``GaussianD`` →
``Gaussian``).

**Argument order is not preserved — check every call.** The canonical trap:

.. code-block:: text

   MATLAB:  [xUpdate,PUpdate,innov,Pzz,W] = KalmanUpdate(xPred,PPred,z,R,H)
   pytcl:   kf_update(x, P, z, H, R) -> KalmanUpdate(x, P, y, S, K, likelihood)

MATLAB puts ``R`` before ``H`` and makes ``H`` optional; pytcl puts ``H``
before ``R`` and requires both. For a square measurement model a transposed
call runs without error and produces garbage.

**Return values.** MATLAB multiple outputs become NamedTuples, with renames:
``innov`` → ``y``, ``Pzz`` → ``S``, ``W`` (gain) → ``K``. Access by field
name; unpacking by position reproduces the MATLAB order only where documented.

**Array layout.** MATLAB states are ``xDim×1`` column vectors and point sets
are one column per point. pytcl filters take 1-D arrays for single states and
``(N, dim)`` row-per-item arrays for batches (including the GPU batch API).
The coordinate-conversion functions are the exception: they accept the
MATLAB-style ``(3, n)`` column layout directly, plus ``(3,)`` and ``(n, 3)``
with automatic transposition.

**Indexing and sentinels.** MATLAB is 1-based and marks unassigned rows with
``0`` in its assignment vectors (``col4row``). pytcl is 0-based and returns
explicit pairs plus explicit absence:

.. code-block:: text

   MATLAB:  col4row = [1; 2; 0]          % row 3 unassigned
   pytcl:   Assignment2DResult(row_indices=[0, 1], col_indices=[0, 1],
                               cost=..., unassigned_rows=[2], unassigned_cols=[])

**Units.** Both libraries use radians and SI units at API boundaries. No
degree/radian conversion is needed when porting call sites.

**Time arguments.** MATLAB TCL passes two-part Julian dates ``(Jul1, Jul2)``
for precision; pytcl time functions take a single float Julian date. Expect
~4e-5 s quantization at contemporary epochs, which matters only for
sub-millisecond timing work.

**Optional arguments.** MATLAB skips optionals positionally with ``[]``;
pytcl uses keywords. MATLAB variant selectors that were separate arguments
(``systemType`` integers) become string keywords (``system_type='az-el'``),
and MATLAB features absent from a pytcl signature — e.g. the bistatic
``zTx``/``zRx`` arguments of ``Cart2Sphere`` — are unported, not renamed.

Function mappings
-----------------

Curated mappings cover the systematic renames; same-name matches are listed
for completeness. Absence from these tables means no counterpart exists — see
:doc:`matlab_parity_inventory` for the per-area accounting of what is
unported.

Assignment Algorithms
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``assign2D``
     - ``pytcl.assignment_algorithms.two_dimensional.assign2d`` (matches
       MATLAB's assignment and gain, including ``Inf`` forbidden entries and
       rectangular matrices in both orientations; an infeasible problem
       raises ``ValueError`` where MATLAB returns empty outputs and gain -1;
       no dual variables ``u``, ``v``)
   * - ``assign2DHungarian``
     - ``pytcl.assignment_algorithms.two_dimensional.hungarian`` (compared
       against MATLAB's O(n^4) Hungarian algorithm, same assignment and gain;
       a scipy solver, not a transcription; infeasible raises ``ValueError``,
       MATLAB returns gain -1 although its header documents -4;
       returns row/column index arrays and the cost, no ``row4col``)
   * - ``assign3D``
     - ``pytcl.assignment_algorithms.three_dimensional.assign3d`` (both are
       approximate solvers of an NP-hard problem, so only the overlap is
       compared: on the captured tensors both return feasible tuples, neither
       beats the exact optimum, and pytcl's cost is equal to or better than
       MATLAB's. Tuples and cost are identical only where MATLAB's duality
       gap closes. MATLAB's ``u``, ``qStar`` and ``exitCode`` have no
       counterpart; pytcl reports ``gap``)
   * - ``kBest2DAssign``
     - ``pytcl.assignment_algorithms.two_dimensional.murty`` (same ranked
       costs for k = 1, 3 and k beyond the number of solutions, where both
       truncate; order among equal-cost hypotheses may differ; an infeasible
       problem gives ``n_found == 0`` where MATLAB returns empty outputs and
       gain -1)

Astronomical Code
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``orbEls2State``
     - ``pytcl.astronomical.orbital_mechanics.orbital_elements_to_state``
       (MATLAB takes Gooding universal elements ``[GM/a; a(1-e); i; Omega;
       omega; tau]`` in meters, or equinoctial elements (``elType`` 1, 2,
       unported); pytcl takes classical ``(a, e, i, raan, omega, nu)`` in km.
       Compared by mapping ``alpha = GM/a``, ``q = a(1-e)``, ``tau = M/n``
       with the same GM, with ``deltaT`` as ``kepler_propagate``: states agree
       to 8.8e-13 relative for 18 orbits, e from 0 to 3 including
       hyperbolas, ``i`` from 1e-9 to pi - 1e-7. Parabolic and rectilinear
       orbits are unported.)
   * - ``propagateOrbitKepler``
     - ``pytcl.astronomical.orbital_mechanics.kepler_propagate_state``
       (state in, state out) / ``pytcl.astronomical.orbital_mechanics.kepler_propagate``
       (elements; units km, km/s). Agree to 1e-13 relative over up to 51
       periods, 3.9e-11 at e = 0.999. MATLAB's closed form divides by e: for
       e = 1e-9 it is off the exact Kepler state by 8.5e-8 (1.2e-10 at
       e = 1e-6); pytcl is not. Parabolic and rectilinear motion are unported.
   * - ``propagateOrbitSGP4``
     - ``pytcl.astronomical.sgp4.sgp4_propagate``
   * - ``readJPLEphem``
     - ``pytcl.astronomical.ephemerides.DEEphemeris``. Pass MATLAB's two-part
       TDB date as ``jd, jd2``; on DE440 at five epochs from 1600 to 2600,
       positions then agree to 4.5e-16 and velocities to 1.6e-15 relative.
       A single float date resolves only about 40 us.
   * - ``solveKeplersEq``
     - ``pytcl.astronomical.orbital_mechanics.mean_to_eccentric_anomaly`` (e < 1);
       ``pytcl.astronomical.orbital_mechanics.mean_to_hyperbolic_anomaly`` (e > 1).
       Elliptic agrees (E wrapped; pytcl reduces M to [0, 2*pi)) to 1e-14 for
       e <= 0.99 and 2.6e-12 at e = 1 - 1e-9, the conditioning limit of both
       solvers. Hyperbolic agrees to 3.5e-16 relative for e >= 1.01; at
       e = 1 + 1e-6 and 1 + 1e-9 MATLAB is off by 2.1e-11 and 6.4e-11 (its
       ``1 - 1/e``), pytcl by 3e-16. ``eqSel`` 2 and 3 and e = 1 are unported.
   * - ``state2OrbEls``
     - ``pytcl.astronomical.orbital_mechanics.state_to_orbital_elements``
       (classical elements in km, not universal or equinoctial ones; compared
       through ``a = GM/alpha``, ``e = 1 - q/a`` and the true anomaly of
       ``tau``: ``a`` to 6.2e-12 relative, ``e`` to 1.3e-15, angles to
       1.8e-14 for e >= 0.01. Where an angle is undefined the argument of
       latitude ``omega + nu`` (e <= 1e-3) or ``raan + s * omega`` (i within
       1e-3 of 0 or pi; ``s`` is +1 near 0 and -1 near pi, where
       ``R3(Omega) R1(pi) R3(omega) = R3(Omega - omega) R1(pi)``) is compared,
       and the true longitude ``raan + s * (omega + nu)`` when both apply. For
       e = 0 MATLAB puts the argument of latitude in ``omega``, pytcl in ``nu``. Exactly equatorial states agree
       directly. The ``elType`` header says 0, 2, 3; the code is 0, 1, 2.)

Atmosphere and Refraction
^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``absHumid2NumberDensH2O``
     - ``pytcl.atmosphere.humidity.abs_humid_to_number_density``
   * - ``absHumid2RelHumid``
     - ``pytcl.atmosphere.humidity.abs_humid_to_rel_humid``
   * - ``absHumid2SpecHumid``
     - ``pytcl.atmosphere.humidity.abs_humid_to_spec_humid``
   * - ``addAstroRefrac``
     - ``pytcl.atmosphere.refraction.add_astro_refraction``
   * - ``approxRefractivity``
     - ``pytcl.atmosphere.refraction.approx_refractivity``
   * - ``atmosExpDecayConst4Refrac``
     - ``pytcl.atmosphere.refraction.atmos_exp_decay_const``
   * - ``Cart2RuvStdRefrac``
     - ``pytcl.atmosphere.refraction.cart2ruv_std_refrac``
   * - ``Cart2RuvStdRefracCubature``
     - ``pytcl.atmosphere.refraction.cart2ruv_std_refrac_cubature``
   * - ``dewPointPres4Temp``
     - ``pytcl.atmosphere.humidity.dew_point_pressure``
   * - ``dewPointTemp4Pres``
     - ``pytcl.atmosphere.humidity.dew_point_temperature``
   * - ``jacchiaAtmosParam``
     - ``pytcl.atmosphere.jacchia.jacchia_atmos_param`` (pytcl's Sun is a
       low-precision almanac with UTC as UT1; MATLAB's is the JPL ephemeris
       with EOP. Measured over 6 epochs in 2005-2023: Sun declination
       0.0027 deg, hour angle 0.0067 deg, giving at most 6e-5 relative in
       density and 0.017 K in temperature. MATLAB's pressure is in kPa and
       goes negative from about 115 km (its molar mass is already unphysical
       at 110 km); pytcl returns Pa, and NaN where MATLAB's is negative. As shipped
       MATLAB cannot run: it reads EOP variables it never assigns)
   * - ``NRLMSISE00Alt4Pres``
     - ``pytcl.atmosphere.nrlmsise00.nrlmsise00_pressure_altitude`` (the MEX
       multiplies Pascals by 100 for millibars, so it solves for 10,000 times
       the given pressure, and ignores F107 and F107A; pytcl divides by 100
       and honors both)
   * - ``NRLMSISE00GasTemp``
     - ``pytcl.atmosphere.nrlmsise00.nrlmsise00_gas_temp`` (compared with
       ``lst=16.0`` at default Ap, F107 and F107A: the MEX hardcodes
       ``lst = 16`` and ignores Ap, F107, F107A and storm mode, which pytcl
       honors; agreement 2e-15 relative)
   * - ``numberDensH2O2AbsHumid``
     - ``pytcl.atmosphere.humidity.number_density_to_abs_humid``
   * - ``reduceStdRefrac2Spher``
     - ``pytcl.atmosphere.refraction.reduce_std_refrac_to_sphere``
   * - ``relHumid2AbsHumid``
     - ``pytcl.atmosphere.humidity.rel_humid_to_abs_humid``
   * - ``relHumid2SpecHumid``
     - ``pytcl.atmosphere.humidity.rel_humid_to_spec_humid``
   * - ``removeAstroRefrac``
     - ``pytcl.atmosphere.refraction.remove_astro_refraction``
   * - ``ruv2CartStdRefrac``
     - ``pytcl.atmosphere.refraction.ruv2cart_std_refrac``
   * - ``ruv2CartStdRefracCubature``
     - ``pytcl.atmosphere.refraction.ruv2cart_std_refrac_cubature``
   * - ``simpAstroRefParam``
     - ``pytcl.atmosphere.refraction.simple_astro_ref_params``
   * - ``SinclairAtmos``
     - ``pytcl.atmosphere.refraction.sinclair_atmosphere``
   * - ``specHumid2AbsHumid``
     - ``pytcl.atmosphere.humidity.spec_humid_to_abs_humid``
   * - ``specHumid2RelHumid``
     - ``pytcl.atmosphere.humidity.spec_humid_to_rel_humid``
   * - ``speedOfSoundInAir``
     - ``pytcl.atmosphere.models.speed_of_sound_gas_table`` (algorithm 0) /
       ``pytcl.atmosphere.models.speed_of_sound_ideal_gas`` (1) /
       ``pytcl.atmosphere.models.speed_of_sound_cramer`` (2)
   * - ``stdRefracBiasApprox``
     - ``pytcl.atmosphere.refraction.std_refrac_bias_approx``

Clustering and Mixture Reduction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``kMeanspp``
     - ``pytcl.clustering.kmeans.kmeans`` (centers, labels and cost; MATLAB's
       per-cluster covariances and weights and its ``RInv`` (kError)
       variant are not ported)
   * - ``RunnalsGaussMixRed``
     - ``pytcl.clustering.gaussian_mixture.reduce_mixture_runnalls``
       (``gamma`` = ``gammaBound / 2``, ``k_max`` = ``KMax``; MATLAB's
       ``BDist`` omits the 1/2 of Runnalls' bound)
   * - ``WestGaussReduction``
     - ``pytcl.clustering.gaussian_mixture.reduce_mixture_west``
       (``distance="kl"|"ise"`` = ``distMeas``, ``enhanced`` =
       ``algorithm``, ``gamma`` = ``gammaVal``, ``k_max`` = ``KMax``)

Container Classes
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``kdTree``
     - ``pytcl.containers.kd_tree.KDTree`` (``findmBestNN`` = ``query``,
       which returns distances rather than squared distances;
       ``rangeQuery`` = ``query_box``, sorted indices per box;
       ``rangeCount`` = ``count_box``)
   * - ``metricTree``
     - ``pytcl.containers.vptree.VPTree`` (``searchRadius`` =
       ``query_radius``)

MATLAB's ``ClusterSet`` and ``CountingClusterSet`` have no pytcl counterpart.
They store ragged arrays (one flat element array with cluster sizes and
offsets), for which pytcl uses lists of arrays. pytcl's
``pytcl.containers.cluster_set.ClusterSet`` shares the name only: it groups
tracks into clusters (formations, crossing targets) with merge, split and
statistics.

Coordinate Systems
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``BesselEpoch2TDB``
     - ``pytcl.astronomical.time_scales.besselian_epoch2tdb``
   * - ``Cal2UTC``
     - ``pytcl.astronomical.time_scales.cal2utc``
   * - ``calcCartRRJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_cart_rr_jacob``
   * - ``calcPolarConvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_polar_conv_jacob``
   * - ``calcPolarJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_polar_jacob``
   * - ``calcPolarRRConvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_polar_rr_conv_jacob``
   * - ``calcPolarRRJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_polar_rr_jacob``
   * - ``calcRuvConvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_ruv_conv_jacob``
   * - ``calcRuvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_ruv_jacob``
   * - ``calcRuvRRConvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_ruv_rr_conv_jacob``
   * - ``calcRuvRRJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_ruv_rr_jacob``
   * - ``calcSpherConvHessian``
     - ``pytcl.coordinate_systems.hessians.measurement_hessians.calc_spher_conv_hessian``
   * - ``calcSpherConvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_spher_conv_jacob``
   * - ``calcSpherHessian``
     - ``pytcl.coordinate_systems.hessians.measurement_hessians.calc_spher_hessian``
   * - ``calcSpherInvHessian``
     - ``pytcl.coordinate_systems.hessians.measurement_hessians.calc_spher_inv_hessian``
   * - ``calcSpherInvJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_spher_inv_jacob``
   * - ``calcSpherJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_spher_jacob``
   * - ``calcSpherRRJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.calc_spher_rr_jacob``
   * - ``cameraCoords2UVCoords``
     - ``pytcl.coordinate_systems.conversions.uv.camera_coords2uv``
   * - ``cameraCoords2UVCoordsCubature``
     - ``pytcl.coordinate_systems.conversions.covariance_conversions.camera_coords2uv_cubature``
   * - ``Cart2Ellipse``
     - ``pytcl.coordinate_systems.conversions.ecef2geodetic``
   * - ``Cart2EllipsHarmon``
     - ``pytcl.coordinate_systems.conversions.cart2ellips_harmon``
   * - ``Cart2Pol``
     - ``pytcl.coordinate_systems.conversions.cart2pol`` (``systemType`` 0;
       1, azimuth clockwise from +y, is ``cart2pol([y, x])``; the bistatic
       arguments are unported; agrees exactly)
   * - ``Cart2Ruv``
     - ``pytcl.coordinate_systems.conversions.cart2ruv`` (aligned
       monostatic) / ``pytcl.coordinate_systems.conversions.uv.cart2ruv_bistatic``
       (full bistatic)
   * - ``Cart2Sphere``
     - ``pytcl.coordinate_systems.conversions.cart2sphere`` (``systemType`` 0
       is ``"az-el"``; 2 is ``"standard"``, whose azimuth is in [0, 2*pi);
       1 is ``cart2sphere([z, x, y], "az-el")`` and 3 is
       ``cart2sphere([y, x, z], "az-el")``; the bistatic arguments are
       unported; agrees exactly except the ``systemType`` 2 angle, which agrees
       to 2.2e-16 absolute: MATLAB's ``pi/2 - atan2(z, rho)`` cancels near +z
       (relative error 3.4e-9 at a polar angle of 1.4e-8, 1.3e-4 at 1e-12,
       total below 1e-16; an upstream numerical defect), pytcl's
       ``atan2(rho, z)`` does not. The origin is pi/2 on both sides)
   * - ``ECEF2ENU``
     - ``pytcl.coordinate_systems.conversions.ecef2enu`` (pytcl takes the
       reference latitude and longitude and ``ecef_ref``, which defaults to
       height 0 on WGS-84: pass ``geodetic2ecef(lat, lon, h, a, f)`` for
       MATLAB's ``[lat; lon; h]`` origin and ``a``, ``f``; the rotation-matrix
       output is unported; agrees to 4.7e-10 m, including references 1e-9 rad
       from the pole)
   * - ``ECEF2NED``
     - ``pytcl.coordinate_systems.conversions.ecef2ned`` (as ``ECEF2ENU``;
       agrees exactly)
   * - ``ellips2Cart``
     - ``pytcl.coordinate_systems.conversions.geodetic2ecef`` (agrees exactly
       on WGS-84, 7.5e-9 m on a Hayford ellipsoid; the two-row input with
       height 0 is unported)
   * - ``ENU2ECEF``
     - ``pytcl.coordinate_systems.conversions.enu2ecef`` (as ``ECEF2ENU``;
       agrees exactly)
   * - ``findUTMZone``
     - ``pytcl.coordinate_systems.projections.utm_zone`` (no ``hemisphereFlip``:
       zones are always positive; at latitudes of 84 degrees and above, where
       MATLAB flags ``invalidLat`` but still applies the Svalbard exception,
       pytcl does not)
   * - ``getEllipsHarmAxes``
     - ``pytcl.coordinate_systems.conversions.get_ellips_harm_axes``
   * - ``GPS2TAI``
     - ``pytcl.astronomical.time_scales.gps2tai``
   * - ``GPS2UTC``
     - ``pytcl.astronomical.time_scales.gps2utc``
   * - ``HessianChainRule``
     - ``pytcl.coordinate_systems.hessians.measurement_hessians.hessian_chain_rule``
   * - ``HessianOfAffineTransFun``
     - ``pytcl.coordinate_systems.hessians.measurement_hessians.hessian_of_affine_trans_fun``
   * - ``JulDate2JulEpoch``
     - ``pytcl.astronomical.time_scales.jul_date2jul_epoch``
   * - ``JulEpoch2JulDate``
     - ``pytcl.astronomical.time_scales.jul_epoch2jul_date``
   * - ``monostatRuv2CartTaylor``
     - ``pytcl.coordinate_systems.conversions.covariance_conversions.monostat_ruv2cart_taylor``
   * - ``NED2ECEF``
     - ``pytcl.coordinate_systems.conversions.ned2ecef`` (as ``ECEF2ENU``;
       agrees exactly)
   * - ``normVecJacob``
     - ``pytcl.coordinate_systems.jacobians.measurement_jacobians.norm_vec_jacob``
   * - ``osculatingSpher4LatLon``
     - ``pytcl.navigation.geodesy.osculating_sphere``
   * - ``pol2Cart``
     - ``pytcl.coordinate_systems.conversions.spherical.pol2cart``
       (``systemType`` 0; 1 is the swapped outputs; the bistatic arguments
       and the azimuth-only unit-vector form are unported; agrees exactly)
   * - ``polAngGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.pol_ang_gradient``
   * - ``polarU2DCrossGrad``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.polar_u_2d_cross_grad``
   * - ``polarU2DCrossHessian``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.polar_u_2d_cross_hessian``
   * - ``quat2RotMat``
     - ``pytcl.coordinate_systems.rotations.rotations.quat2rotmat`` (MATLAB's
       default ``'right'`` quaternion: scalar first, Hamilton, active
       rotation, the same as pytcl's; agrees to 1.1e-16. ``'left'`` is
       unported; pytcl normalizes its input, MATLAB does not)
   * - ``rangeGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.range_gradient``
   * - ``rangeHessian``
     - ``pytcl.coordinate_systems.hessians.component_hessians.range_hessian``
   * - ``rangeRateGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.range_rate_gradient``
   * - ``rotAxis2Vec``
     - ``pytcl.coordinate_systems.rotations.rot_axis_to_vec``
   * - ``rotMat2Quat``
     - ``pytcl.coordinate_systems.rotations.rotations.rotmat2quat`` (``'right'``
       only; pytcl returns ``qw >= 0``, MATLAB's sign depends on its branch,
       so quaternions agree up to sign, to 4.4e-16, including rotations
       within 1e-9 of 180 degrees)
   * - ``ruv2Cart``
     - ``pytcl.coordinate_systems.conversions.spherical.ruv2cart`` (aligned
       monostatic) / ``pytcl.coordinate_systems.conversions.uv.ruv2cart_bistatic``
       (full bistatic)
   * - ``ruv2Ruv``
     - ``pytcl.coordinate_systems.conversions.uv.ruv2ruv``
   * - ``ruv2RuvCubature``
     - ``pytcl.coordinate_systems.conversions.covariance_conversions.ruv2ruv_cubature``
   * - ``spherAng2Uv``
     - ``pytcl.coordinate_systems.conversions.uv.spher_ang2uv``
   * - ``spherAngGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.spher_ang_gradient``
   * - ``spherAngHessian``
     - ``pytcl.coordinate_systems.hessians.component_hessians.spher_ang_hessian``
   * - ``spherAngUvCrossGrad``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.spher_ang_uv_cross_grad``
   * - ``spherAngUvCrossHessian``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.spher_ang_uv_cross_hessian``
   * - ``stateCart2Ruv``
     - ``pytcl.coordinate_systems.conversions.uv.state_cart2ruv``
   * - ``stateRuv2Cart``
     - ``pytcl.coordinate_systems.conversions.uv.state_ruv2cart``
   * - ``TAI2GPS``
     - ``pytcl.astronomical.time_scales.tai2gps``
   * - ``TAI2TT``
     - ``pytcl.astronomical.time_scales.tai2tt``
   * - ``TAI2UTC``
     - ``pytcl.astronomical.time_scales.tai2utc``
   * - ``TCB2TDB``
     - ``pytcl.astronomical.time_scales.tcb2tdb``
   * - ``TCG2TT``
     - ``pytcl.astronomical.time_scales.tcg2tt``
   * - ``TDB2BesselEpoch``
     - ``pytcl.astronomical.time_scales.tdb2besselian_epoch``
   * - ``TDB2TCB``
     - ``pytcl.astronomical.time_scales.tdb2tcb``
   * - ``TDB2TT``
     - ``pytcl.astronomical.time_scales.tdb2tt``
   * - ``TDOAGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.tdoa_gradient``
   * - ``TT2GAST``
     - ``pytcl.astronomical.time_scales.tt2gast`` (IAU 2006 only: MATLAB's
       ``version`` 1982 and 2000 are unported; bit-identical to MATLAB over
       1962-2050 when ``delta_t_ut1`` is given. MATLAB fills an omitted
       ``deltaT`` from ``getEOP``; pytcl defaults it to 0, about 69 s of UT1
       or 0.3 deg for current dates)
   * - ``TT2GMST``
     - ``pytcl.astronomical.time_scales.tt2gmst`` (IAU 2006 only: MATLAB's
       ``version`` 1982 and 2000 are unported; bit-identical to MATLAB over
       1962-2050 when ``delta_t_ut1`` is given. MATLAB fills an omitted
       ``deltaT`` from ``getEOP``; pytcl defaults it to 0, about 69 s of UT1
       or 0.3 deg for current dates)
   * - ``TT2LAST``
     - ``pytcl.astronomical.time_scales.tt2last`` (takes an east longitude,
       not ``rObsITRS``, and has no polar-motion argument: MATLAB differs
       by up to 3e-6 rad for xp, yp of 2e-6 rad, 1e-10 rad with none. pytcl
       wraps to [0, 2*pi), MATLAB to [-pi, pi). The 1e-10 rad holds with
       ``delta_t_ut1`` given; MATLAB fills an omitted ``deltaT`` and ``xpyp``
       from ``getEOP``, pytcl defaults ``delta_t_ut1`` to 0, about 0.3 deg
       for current dates)
   * - ``TT2LMST``
     - ``pytcl.astronomical.time_scales.tt2lmst`` (takes an east longitude,
       not ``rObsITRS``, and has no polar-motion argument: MATLAB differs
       by up to 3e-6 rad for xp, yp of 2e-6 rad, 1e-10 rad with none. pytcl
       wraps to [0, 2*pi), MATLAB to [-pi, pi). The 1e-10 rad holds with
       ``delta_t_ut1`` given; MATLAB fills an omitted ``deltaT`` and ``xpyp``
       from ``getEOP``, pytcl defaults ``delta_t_ut1`` to 0, about 0.3 deg
       for current dates)
   * - ``TT2TAI``
     - ``pytcl.astronomical.time_scales.tt2tai``
   * - ``TT2TCG``
     - ``pytcl.astronomical.time_scales.tt2tcg``
   * - ``TT2TDB``
     - ``pytcl.astronomical.time_scales.tt2tdb``
   * - ``TT2UTC``
     - ``pytcl.astronomical.time_scales.tt2utc``
   * - ``uGradient2D``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.u_gradient_2d``
   * - ``uGradient3D``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.u_gradient_3d``
   * - ``uHessian2D``
     - ``pytcl.coordinate_systems.hessians.component_hessians.u_hessian_2d``
   * - ``uHessian3D``
     - ``pytcl.coordinate_systems.hessians.component_hessians.u_hessian_3d``
   * - ``uPolar2DCrossGrad``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.u_polar_2d_cross_grad``
   * - ``uPolar2DCrossHessian``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.u_polar_2d_cross_hessian``
   * - ``UTC2GPS``
     - ``pytcl.astronomical.time_scales.utc2gps``
   * - ``UTC2TAI``
     - ``pytcl.astronomical.time_scales.utc2tai``
   * - ``UTC2TT``
     - ``pytcl.astronomical.time_scales.utc2tt``
   * - ``uv2SpherAng``
     - ``pytcl.coordinate_systems.conversions.uv.uv2spher_ang``
   * - ``uv2SpherAngCubature``
     - ``pytcl.coordinate_systems.conversions.covariance_conversions.uv2spher_ang_cubature``
   * - ``uvGradient``
     - ``pytcl.coordinate_systems.jacobians.component_gradients.uv_gradient``
   * - ``uvHessian``
     - ``pytcl.coordinate_systems.hessians.component_hessians.uv_hessian``
   * - ``uvSpherAngCrossGrad``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.uv_spher_ang_cross_grad``
   * - ``uvSpherAngCrossHessian``
     - ``pytcl.coordinate_systems.hessians.cross_derivatives.uv_spher_ang_cross_hessian``

Dynamic Estimation
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``batchLSLinMeasLinDyn``
     - ``pytcl.dynamic_estimation.batch_estimation.batch_ls_lin_meas_lin_dyn``
   * - ``batchLSNonlinMeasLinDyn``
     - ``pytcl.dynamic_estimation.batch_estimation.batch_ls_nonlin_meas_lin_dyn``
   * - ``batchLSNonlinMeasLinDynLM``
     - ``pytcl.dynamic_estimation.batch_estimation.batch_ls_nonlin_meas_lin_dyn_lm``
   * - ``batchLSNonlinMeasNonlinDyn``
     - ``pytcl.dynamic_estimation.batch_estimation.batch_ls_nonlin_meas_nonlin_dyn``
   * - ``batchLSNonlinMeasNonlinDynLM``
     - ``pytcl.dynamic_estimation.batch_estimation.batch_ls_nonlin_meas_nonlin_dyn_lm``
   * - ``BLUEPolarMeasUpdateApprox``
     - ``pytcl.dynamic_estimation.kalman.blue.blue_polar_meas_update``
   * - ``BLUESpherMeasUpdateApprox``
     - ``pytcl.dynamic_estimation.kalman.blue.blue_spher_meas_update``
   * - ``calcQMCKalmanGain``
     - ``pytcl.dynamic_estimation.kalman.qmc.calc_qmc_kalman_gain``
   * - ``correctAssocProbApprox``
     - ``pytcl.dynamic_estimation.performance_prediction.correct_assoc_prob_approx``
   * - ``cubKalUpdate``
     - ``pytcl.dynamic_estimation.kalman.unscented.ckf_update``
       (MATLAB has no separate UKF: ``cubKalUpdate`` with
       ``thirdOrderCubPoints(numDim, 1)`` points is its unscented filter;
       pytcl's ``ukf_update`` uses scaled ``alpha``/``beta``/``kappa`` sigma
       points instead). Compared against MATLAB with the 2n-point rule
       (``thirdOrderCubPoints(numDim, 1)``, pytcl's default) and with
       ``fifthOrderCubPoints`` (MATLAB's default; its captured points are
       passed to pytcl through ``points``/``weights``, since pytcl's
       ``fifth_order_cubature_points`` is a different rule); the
       ``innovTrans``/``measAvgFun``/
       ``stateDiffTrans``/``stateTrans`` hooks have no pytcl counterpart)
   * - ``discCubKalPred``
     - ``pytcl.dynamic_estimation.kalman.unscented.ckf_predict``
       (MATLAB has no separate UKF: ``discCubKalPred`` with
       ``thirdOrderCubPoints(numDim, 1)`` points is its unscented filter;
       pytcl's ``ukf_predict`` uses scaled ``alpha``/``beta``/``kappa`` sigma
       points instead). Compared with the same two point sets as
       ``cubKalUpdate``; the ``stateDiffTrans``/``stateAvgFun``/
       ``stateTrans`` hooks have no pytcl counterpart)
   * - ``discEKFPred``
     - ``pytcl.dynamic_estimation.kalman.extended.ekf_predict``
       (compared with an explicit Jacobian; MATLAB's ``FHessian``
       second-order terms and numerical-Jacobian default are not ported
       here)
   * - ``discKalPred``
     - ``pytcl.dynamic_estimation.kalman.linear.kf_predict``
       (MATLAB's ``u`` is added directly; pytcl takes ``B`` and ``u``, so
       ``B=I`` reproduces it)
   * - ``DiscPriorPModel``
     - ``pytcl.dynamic_estimation.performance_prediction.disc_prior_p_model``
   * - ``discQMCKalPred``
     - ``pytcl.dynamic_estimation.kalman.qmc.qmc_kf_predict``
       (compared sample for sample against MATLAB: MATLAB draws one
       ``randn(xDim, numSamples)``; ``normal_draws`` takes that matrix. The
       covariance is factored as
       MATLAB's ``cholSemiDef(P, 'lower')`` does (method 0: ``ldl`` then
       ``tria``), provided SciPy's and MATLAB's ``ldl`` choose the same pivots
       (they do on every captured case). Compared with linear, nonlinear and
       circular-state hooks, a rank-deficient prior and the default
       ``numSamples``. An indefinite ``P`` raises ``LinAlgError`` where MATLAB
       floors it.)
   * - ``EKalmanBatchSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.ekalman_batch_smoother``
   * - ``EKFUpdate``
     - ``pytcl.dynamic_estimation.kalman.extended.ekf_update``
       (compared at ``numIter=0`` with an explicit Jacobian; MATLAB's
       iteration, ``HHessian`` terms and ``innovTrans``/``measPredTrans``/
       ``stateDiffTrans``/``stateTrans`` hooks are not part of this
       function)
   * - ``EnKFDiscPred``
     - ``pytcl.dynamic_estimation.kalman.ensemble.enkf_predict``
   * - ``EnKFUpdate``
     - ``pytcl.dynamic_estimation.kalman.ensemble.enkf_update``
   * - ``ESRIFDiscPred``
     - ``pytcl.dynamic_estimation.information_filter.esrif_predict``
   * - ``ESRIFUpdate``
     - ``pytcl.dynamic_estimation.information_filter.esrif_update``
   * - ``FIMPostNoClutter``
     - ``pytcl.dynamic_estimation.performance_prediction.fim_post_no_clutter``
   * - ``FIMPredNoClutter``
     - ``pytcl.dynamic_estimation.performance_prediction.fim_pred_no_clutter``
   * - ``FPInfoBatchSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.fp_info_batch_smoother``
   * - ``FPInfoIntervalSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.fp_info_interval_smoother``
   * - ``HInfinityUpdate``
     - ``pytcl.dynamic_estimation.kalman.h_infinity.hinf_update``
       (equivalent under ``gammaVal = 1/gamma^2`` and ``QBar = L'L``;
       MATLAB takes ``RInv``, pytcl takes ``R``. Where
       ``inv(PPred) - gammaVal*QBar + H'*RInv*H`` is not positive definite
       MATLAB inverts it regardless and returns an indefinite covariance,
       while pytcl reports ``feasible=False`` and regularizes -- only the
       feasible branch matches)
   * - ``infoFilterDiscPred``
     - ``pytcl.dynamic_estimation.kalman.linear.information_filter_predict``
       (no control input: MATLAB's ``yPred = DInv\yPrev + PInvPred*u``
       equals the pytcl prediction plus ``PInvPred*u``; pytcl also
       inverts ``Y``, so the singular-information cases belong to
       ``pytcl.dynamic_estimation.information_filter``)
   * - ``infoFilterUpdate``
     - ``pytcl.dynamic_estimation.kalman.linear.information_filter_update``
   * - ``KalmanBatchSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.kalman_batch_smoother``
   * - ``KalmanFIRSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.kalman_fir_smoother``
   * - ``KalmanFIRSmootherCoeffs``
     - ``pytcl.dynamic_estimation.batch_smoothers.kalman_fir_smoother_coeffs``
   * - ``KalmanIntervalSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.kalman_interval_smoother``
   * - ``KalmanUpdate``
     - ``pytcl.dynamic_estimation.kalman.linear.kf_update``
       (MATLAB's ``condIssue`` pseudo-inverse option has no pytcl
       counterpart; pytcl also returns the innovation likelihood)
   * - ``linTargetIsUntrackable``
     - ``pytcl.dynamic_estimation.performance_prediction.lin_target_is_untrackable``
   * - ``multipleModelPred``
     - ``pytcl.dynamic_estimation.imm.multiple_model_pred`` (IMM, AMM,
       GPB1, GPB2; unequal state dimensions). ``imm_predict`` is pytcl's
       textbook-order IMM, which mixes *before* predicting -- results
       differ, see the ``imm`` module docstring
   * - ``multipleModelUpdate``
     - ``pytcl.dynamic_estimation.imm.multiple_model_update`` (the IMM
       propagates the model probabilities on a missed detection, where
       MATLAB keeps them; see its Notes)
   * - ``PCRLBPredAdd``
     - ``pytcl.dynamic_estimation.performance_prediction.pcrlb_pred_add``
   * - ``PCRLBUpdateAddNoClutter``
     - ``pytcl.dynamic_estimation.performance_prediction.pcrlb_update_add_no_clutter``
   * - ``QMCKalMeasPred``
     - ``pytcl.dynamic_estimation.kalman.qmc.qmc_kf_meas_pred``
       (compared sample for sample against MATLAB. MATLAB draws one
       ``randn(xDim, numSamples)`` per component; ``normal_draws`` takes them
       stacked as ``(xDim, numSamples, numComp)``. The covariance is factored
       as MATLAB's ``cholSemiDef(P, 'lower', 1)`` does, ``L*sqrt(D)`` from
       ``ldl`` without triangularization, so the draws reproduce its run
       including when ``ldl`` pivots (``P = [0.1 0.2; 0.2 1]`` and a 3x3 case),
       provided SciPy's and MATLAB's ``ldl`` choose the same pivots (they do on
       every captured case), and on a rank-deficient ``P``. An indefinite ``P`` raises ``LinAlgError`` where
       MATLAB floors it, as ``chol_semi_def`` does.)
   * - ``QMCKalUpdate``
     - ``pytcl.dynamic_estimation.kalman.qmc.qmc_kf_update``
       (compared sample for sample against MATLAB. MATLAB draws one
       ``randn(xDim, numSamples)``; ``normal_draws`` takes that matrix. The
       covariance is factored as MATLAB's ``cholSemiDef(P, 'lower', 1)`` does,
       ``L*sqrt(D)`` from ``ldl`` without triangularization, so the draws
       reproduce its run including when ``ldl`` pivots
       (``P = [0.1 0.2; 0.2 1]`` and a 3x3 case), provided SciPy's and MATLAB's
       ``ldl`` choose the same pivots (they do on every captured case), and on
       a rank-deficient ``P``. Compared
       with range/bearing and circular innovation, measurement-average and
       state hooks. An indefinite ``P`` raises ``LinAlgError`` where MATLAB
       floors it, as ``chol_semi_def`` does.)
   * - ``QMCKalUpdateWithPred``
     - ``pytcl.dynamic_estimation.kalman.qmc.qmc_kf_update_with_pred``
   * - ``RiccatiPostNoClutter``
     - ``pytcl.dynamic_estimation.performance_prediction.riccati_post_no_clutter``
   * - ``RiccatiPredNoClutter``
     - ``pytcl.dynamic_estimation.performance_prediction.riccati_pred_no_clutter``
   * - ``sqrtCubKalBatchSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.sqrt_cub_kal_batch_smoother``
   * - ``sqrtCubKalUpdate``
     - ``pytcl.dynamic_estimation.kalman.sqrt_cubature.sqrt_ckf_update``
   * - ``sqrtDiscCubKalPred``
     - ``pytcl.dynamic_estimation.kalman.sqrt_cubature.sqrt_ckf_predict``
   * - ``sqrtDiscKalPred``
     - ``pytcl.dynamic_estimation.kalman.square_root.srkf_predict``
       (compared through ``S*S'``; accepts a rank-deficient ``SPrev`` like
       MATLAB, but ``S_Q`` must be square)
   * - ``sqrtInfoBatchSmoother``
     - ``pytcl.dynamic_estimation.batch_smoothers.sqrt_info_batch_smoother``
       (deliberately not a transcription: the shipped file reads
       ``Rw``/``Rwx`` one index low, so its first smoothed step is NaN, and
       injects ``u`` into the smoothing QR. Validated against MATLAB runs
       of two shims generated from the shipped text, one fixing each
       defect)
   * - ``sqrtInfoFilterDiscPred``
     - ``pytcl.dynamic_estimation.information_filter.srif_predict``
   * - ``sqrtInfoFilterUpdate``
     - ``pytcl.dynamic_estimation.information_filter.srif_update``
   * - ``sqrtKalmanUpdate``
     - ``pytcl.dynamic_estimation.kalman.square_root.srkf_update``
       (compared through ``S*S'``; a rank-deficient ``SPred`` returns a
       rank-deficient factor as in MATLAB)
   * - ``trackPurityLinApprox``
     - ``pytcl.dynamic_estimation.performance_prediction.track_purity_lin_approx``
   * - ``twoPointDiffInit``
     - ``pytcl.dynamic_estimation.batch_estimation.two_point_diff_init``

Dynamic Models
^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``FCoordTurn2D``
     - ``pytcl.dynamic_models.discrete_time.coordinated_turn.f_coord_turn_2d``
       (``TurnRate`` with ``discPoint=0`` and ``tauTurn=Inf`` only; the
       state is ``[x, vx, y, vy(, omega)]``, MATLAB's ``[x; y; xdot; ydot;
       omega]``; pytcl evaluates ``sin(wT)/w`` and ``(1-cos(wT))/w`` without the
       cancellation MATLAB has at small ``wT``. ``TransAccel``, the turn-rate
       time constant, the other ``discPoint`` linearizations and the linear-acceleration state have no
       counterpart)
   * - ``FGaussMarkov``
     - ``pytcl.dynamic_models.discrete_time.singer.f_singer`` -- **order 2
       only.** MATLAB's is arbitrary-order; orders 0 (Ornstein-Uhlenbeck)
       and 1 (integrated OU) have no pytcl counterpart. pytcl interleaves
       the state per dimension where MATLAB stacks derivative-major, so
       compare after reordering the state.
   * - ``FPolyKal``
     - ``pytcl.dynamic_models.discrete_time.polynomial.f_poly_kal``
       (arbitrary ``order``, matching MATLAB up to the state ordering
       (interleaved here, derivative-major in MATLAB); ``f_constant_velocity``
       is the ``order=1`` case)
   * - ``QCoordTurn``
     - ``pytcl.dynamic_models.process_noise.q_coord_turn_2d`` (length-5
       state) and ``q_coord_turn_3d`` (length-7) -- interleaved state and
       standard deviations, not variances; the linear-acceleration states
       (lengths 6 and 8) have no counterpart.
   * - ``QGaussMarkov``
     - ``pytcl.dynamic_models.process_noise.q_singer`` -- **order 2 only**,
       same limitation as ``FGaussMarkov`` above.
   * - ``QPolyKal``
     - ``pytcl.dynamic_models.process_noise.q_poly_kal`` (arbitrary
       ``order``, matching MATLAB; ``q_constant_velocity`` is the
       ``order=1`` case)

Gravity
^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``altEllipsParam2Flattening``
     - ``pytcl.gravity.models.alt_ellips_param_to_flattening``
   * - ``ellipsGravCoeffs``
     - ``pytcl.gravity.models.ellips_grav_coeffs``
   * - ``ellipsParam2Grav``
     - ``pytcl.gravity.models.ellips_param_to_grav``
   * - ``getEGMGeoidHeight``
     - ``pytcl.gravity.egm.geoid_height`` / ``pytcl.gravity.egm.geoid_heights`` (the mean-tide
       conversion uses 29.6 where MATLAB has 26.9; see its Notes)
   * - ``getEGMWGS84TCoeffs``
     - ``pytcl.gravity.egm.egm_wgs84_t_coeffs``
   * - ``getEGMZeta2NCoeffs``
     - ``pytcl.gravity.egm.load_egm_zeta_to_n_coefficients``

Magnetism
^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``CartCD2ITRS``
     - ``pytcl.magnetism.coordinates.cart_cd2itrs``
   * - ``geogHeading2Mag``
     - ``pytcl.magnetism.coordinates.geog_heading2mag``
   * - ``getIGRFCoeffs``
     - ``pytcl.magnetism.igrf.create_igrf14_coefficients``
   * - ``getWMMCoeffs``
     - ``pytcl.magnetism.wmm.create_wmm2025_coefficients`` (``dataSet=0``) and
       ``pytcl.magnetism.emm.load_emm_coefficients`` with ``"WMMHR2025"``
       (``dataSet=1``); Schmidt semi-normalized in nT, MATLAB's
       ``fullyNormalize=false`` scaled by 1e9
   * - ``ITRS2CartCD``
     - ``pytcl.magnetism.coordinates.itrs2cart_cd``
   * - ``ITRS2MagneticApex``
     - ``pytcl.magnetism.coordinates.itrs2magnetic_apex``
   * - ``ITRS2QD``
     - ``pytcl.magnetism.coordinates.itrs2qd``
   * - ``magHeading2Geog``
     - ``pytcl.magnetism.coordinates.mag_heading2geog``
   * - ``spherCD2SpherITRS``
     - ``pytcl.magnetism.coordinates.spher_cd2spher_itrs``
   * - ``spherITRS2SpherCD``
     - ``pytcl.magnetism.coordinates.spher_itrs2spher_cd``
   * - ``trace2EarthMagApex``
     - ``pytcl.magnetism.coordinates.trace2earth_mag_apex``

Mathematical Functions
^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``arbOrder2DSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (odd ``degree >= 9``; a different
       construction with the same exactness)
   * - ``arbOrderGaussCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.spherical_radial_points``
       (``beta`` = MATLAB ``beta``;
       ``degree = 2*n - 1``. Algorithms 0 and 1 only, and **not the same
       points**: both integrate every polynomial through ``degree`` against
       ``N(0, I) * |x|^beta``, which is what is compared. Algorithm 1 is
       wrong in MATLAB for odd ``n``: its weights do not sum to the weighting
       function's mass. Algorithms 2 and 3 and ``randomize`` have no
       counterpart)
   * - ``arbOrderSpherCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.ball_cubature_points`` (odd ``degree >= 9``,
       ``degree = 2*order - 1``)
   * - ``arbOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (odd ``degree >= 9``; a different
       construction with the same exactness)
   * - ``BellNumber``
     - ``pytcl.mathematical_functions.combinatorics.combinatorics.bell_number``
       (equivalent: pytcl returns the exact integer, MATLAB a double. MATLAB's
       values for ``n <= 218`` are the nearest doubles to the exact integers
       and agree with ``float(bell_number(n))`` exactly; from ``n = 219`` MATLAB
       returns ``Inf``. Compared for ``n`` 0 to 40, 60, 100, 150 and 200, and at
       ``n`` = 219, 220, 221 and 250)
   * - ``BetaD``
     - ``pytcl.mathematical_functions.statistics.distributions.Beta``
   * - ``calcCubPointMoments``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.cubature_point_moments``
       (no ``innovTrans``/``meanFun``;
       MATLAB's default points are ``fifthOrderCubPoints(numDim)``, pytcl
       requires its points)
   * - ``CatalanNumber``
     - ``pytcl.mathematical_functions.combinatorics.combinatorics.catalan_number``
       (equivalent, one-argument ``C(n)`` only; the two-argument ballot number
       ``C(p, q)`` is not ported. pytcl returns the exact integer, MATLAB a
       double that is exact through ``n = 30`` and within 1.1e-15 relative
       after, compared for ``n`` up to 40, 60, 100 and 150)
   * - ``ChiSquareD``
     - ``pytcl.mathematical_functions.statistics.distributions.ChiSquared``
   * - ``cholSemiDef``
     - ``pytcl.mathematical_functions.basic_matrix.decompositions.chol_semi_def``
       (equivalent, compared against ``cholSemiDef(A, 'lower')``, method 0.
       pytcl returns the lower factor by default where MATLAB's default is
       ``'upper'``, and uses a Cholesky with an eigendecomposition fallback
       where MATLAB uses ``ldl`` and ``tria``; methods 1 to 4 and ``epsVal``
       are not ported. Positive definite input gives the same factor (to 1e-13;
       6e-11 for a condition number of 1e13). A rank-deficient factor is not
       unique: both satisfy ``L L' = A`` with a lower-triangular factor and
       non-negative diagonal, but pytcl's trailing pivots are up to 4e-7
       where MATLAB's are exactly 0. A matrix with an eigenvalue below
       ``-tol * max|eig|`` raises ``LinAlgError`` where MATLAB floors the
       pivot and returns a factor with ``L L'`` far from ``A``)
   * - ``ClenshawCurtisPoints1D``
     - ``pytcl.mathematical_functions.numerical_integration.quadrature.clenshaw_curtis_points_1d``
   * - ``commutationMatrix``
     - ``pytcl.mathematical_functions.basic_matrix.special_matrices.commutation_matrix``
   * - ``conformMapQuadPts1D``
     - ``pytcl.mathematical_functions.numerical_integration.quadrature.conform_map_quad_pts_1d``
   * - ``Debye``
     - ``pytcl.mathematical_functions.special_functions.debye.debye``
       (equivalent: MATLAB returns the raw integral, pytcl the normalized
       function, so ``Debye(x, n) = debye(n, x) * x^n / n``. Compared for kind
       1, n from 1 to 12, x from -20 to 700, agreeing to 1e-14 relative for
       ``|x| >= 0.01``; MATLAB's adaptive integral is off by up to 3e-11
       relative at ``x = 1e-6``. ``Debye(0) = 0`` in MATLAB, ``D_n(0) = 1``
       here. Kind 2 and ``ulim`` are not ported)
   * - ``duplicationMatrix``
     - ``pytcl.mathematical_functions.basic_matrix.special_matrices.duplication_matrix``
   * - ``eliminationMatrix``
     - ``pytcl.mathematical_functions.basic_matrix.special_matrices.elimination_matrix``
   * - ``erfI``
     - ``pytcl.mathematical_functions.special_functions.error_functions.erfi``
   * - ``ExponentialD``
     - ``pytcl.mathematical_functions.statistics.distributions.Exponential``
   * - ``fallingFactorial``
     - ``pytcl.mathematical_functions.special_functions.hypergeometric.falling_factorial``
   * - ``FejerPoints1D``
     - ``pytcl.mathematical_functions.numerical_integration.quadrature.fejer_points_1d``
   * - ``fifthOrderCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.fifth_order_cubature_points``
       (``fifthOrderCubPoints(numDim, 3)``, Stroud's E_n^{r^2} 5-2 with
       ``2*numDim^2 + 1`` points, for ``numDim >= 2``. **MATLAB's default is
       a different rule** (algorithm 0, ``2^numDim + 2*numDim`` points, for
       ``numDim >= 3``; algorithm 2 for ``numDim == 2``; algorithm 14 for
       ``numDim == 1``), and its algorithm 3 errors at ``numDim == 1``.
       Algorithms other than 3 and ``randomize`` have no counterpart)
   * - ``fifthOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=5``)
   * - ``fifthOrderSimplexCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.simplex_cubature_points`` (``degree=5``)
   * - ``fifthOrderSpherCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.ball_cubature_points`` (``degree=5``)
   * - ``fifthOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (``degree=5``)
   * - ``firstOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=1``)
   * - ``firstOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (``degree=1``)
   * - ``fourteenthOrderCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.fourteenth_order_cubature_points``
       (``numDim == 3`` and any ``beta``; no ``randomize``)
   * - ``fourteenthOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (``degree=14``, ``n=3``)
   * - ``fourthOrderSimplexCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.simplex_cubature_points`` (``degree=4``)
   * - ``GammaD``
     - ``pytcl.mathematical_functions.statistics.distributions.Gamma``
   * - ``GaussianD``
     - ``pytcl.mathematical_functions.statistics.distributions.Gaussian``
   * - ``GaussianLCDSamples``
     - ``pytcl.mathematical_functions.numerical_integration.lcd_samples.gaussian_lcd_samples``
   * - ``GaussianMixtureD``
     - ``pytcl.clustering.gaussian_mixture.GaussianMixture``
   * - ``GenzKeisterPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.genz_keister_points``
       (``algorithm`` 0 and 1 and ``epsVal``; no custom ``nu`` increment
       vector and no ``randomize``)
   * - ``JacobiEllipticFuncVals``
     - ``pytcl.mathematical_functions.special_functions.elliptic.jacobi_elliptic``
       (both take the parameter ``m`` = modulus squared. Compared for 11
       values of ``m`` from -3 to 4, including ``m < 0``, ``m > 1`` and
       ``m = 1``, and x from -5 to 5, agreeing to 3e-15)
   * - ``MarcumQ``
     - ``pytcl.mathematical_functions.special_functions.marcum_q.marcum_q``
       (integer order only; MATLAB's non-integer ``mu`` and ``returnOneMinus``
       are not ported. Compared on 342 points, ``mu`` in {1, 2, 5, 20},
       ``alpha`` to 1000. MATLAB computes ``1 - P`` and is accurate to about
       1e-12 absolute: pytcl matches it to 2e-11 absolute wherever MATLAB
       converged, and is correct in the deep tail, where MATLAB returns 0 or
       noise below 1e-16 (checked against mpmath to 4e-14 relative down to 1e-300 on the 180
       grid points with ``0 < alpha <= 30``). MATLAB's series is capped at
       5000 iterations and warns for ``alpha >= 200``, up to 1.4e-3 relative off on the checked rows;
       ``MarcumQ(mu, alpha, 0)`` returns 0 with a warning for ``alpha > 0``
       where ``Q = 1``)
   * - ``MMOSPAApprox``
     - ``pytcl.performance_evaluation.mospa.mmospa_approx``
   * - ``NALegendreCosRat``
     - ``pytcl.gravity.spherical_harmonics.na_legendre_cos_rat``
   * - ``ninthOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=9``)
   * - ``normHelmholtz``
     - ``pytcl.gravity.spherical_harmonics.norm_helmholtz``
   * - ``nullspace``
     - ``pytcl.mathematical_functions.basic_matrix.decompositions.null_space``
       (right null space; MATLAB's left null space is ``null_space(A.T).T``.
       Compared by the projector ``N N'``, not the basis. pytcl's default rank
       tolerance is MATLAB ``matrixRank`` algorithm 3, not its default
       algorithm 0, so they disagree on a matrix whose smallest singular value
       lies between ``eps(norm(A, 1))`` and ``max(m, n) * eps * s_max``. MATLAB's
       ``nullspace`` errors on a single-row or single-column matrix, because
       ``matrixRank.m`` line 41 calls ``diag`` on a vector)
   * - ``perm``
     - ``pytcl.mathematical_functions.combinatorics.matrix_permanent``
       (the matrix **permanent**; ``gamma_functions.perm`` is the
       permutation coefficient nPk, a different function)
   * - ``PoissonD``
     - ``pytcl.mathematical_functions.statistics.distributions.Poisson``
   * - ``polygamma``
     - ``pytcl.mathematical_functions.special_functions.gamma_functions.polygamma``
   * - ``polyRootsMultiDim``
     - ``pytcl.mathematical_functions.polynomials.poly_roots_multi_dim``
   * - ``secondOrderCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.second_order_cubature_points``
       (no ``randomize``)
   * - ``secondOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=2``)
   * - ``secondOrderSimplexCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.simplex_cubature_points`` (``degree=2``)
   * - ``secondOrderSpherCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.ball_cubature_points`` (``degree=2``)
   * - ``seventhOrderCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.seventh_order_cubature_points``
   * - ``seventhOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=7``)
   * - ``seventhOrderSpherCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.ball_cubature_points`` (``degree=7``)
   * - ``seventhOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (``degree=7``)
   * - ``spherHarmonicEval``
     - ``pytcl.gravity.spherical_harmonics.spher_harmonic_eval`` (potential,
       gradient and Hessian, Legendre's and Pines' methods;
       ``spherical_harmonic_sum`` is pytcl's own potential-only form)
   * - ``spherSurfPoints2GaussPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.sphere_surface_to_gauss_points``
       (surface weights sum to 1 here, to the sphere's area in MATLAB;
       no ``randomize``. **MATLAB is wrong when** ``ceil((order + 1)/2)`` **is
       odd** (``order`` 1, 4, 5, 8, 9, ...): its radial rule has a node at zero
       that it keeps at full weight or drops, so the weights do not sum to
       the weighting function's mass, and pytcl is correct there. Compared
       where the count is even)
   * - ``StudentTD``
     - ``pytcl.mathematical_functions.statistics.distributions.StudentT``
   * - ``subfactorial``
     - ``pytcl.mathematical_functions.combinatorics.combinatorics.subfactorial``
       (pytcl returns the exact integer. MATLAB evaluates
       ``round(exp(gammaln(n+1)-1))`` (``subfactorial.m`` line 26): exact for
       ``n`` 1 to 17, off by up to 2.6e-14 relative from ``n = 18``
       (2355301661033951 for 2355301661033953, still below ``2^53``), a
       genuine defect. ``n = 0`` is outside MATLAB's documented domain (``n >= 1``),
       where it returns 0; pytcl returns the standard value 1)
   * - ``thirdOrderNDimCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.cube_cubature_points`` (``degree=3``)
   * - ``thirdOrderSimplexCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.simplex_cubature_points`` (``degree=3``)
   * - ``thirdOrderSpherCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.ball_cubature_points`` (``degree=3``)
   * - ``thirdOrderSpherSurfCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.region_cubature.spherical_surface_cubature_points`` (``degree=3``)
   * - ``thirdOrderStudentTCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.student_t_cubature_points``
       (unit points; MATLAB's ``mu`` and ``SR`` are applied with
       ``transform_cubature_points``)
   * - ``totalLeastSquares``
     - ``pytcl.static_estimation.least_squares.total_least_squares``
       (equivalent: one right-hand side and no weights; MATLAB's ``d``, ``t``
       and multiple columns of ``B`` are not ported, pytcl's ``rank`` has no
       MATLAB counterpart. ``x`` and the corrections ``E0``, ``R0`` agree to
       1e-15)
   * - ``transformCubPoints``
     - ``pytcl.mathematical_functions.numerical_integration.cubature_points.transform_cubature_points``
   * - ``tria``
     - ``pytcl.mathematical_functions.basic_matrix.decompositions.tria``
   * - ``triangleArea``
     - ``pytcl.mathematical_functions.geometry.geometry.triangle_area``
       (signed and ``onlyPositive`` area in 2-D agree to 1.4e-16 relative, and
       ``return_gradient=True`` returns ``dAdv1`` bit-identically; 3-D vertices
       are a pytcl extension where MATLAB ignores the third coordinate, and
       reject ``return_gradient``. For vertices far from the origin MATLAB's
       ``accurateSum`` of six rounded products loses the area, e.g. 0 for a
       right triangle of area 0.5 at ``1e8`` (``triangleArea.m`` line 63), so
       its ``onlyPositive`` gradient is zeroed there; pytcl differences the
       vertices first and matches exact rational arithmetic)
   * - ``UniformD``
     - ``pytcl.mathematical_functions.statistics.distributions.Uniform``
   * - ``vec``
     - ``pytcl.core.array_utils.vec``
   * - ``VonMisesD``
     - ``pytcl.mathematical_functions.statistics.distributions.VonMises``
   * - ``WishartD``
     - ``pytcl.mathematical_functions.statistics.distributions.Wishart``
   * - ``wrapRange``
     - ``pytcl.core.array_utils.wrap_to_range`` (``mirrorWrap=false`` only.
       Agrees except for a value just below ``low``, where MATLAB returns
       ``high`` and pytcl ``low``, and a value one ulp above ``high`` for
       ``[0, 2*pi)``, where MATLAB's ``mod`` snaps to 0 and pytcl keeps the
       exact remainder)

Navigation
^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``directGeodeticProb``
     - ``pytcl.navigation.geodesy.direct_geodetic``
   * - ``directRhumbProblem``
     - ``pytcl.navigation.rhumb.direct_rhumb``
   * - ``directRhumbSpherProblem``
     - ``pytcl.navigation.rhumb.direct_rhumb_spherical``
   * - ``greatCircleAzimuth``
     - ``pytcl.navigation.great_circle.great_circle_inverse``
   * - ``greatCircleDistance``
     - ``pytcl.navigation.great_circle.great_circle_distance``
   * - ``greatCircleIntersect``
     - ``pytcl.navigation.great_circle.great_circle_intersect``
   * - ``indirectGeodeticProb``
     - ``pytcl.navigation.geodesy.inverse_geodetic``
   * - ``indirectRhumbProblem``
     - ``pytcl.navigation.rhumb.indirect_rhumb``
   * - ``indirectRhumbSpherProblem``
     - ``pytcl.navigation.rhumb.indirect_rhumb_spherical``
   * - ``rhumbIntersect``
     - ``pytcl.navigation.rhumb.rhumb_intersect``

Performance Evaluation
^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``calcMOSPAError``
     - ``pytcl.performance_evaluation.mospa.calc_mospa_error``
   * - ``calcNEES``
     - ``pytcl.performance_evaluation.estimation_metrics.nees`` (one sample,
       unnormalized). ``calcNEES = mean(nees over samples) / x_dim`` per run
       (agreement 1.5e-15 relative for constant, per-sample and per-run
       covariances), and
       MATLAB uses ``pinv``; pytcl uses ``inv`` and raises
       ``LinAlgError`` on a singular covariance, because a singular
       covariance has no NEES and a finite pseudo-inverse value hides it.
   * - ``calcRMSE``
     - ``pytcl.performance_evaluation.estimation_metrics.rmse`` (``axis=None``
       on a ``(samples, x_dim)`` array; MATLAB sums the mean squared error
       over the state dimension, so ``calcRMSE = rmse * sqrt(x_dim)``, agreeing
       to 2.2e-16 relative; MATLAB takes ``(x_dim, samples)`` or
       ``(x_dim, runs, samples)``)
   * - ``MMOSPA2Tar2D``
     - ``pytcl.performance_evaluation.mospa.mmospa2tar_2d``

Scheduling
^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``partitionIntervals``
     - ``pytcl.scheduling.partition_intervals``
   * - ``scheduleIntervals``
     - ``pytcl.scheduling.schedule_intervals``
   * - ``scheduleMinLatenessDense``
     - ``pytcl.scheduling.schedule_min_lateness_dense``
   * - ``scheduleWeightedIntervals``
     - ``pytcl.scheduling.schedule_weighted_intervals``

Static Estimation
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``computePolyMeasFIM``
     - ``pytcl.static_estimation.localization.poly_meas_fim``
   * - ``directionOnlyStaticLocEst``
     - ``pytcl.static_estimation.localization.direction_only_static_loc_est``
   * - ``getAdHocCartCov``
     - ``pytcl.static_estimation.localization.ad_hoc_cart_cov``
   * - ``rangeOnlyStaticLocEstNP``
     - ``pytcl.static_estimation.localization.range_only_static_loc_est_np``
   * - ``rangeRate2StaticPos``
     - ``pytcl.static_estimation.localization.range_rate_to_static_pos``
   * - ``rangeRateRatio2StaticPos2D``
     - ``pytcl.static_estimation.localization.range_rate_ratio_to_static_pos_2d``
   * - ``RROnlyStaticVelEst``
     - ``pytcl.static_estimation.localization.rr_only_static_vel_est``
   * - ``TDOA2Cart``
     - ``pytcl.static_estimation.localization.tdoa_to_cart``
   * - ``TDOAOnlyStaticLocEst``
     - ``pytcl.static_estimation.localization.tdoa_only_static_loc_est``

Transponders
^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - MATLAB
     - pytcl
   * - ``NMEAChecksum``
     - ``pytcl.transponders.ais.nmea_checksum`` (equivalent on ASCII sentences
       that start with ``$`` or ``!`` and hold a ``*``: agrees exactly for 13
       captured sentences, including a trailing ``*``, text and markers after
       the checksum, and reserved characters in the body. Both stop at the
       first ``*``; before v2.14 pytcl used the last, see #298. MATLAB returns
       ``[]`` for a sentence without a leading marker, without a ``*``, shorter
       than 3 characters, or behind a TAG block; pytcl computes the checksum in each case, skipping
       a TAG block. Non-ASCII text is XORed by code point where MATLAB XORs
       the UTF-8 bytes)

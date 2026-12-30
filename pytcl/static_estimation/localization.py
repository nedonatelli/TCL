"""
Closed-form static localization estimators.

Ports of the polynomial-free estimators from the MATLAB TCL
``Static_Estimation`` directory: TDOA least-squares emitter localization,
bistatic range-only localization, range-rate-only velocity estimation,
and an ad-hoc Cartesian covariance from radar sensor parameters.

References
----------
.. [1] M. D. Gillette and H. F. Silverman, "A linear closed-form algorithm
   for source localization from time-differences of arrival," IEEE Signal
   Processing Letters, vol. 15, pp. 1-4, 2008.
.. [2] M. Malanowski and K. Kulpa, "Two methods for target localization in
   multistatic passive radar," IEEE Transactions on Aerospace and
   Electronic Systems, vol. 48, no. 1, pp. 572-580, Jan. 2012.
.. [3] D. F. Crouse, "Basic tracking using nonlinear 3D monostatic and
   bistatic measurements," IEEE Aerospace and Electronic Systems
   Magazine, vol. 29, no. 8, Part II, pp. 4-53, Aug. 2014.
"""

import warnings
from collections.abc import Sequence
from typing import NamedTuple, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.coordinate_systems.rotations.rotations import rot_axis_to_vec
from pytcl.core.constants import SPEED_OF_LIGHT
from pytcl.mathematical_functions.polynomials import poly_roots_multi_dim

_EPS = float(np.finfo(np.float64).eps)


def _create_a_and_w(
    ref_rx_loc: NDArray[np.floating],
    non_ref_rx_locs: NDArray[np.floating],
    time_delays: NDArray[np.floating],
    c: float,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """One reference receiver's block of the TDOA linear system."""
    dm0 = time_delays * c
    w = 0.5 * (dm0**2 - np.sum(non_ref_rx_locs**2, axis=0) + np.sum(ref_rx_loc**2))
    num_rx = non_ref_rx_locs.shape[1]
    A = np.zeros((num_rx, 4))
    A[:, :3] = ref_rx_loc[np.newaxis, :] - non_ref_rx_locs.T
    A[:, 3] = dm0
    return A, w


def tdoa_only_static_loc_est(
    time_delays: Union[ArrayLike, Sequence[ArrayLike]],
    ref_rx_locs: ArrayLike,
    non_ref_rx_locs: Union[ArrayLike, Sequence[ArrayLike]],
    c: float = SPEED_OF_LIGHT,
) -> NDArray[np.floating]:
    """
    Closed-form least-squares emitter location from TDOA measurements.

    A minimum of one reference receiver and four TDOA measurements is
    needed for observability in 3D. For minimal (exactly-determined)
    systems use ``tdoa_to_cart`` instead (not yet ported).

    Parameters
    ----------
    time_delays : array_like or sequence of array_like
        With a single reference receiver, an (n,) vector of time
        differences between each receiver and the reference. With
        multiple references, a sequence whose i-th element holds the
        delay vector for the receivers paired with the i-th reference.
        The form (array or sequence of arrays) must match
        ``non_ref_rx_locs``.
    ref_rx_locs : array_like
        (3,) location of the single reference receiver, or (3, num_refs)
        locations of all reference receivers.
    non_ref_rx_locs : array_like or sequence of array_like
        With a single reference, a (3, n) matrix of receiver locations.
        With multiple references, a sequence whose i-th element is the
        (3, n_i) matrix of receivers paired with the i-th reference.
    c : float, optional
        Propagation speed. Default: speed of light.

    Returns
    -------
    source_loc : ndarray
        (3,) emitter location. Exact in an error-free setting; otherwise
        a least-squares solution with respect to a non-standard cost
        function.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.array([27.0, 0.0, -42.0])
    >>> ref = np.array([9.0, 39.0, 100.0])
    >>> rx = np.array([[65.0, 64.0, -128.0, 0.0],
    ...                [10.0, 71.0, 6.0, -20.0],
    ...                [-60.0, 43.0, 12.0, 4.0]])
    >>> c = 341.0
    >>> tdoa = (np.linalg.norm(t[:, None] - rx, axis=0)
    ...         - np.linalg.norm(t - ref)) / c
    >>> np.round(tdoa_only_static_loc_est(tdoa, ref, rx, c), 9) + 0.0
    array([ 27.,   0., -42.])

    Notes
    -----
    Port of ``TDOAOnlyStaticLocEst.m``, implementing the linear
    closed-form algorithm of [1]_.
    """
    ref_arr = np.asarray(ref_rx_locs, dtype=np.float64)

    if isinstance(non_ref_rx_locs, np.ndarray) or (
        not isinstance(non_ref_rx_locs, (list, tuple))
    ):
        non_ref = np.asarray(non_ref_rx_locs, dtype=np.float64)
        delays = np.asarray(time_delays, dtype=np.float64)
        A, w = _create_a_and_w(ref_arr, non_ref, delays, c)
    else:
        num_refs = ref_arr.shape[1]
        blocks = []
        ws = []
        for i in range(num_refs):
            non_ref = np.asarray(non_ref_rx_locs[i], dtype=np.float64)
            delays = np.asarray(time_delays[i], dtype=np.float64)
            a_cur, w_cur = _create_a_and_w(ref_arr[:, i], non_ref, delays, c)
            blocks.append(a_cur)
            ws.append(w_cur)
        total_rx = sum(b.shape[0] for b in blocks)
        A = np.zeros((total_rx, 3 + num_refs))
        w = np.concatenate(ws)
        row = 0
        for i, a_cur in enumerate(blocks):
            n = a_cur.shape[0]
            A[row : row + n, :3] = a_cur[:, :3]
            A[row : row + n, 3 + i] = a_cur[:, 3]
            row += n

    if A.shape[0] < 4:
        raise ValueError(
            "Not enough received signals to solve the problem. A minimum "
            "of four TDOA measurements is required."
        )

    xs = np.linalg.pinv(A) @ w
    return xs[:3]


class RangeOnlyLocEst(NamedTuple):
    """Result of :func:`range_only_static_loc_est_np`.

    Attributes
    ----------
    x_est : ndarray
        (3,) Cartesian location estimate, or (3, 2) holding both
        solutions when only the minimal three measurements are given.
    p_taylor : ndarray or None
        (3, 3, num_sol) Taylor-series covariance(s), present when a
        measurement covariance was supplied.
    p_crlb : ndarray or None
        (3, 3, num_sol) Cramer-Rao lower bound covariance(s), evaluated
        at each returned solution, present when a measurement covariance
        was supplied.
    """

    x_est: NDArray[np.floating]
    p_taylor: Optional[NDArray[np.floating]]
    p_crlb: Optional[NDArray[np.floating]]


def range_only_static_loc_est_np(
    r_bi: ArrayLike,
    z_loc1: ArrayLike,
    z_loc2: ArrayLike,
    method: int = 1,
    r_cov: Optional[ArrayLike] = None,
) -> RangeOnlyLocEst:
    """
    Target location in 3D from bistatic range-only measurements.

    One receiver and multiple transmitters (or vice versa); the sensors
    cannot all be coplanar. With noisy measurements, results degrade as
    the geometry approaches coplanarity.

    Parameters
    ----------
    r_bi : array_like
        (num_meas,) bistatic range measurements, num_meas >= 3.
    z_loc1 : array_like
        (3, num_meas) transmitter locations (with one receiver), or
        receiver locations (with one transmitter).
    z_loc2 : array_like
        (3,) location of the single receiver (or transmitter). It may
        not be collocated with any sensor in ``z_loc1``.
    method : int, optional
        0 for the spherical-interpolation method of [2]_ (requires
        num_meas > 3), 1 (default) for the spherical-intersection
        technique of [2]_.
    r_cov : array_like, optional
        (num_meas, num_meas) measurement covariance. When given, the
        Taylor-series and CRLB covariances are computed. Method 1 only;
        passing it with method 0 raises ``ValueError``.

    Returns
    -------
    result : RangeOnlyLocEst
        Location estimate and, when ``r_cov`` was supplied, the two
        covariance estimates.

    Warns
    -----
    RuntimeWarning
        If the sensors are coplanar: the smallest singular value of the
        sensor offsets from ``z_loc2`` is at or below ``8 * eps * C *
        sqrt(3 * num_meas)``, ``C`` the largest absolute input coordinate.
        That is 4x the rounding the offsets of exactly coplanar sensors can
        carry, so exactly coplanar sensors are caught at any coordinate
        scale, ECEF included. The estimate MATLAB computes is returned, but
        it is not a valid location (see Notes). Nearly coplanar sensors
        above the threshold are accepted without a warning and degrade as
        described below (exact ranges, one transmitter of a 10 km array
        lifted 1e-6 m: 3 km error; lifted 1 m: 3 mm).

    Raises
    ------
    numpy.linalg.LinAlgError
        If the sensors are coplanar and ``r_cov`` is given: the covariance
        of a coordinate the geometry does not identify is undefined.
    ValueError
        If fewer than three measurements are given, ``r_cov`` is given
        with method 0, method 0 is used with three measurements, or
        ``method`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.array([4e3, -2e3, 3e3])
    >>> rx = np.array([100.0, 200.0, -50.0])
    >>> tx = np.array([[0.0, 8e3, -6e3, 2e3, -3e3],
    ...                [0.0, 1e3, 5e3, -7e3, 2e3],
    ...                [0.0, -2e3, 1e3, 4e3, 9e3]])
    >>> r = np.linalg.norm(t[:, None] - tx, axis=0) + np.linalg.norm(t - rx)
    >>> np.round(range_only_static_loc_est_np(r, tx, rx).x_est, 6)
    array([ 4000., -2000.,  3000.])

    Notes
    -----
    Port of ``rangeOnlyStaticLocEstNP.m``. Covariance outputs are only
    defined for method 1, as in the original (it references variables
    that method 0 never creates).

    **Deliberate deviation from MATLAB (both covariance outputs).** The
    original's ``PTaylor`` and ``PCRLB`` are wrong, and this port does not
    reproduce them:

    - ``PTaylor`` is linearized about the wrong point and with the wrong
      inverse. With more than three measurements the original builds
      ``Delta`` from ``xEst1`` even when ``xEst2`` won the residual
      comparison, pairing it with the winning root's ``Rt1``; and it solves
      ``lsqminnorm(Delta, Rt*I - Gamma)``, which is not the derivative of
      the ``SStar``-based estimate it returns. The port uses the returned
      root and the estimator's own derivative,
      ``solve(SStar Delta, SStar (Rt I - Gamma))``. For the five-sensor
      test scene with ``R = 4 I``, MATLAB's diagonal is
      ``[3.54, 4.43, 8.41]``; the corrected one is ``[8.42, 34.9, 69.4]``,
      and a 2000-draw Monte Carlo of the estimate gives
      ``[8.43, 34.9, 67.9]``. The original understated the spread 2.4x to
      8.1x. Against the MATLAB fixture (noisy ranges,
      ``R = diag(9, 25, 4, 1, 16)``) the port's diagonal is 2.27x, 3.90x
      and 7.88x MATLAB's (``[22.1, 67.1, 209]`` against
      ``[9.72, 17.2, 26.5]``).
    - When noise makes Equation 21's discriminant negative, the root term
      is clipped to zero and ``Rt = -(a.b)/(b.b - 1)`` no longer equals
      ``abs(x)``. The port then differentiates ``Rt`` through ``a`` and
      ``b`` directly; the ``abs(x)``-constrained formula above would be
      off by orders of magnitude (diagonal ``[12040, 20746, 59357]``
      against the estimator's true ``[2.66, 1.68, 1.23]`` in one such
      draw at ``R = 4 I``).
    - ``PCRLB`` inverts ``dxdr R^-1 dxdr'``, which uses the estimator
      Jacobian where the measurement Jacobian belongs. The port returns
      ``pinv(J' R^-1 J)`` with ``J`` the analytic Jacobian of the
      bistatic ranges at the returned solution. Against the MATLAB
      fixture, MATLAB's diagonal is 17.1x, 19.6x and 1.1x the bound
      (``[36.8, 37.5, 11.2]`` against ``[2.15, 1.91, 10.1]``). The
      original's minimal (three-measurement) ``PCRLB`` is wrong in the
      same way, though its ``PTaylor`` is right.

    Coplanar sensors are outside the original's domain
    (``rangeOnlyStaticLocEstNP.m`` documents that they "cannot all be
    coplanar" but does not check). Such a geometry determines the target
    only up to its mirror image in the sensors' plane. The pseudo-inverse
    confines MATLAB's estimate to that plane. For a target 3 km above the
    five-sensor ground array of the MATLAB fixture, with exact ranges,
    method 0 returns its projection onto the plane, and method 1's
    ``Rt = abs(x)`` constraint also moves the in-plane coordinates by
    266 m. Both match MATLAB to 9e-13. As a port, this function
    returns that same estimate, with a ``RuntimeWarning`` saying it is not
    a valid location; v2.12 raised ``LinAlgError`` instead. With ``r_cov``
    it raises, because the port's covariances (see above) have no value
    for an unidentified coordinate.
    """
    r_bi = np.asarray(r_bi, dtype=np.float64).ravel()
    z_loc1 = np.asarray(z_loc1, dtype=np.float64)
    z_loc2 = np.asarray(z_loc2, dtype=np.float64).ravel()

    meas_dim = len(r_bi)
    if meas_dim < 3:
        raise ValueError("A minimum of three measurements are required.")
    if r_cov is not None and method != 1:
        raise ValueError("r_cov is supported only for method 1.")

    # Move the receiver to the origin.
    z_tx = z_loc1 - z_loc2[:, np.newaxis]

    S = z_tx.T
    # Each entry of S carries up to 2 eps C of rounding (C the largest input
    # coordinate), so exactly coplanar sensors give a smallest singular value
    # up to 2 eps C sqrt(3 num_meas); the tolerance is 4x that bound.
    coord_scale = max(np.max(np.abs(z_loc1)), np.max(np.abs(z_loc2)))
    rank_tol = 8.0 * _EPS * coord_scale * np.sqrt(3 * meas_dim)
    rank = np.linalg.matrix_rank(S, tol=rank_tol)
    if rank < 3:
        if r_cov is not None:
            raise np.linalg.LinAlgError(
                f"The sensors are coplanar (sensor offsets have rank {rank} < 3): "
                "the target's distance from their plane is not identified, so "
                "its covariance is undefined."
            )
        warnings.warn(
            f"range_only_static_loc_est_np: the sensors are coplanar (sensor "
            f"offsets have rank {rank} < 3), a geometry MATLAB's "
            "rangeOnlyStaticLocEstNP does not support. Coplanar sensors "
            "determine the target only up to its mirror image in their plane. "
            "The returned estimate is MATLAB's pseudo-inverse solution: it "
            "lies in that plane and its in-plane coordinates are biased too, "
            "so it is not a valid target location.",
            RuntimeWarning,
            stacklevel=2,
        )
    s_star = np.linalg.pinv(S)

    # Equation 10 of [2].
    z = 0.5 * (np.sum(S * S, axis=1) - r_bi**2)

    x_est2: Optional[NDArray[np.floating]] = None
    if method == 0:
        if meas_dim == 3:
            raise ValueError("Method 0 does not work with num_meas == 3.")
        T = np.eye(meas_dim) - S @ s_star
        # Equation 16.
        r_t = -(r_bi @ T @ z) / (r_bi @ T @ r_bi)
        x_est = s_star @ (z + r_bi * r_t)
        num_sol = 1
    elif method == 1:
        a = s_star @ z  # Equation 17.
        b = s_star @ r_bi  # Equation 18.

        # Equation 21; the real part adds robustness to noise.
        discriminant = 4.0 * (a @ b) ** 2 - 4.0 * ((b @ b) - 1.0) * (a @ a)
        root_term = np.real(np.sqrt(complex(discriminant)))
        denom = 2.0 * (b @ b - 1.0)
        r_mono1 = (-2.0 * a @ b - root_term) / denom
        r_mono2 = (-2.0 * a @ b + root_term) / denom

        # Equation 19, with the residual norm choosing between the two
        # candidate solutions in the overdetermined case.
        x_est1 = a + b * r_mono1
        diff = x_est1[:, np.newaxis] - z_tx
        d1 = np.linalg.norm(
            r_bi - np.linalg.norm(x_est1) - np.sqrt(np.sum(diff * diff, axis=0))
        )

        x_est2 = a + b * r_mono2
        diff = x_est2[:, np.newaxis] - z_tx
        d2 = np.linalg.norm(
            r_bi - np.linalg.norm(x_est2) - np.sqrt(np.sum(diff * diff, axis=0))
        )

        if meas_dim == 3:
            x_est = np.column_stack((x_est1, x_est2))
            rt1 = r_mono1
            rt2 = r_mono2
            num_sol = 2
        else:
            if d1 < d2:
                x_est = x_est1
                rt1 = r_mono1
            else:
                x_est = x_est2
                rt1 = r_mono2
            num_sol = 1
    else:
        raise ValueError("Unknown method specified.")

    p_taylor: Optional[NDArray[np.floating]] = None
    p_crlb: Optional[NDArray[np.floating]] = None
    if r_cov is not None:
        r_cov_arr = np.asarray(r_cov, dtype=np.float64)
        p_taylor = np.zeros((3, 3, num_sol))
        p_crlb = np.zeros((3, 3, num_sol))

        r_cov_inv = np.linalg.pinv(r_cov_arr)
        gamma = np.diag(r_bi)
        solutions = [(x_est, rt1)] if num_sol == 1 else [(x_est1, rt1), (x_est2, rt2)]
        for k, (x_k, rt_k) in enumerate(solutions):
            norm_x = np.linalg.norm(x_k)
            if discriminant < 0.0:
                # Clipped root: Rt = -(a.b)/(b.b - 1) no longer equals abs(x),
                # so the abs(x) constraint below does not hold; differentiate
                # Rt through a and b instead.
                ab = a @ b
                beta = b @ b - 1.0
                dab = a @ s_star - b @ s_star @ gamma
                dbeta = 2.0 * b @ s_star
                drt = -dab / beta + ab * dbeta / beta**2
                dxdr = s_star @ (np.eye(meas_dim) * rt_k - gamma) + np.outer(b, drt)
            else:
                # Differentiating x = SStar (z + r_bi Rt), Rt = abs(x), gives
                # SStar Delta dx = SStar (Rt I - Gamma) dr. The original's
                # lsqminnorm(Delta, ...) is a different left inverse whenever
                # num_meas > 3 and understates the spread several-fold.
                delta = S - np.outer(r_bi, x_k) / norm_x
                dxdr = np.linalg.solve(
                    s_star @ delta, s_star @ (np.eye(meas_dim) * rt_k - gamma)
                )
            p_taylor[:, :, k] = dxdr @ r_cov_arr @ dxdr.T

            to_tx = x_k[:, np.newaxis] - z_tx
            jac = x_k / norm_x + (to_tx / np.linalg.norm(to_tx, axis=0)).T
            p_crlb[:, :, k] = np.linalg.pinv(jac.T @ r_cov_inv @ jac)

    # Adjust for the receiver not being at the origin.
    if x_est.ndim == 1:
        x_est = x_est + z_loc2
    else:
        x_est = x_est + z_loc2[:, np.newaxis]

    return RangeOnlyLocEst(x_est, p_taylor, p_crlb)


def rr_only_static_vel_est(
    rr: ArrayLike,
    x_tx: Optional[ArrayLike],
    x_rx: ArrayLike,
    z_tar: ArrayLike,
    use_half_range: bool = False,
) -> NDArray[np.floating]:
    """
    Least-squares target velocity from bistatic range-rate measurements.

    Works in 2D and 3D; produces a least-squares estimate when more than
    the minimum number of measurements (2 in 2D, 3 in 3D) is given. Uses
    a non-relativistic model and ignores atmospheric effects.

    Parameters
    ----------
    rr : array_like
        (num_meas,) range rates.
    x_tx : array_like or None
        (2*d, num_meas) stacked transmitter position/velocity states, or
        a single (2*d,) state shared by all measurements. Pass None when
        the target itself is the transmitter (an emitter).
    x_rx : array_like
        (2*d, num_meas) stacked receiver states, or a single (2*d,)
        state shared by all measurements.
    z_tar : array_like
        (d,) Cartesian target position.
    use_half_range : bool, optional
        True if the range rates are one-way (monostatic convention);
        they are doubled internally. Default False.

    Returns
    -------
    v_est : ndarray
        (d,) least-squares Cartesian velocity estimate.

    Examples
    --------
    An emitter (the target is the transmitter) observed by three moving
    receivers; error-free one-way range rates recover its velocity:

    >>> import numpy as np
    >>> z_tar = np.array([1.5, -0.4, 2.2])
    >>> v_tar = np.array([0.3, 1.1, -0.7])
    >>> x_rx = np.array([[0.5, -1.2, 2.0],
    ...                  [1.0, 0.3, -1.5],
    ...                  [-0.6, 1.8, 0.4],
    ...                  [0.1, -0.5, 0.7],
    ...                  [-0.2, 0.4, 0.1],
    ...                  [0.3, 0.2, -0.4]])
    >>> h = z_tar[:, None] - x_rx[:3]
    >>> h = h / np.linalg.norm(h, axis=0)
    >>> rr = np.sum(h * (v_tar[:, None] - x_rx[3:]), axis=0)
    >>> np.round(rr_only_static_vel_est(rr, None, x_rx, z_tar), 9)
    array([ 0.3,  1.1, -0.7])

    Notes
    -----
    Port of ``RROnlyStaticVelEst.m``, implementing Equation 41 in
    Section IV E of [3]_, with the target-is-transmitter case handled
    specially to remove the singularity.
    """
    rr = np.asarray(rr, dtype=np.float64).ravel()
    if use_half_range:
        rr = 2.0 * rr

    num_meas = len(rr)
    x_rx = np.asarray(x_rx, dtype=np.float64)
    if x_rx.ndim == 1:
        x_rx = x_rx[:, np.newaxis]
    if x_rx.shape[1] == 1:
        x_rx = np.tile(x_rx, (1, num_meas))

    z_tar = np.asarray(z_tar, dtype=np.float64).ravel()
    pos_dim = len(z_tar)

    z_rx = x_rx[:pos_dim, :]
    v_rx = x_rx[pos_dim : 2 * pos_dim, :]

    h = z_tar[:, np.newaxis] - z_rx
    h = h / np.linalg.norm(h, axis=0)

    if x_tx is not None:
        x_tx_arr = np.asarray(x_tx, dtype=np.float64)
        if x_tx_arr.ndim == 1:
            x_tx_arr = x_tx_arr[:, np.newaxis]
        if x_tx_arr.shape[1] == 1:
            x_tx_arr = np.tile(x_tx_arr, (1, num_meas))
        z_tx = x_tx_arr[:pos_dim, :]
        v_tx = x_tx_arr[pos_dim : 2 * pos_dim, :]
        hi = z_tar[:, np.newaxis] - z_tx
        hi = hi / np.linalg.norm(hi, axis=0)

        r_dot_b = rr + np.sum(h * v_rx, axis=0) + np.sum(hi * v_tx, axis=0)
        Hv = h.T + hi.T
    else:
        # The target is the transmitter.
        r_dot_b = rr + np.sum(h * v_rx, axis=0)
        Hv = h.T

    return np.linalg.lstsq(Hv, r_dot_b, rcond=None)[0]


def ad_hoc_cart_cov(
    bandwidth: float,
    beamwidth: ArrayLike,
    snr: float,
    x: Optional[ArrayLike] = None,
    dim: Optional[int] = None,
) -> NDArray[np.floating]:
    """
    Ad-hoc Cartesian covariance from radar sensor parameters.

    Builds a 2D or 3D covariance whose principal axes are the range and
    cross-range resolutions at the estimated target location, rotated
    from the x-axis into the target direction.

    Parameters
    ----------
    bandwidth : float
        Radar bandwidth in Hz.
    beamwidth : array_like
        Scalar beamwidth (azimuth and elevation equal), or a length-2
        vector [azimuth, elevation], in radians.
    snr : float
        Signal-to-noise ratio. As in the original, the value enters the
        range-resolution formula directly (the MATLAB documentation
        calls it dB but the code applies no conversion).
    x : array_like, optional
        (2,) or (3,) estimated Cartesian target location.
        Default [1, 0, 0].
    dim : int, optional
        2 for polar (range, azimuth) or 3 for spherical measurements.
        Default: the dimensionality of ``x``.

    Returns
    -------
    V : ndarray
        (dim, dim) covariance matrix.

    Notes
    -----
    Port of ``getAdHocCartCov.m``.

    Examples
    --------
    >>> import numpy as np
    >>> V = ad_hoc_cart_cov(5e6, [np.deg2rad(2), np.deg2rad(10)], 10.0,
    ...                     [1e3, 1e3, 1e3])
    >>> V.shape
    (3, 3)
    >>> bool(np.allclose(V, V.T)) and bool(np.all(np.linalg.eigvalsh(V) > 0))
    True
    """
    if x is None:
        x_arr = np.array([1.0, 0.0, 0.0])
    else:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
    if dim is None:
        dim = len(x_arr)

    beamwidth_arr = np.atleast_1d(np.asarray(beamwidth, dtype=np.float64))
    az_beamwidth = beamwidth_arr[0]
    el_beamwidth = beamwidth_arr[1] if len(beamwidth_arr) == 2 else az_beamwidth

    r = np.linalg.norm(x_arr[:dim])
    range_res = SPEED_OF_LIGHT / (2.0 * bandwidth * np.sqrt(2.0 * snr))
    az_angle_res = 2.0 * r * np.sin(az_beamwidth / 2.0)
    el_angle_res = 2.0 * r * np.sin(el_beamwidth / 2.0)

    R2 = rot_axis_to_vec(x_arr[:dim], "x")
    if dim == 3:
        V = np.diag(
            [
                (range_res / 2.0) ** 2,
                (az_angle_res / 2.0) ** 2,
                (el_angle_res / 2.0) ** 2,
            ]
        )
        theta = np.pi - np.arctan2(R2[2, 1], R2[2, 2])
        c, s = np.cos(theta), np.sin(theta)
        R1 = np.array([[c, -s], [s, c]])
        V[1:3, 1:3] = R1 @ V[1:3, 1:3] @ R1.T
    elif dim == 2:
        V = np.diag([(range_res / 2.0) ** 2, (az_angle_res / 2.0) ** 2])
    else:
        raise ValueError("dim must be 2 or 3")

    return R2 @ V @ R2.T


class PolyStaticEst(NamedTuple):
    """Result of a polynomial-solver-based static estimator.

    Attributes
    ----------
    z_cart : ndarray
        (dim, num_sol) real Cartesian solutions that survived the
        complex and sign filters. Geometric ambiguity generally leaves
        more than one column.
    exit_code : int
        Exit code of :func:`~pytcl.mathematical_functions.polynomials.\
poly_roots_multi_dim` (0 on success).
    """

    z_cart: NDArray[np.floating]
    exit_code: int


def _real_solutions(roots, abs_tol, rel_tol):
    """MATLAB's complex-solution filter: a column is kept when ANY of
    its coordinates is numerically real (a preserved upstream quirk —
    the subsequent sign filter removes most of what slips through)."""
    keep = (
        np.sum(
            (np.abs(roots.imag) < abs_tol)
            | (np.abs(roots.imag) < rel_tol * np.abs(roots.real)),
            axis=0,
        )
        != 0
    )
    return roots[:, keep].real


def tdoa_to_cart(
    tdoa: ArrayLike,
    l_rx1: ArrayLike,
    l_rx2: ArrayLike,
    c: float = SPEED_OF_LIGHT,
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-7,
    max_deg_increases: Optional[int] = None,
    use_motzkin_null: bool = False,
) -> PolyStaticEst:
    """
    Target location from a minimal set of TDOA measurements.

    Exactly 2 measurements in 2D or 3 in 3D — the minimal number for
    observability, unlike the overdetermined least-squares
    :func:`tdoa_only_static_loc_est`. The hyperbolic equations are
    turned into simultaneous multivariate polynomials and solved with
    :func:`~pytcl.mathematical_functions.polynomials.poly_roots_multi_dim`.

    Parameters
    ----------
    tdoa : array_like
        (dim,) time differences of arrival; ``tdoa[i]`` is the arrival
        time at ``l_rx2[:, i]`` minus the arrival time at
        ``l_rx1[:, i]``.
    l_rx1 : array_like
        (dim, dim) reference sensor positions, one column per
        measurement, or a single (dim,) position shared by all
        measurements.
    l_rx2 : array_like
        (dim, dim) non-reference sensor positions.
    c : float, optional
        Propagation speed. Default: speed of light.
    abs_tol, rel_tol : float, optional
        Tolerances used both to decide whether a root is numerically
        real and to discard sign-flipped ghost solutions introduced by
        the squaring. Defaults 1e-9 and 1e-7.
    max_deg_increases : int, optional
        Passed through to the polynomial solver.
    use_motzkin_null : bool, optional
        Passed through to the polynomial solver. Default False.

    Returns
    -------
    result : PolyStaticEst
        Real solutions and the solver exit code. As in the original, if
        the sign filter would discard every candidate, the first one is
        kept anyway.

    Examples
    --------
    >>> import numpy as np
    >>> S1 = np.array([9.0, 39.0, 100.0])
    >>> S2 = np.array([65.0, 10.0, -60.0])
    >>> S3 = np.array([64.0, 71.0, 43.0])
    >>> S4 = np.array([-128.0, 6.0, 12.0])
    >>> t = np.array([27.0, 0.0, -42.0])
    >>> c = 341.0
    >>> d = lambda a, b: np.linalg.norm(t - a) - np.linalg.norm(t - b)
    >>> tdoa = np.array([d(S2, S1), d(S3, S1), d(S3, S4)]) / c
    >>> l_rx1 = np.column_stack([S1, S1, S4])
    >>> l_rx2 = np.column_stack([S2, S3, S3])
    >>> res = tdoa_to_cart(tdoa, l_rx1, l_rx2, c)
    >>> np.round(res.z_cart[:, 0], 6) + 0.0  # +0.0 normalizes signed zeros
    array([ 27.,   0., -42.])

    Notes
    -----
    Port of ``TDOA2Cart.m``, following the polynomial formulation of
    M. P. Williams, "Solving polynomial equations using linear
    algebra," Johns Hopkins Technical Digest, vol. 28, no. 4,
    pp. 354-363, 2010 (with the sign-of-u typo of the paper fixed, as
    in the original).
    """
    tdoa = np.asarray(tdoa, dtype=np.float64).ravel()
    l_rx1 = np.asarray(l_rx1, dtype=np.float64)
    l_rx2 = np.asarray(l_rx2, dtype=np.float64)

    num_dim = l_rx1.shape[0]
    if l_rx1.ndim == 1 or l_rx1.shape[1] == 1:
        l_rx1 = np.tile(l_rx1.reshape(num_dim, 1), (1, num_dim))

    # The equations use the opposite naming, so swap.
    l_rx1, l_rx2 = l_rx2, l_rx1

    u = (l_rx1 + l_rx2) / 2.0
    v = (l_rx1 - l_rx2) / 2.0

    x_polys = []
    if num_dim == 2:
        for k in range(2):
            u1, u2 = u[:, k]
            v1, v2 = v[:, k]
            delta = c * tdoa[k] / 2.0
            xp = np.zeros((3, 3))
            xp[1, 0] = -2.0 * (u1 * v1**2 + u2 * v1 * v2 - u1 * delta**2)
            xp[2, 0] = v1**2 - delta**2
            xp[0, 1] = -2.0 * (u1 * v1 * v2 + u2 * v2**2 - u2 * delta**2)
            xp[1, 1] = 2.0 * v1 * v2
            xp[0, 2] = v2**2 - delta**2
            xp[0, 0] = (
                -(u1**2) * delta**2
                - u2**2 * delta**2
                - v1**2 * delta**2
                - v2**2 * delta**2
                + u1**2 * v1**2
                + 2.0 * u1 * u2 * v1 * v2
                + u2**2 * v2**2
                + delta**4
            )
            x_polys.append(xp)
    elif num_dim == 3:
        for k in range(3):
            u1, u2, u3 = u[:, k]
            v1, v2, v3 = v[:, k]
            delta = c * tdoa[k] / 2.0
            uv = u1 * v1 + u2 * v2 + u3 * v3
            xp = np.zeros((3, 3, 3))
            xp[1, 0, 0] = -2.0 * v1 * uv + 2.0 * u1 * delta**2
            xp[2, 0, 0] = (v1 - delta) * (v1 + delta)
            xp[0, 1, 0] = -2.0 * v2 * uv + 2.0 * u2 * delta**2
            xp[0, 2, 0] = (v2 - delta) * (v2 + delta)
            xp[1, 1, 0] = 2.0 * v1 * v2
            xp[0, 0, 1] = -2.0 * v3 * uv + 2.0 * u3 * delta**2
            xp[1, 0, 1] = 2.0 * v1 * v3
            xp[0, 1, 1] = 2.0 * v2 * v3
            xp[0, 0, 2] = (v3 - delta) * (v3 + delta)
            xp[0, 0, 0] = (
                uv**2
                - (u1**2 + u2**2 + u3**2 + v1**2 + v2**2 + v3**2) * delta**2
                + delta**4
            )
            x_polys.append(xp)
    else:
        raise ValueError("The dimensionality of the locations is invalid.")

    the_roots, exit_code = poly_roots_multi_dim(
        x_polys, max_deg_increases, use_motzkin_null
    )
    z_cart = _real_solutions(the_roots, abs_tol, rel_tol)

    # The squaring makes sign-flipped ghosts; discard solutions whose
    # recomputed TDOA disagrees, judged by the same tolerances so TDOA
    # values near zero do not spuriously fail a sign comparison.
    num_sol = z_cart.shape[1]
    keep = np.ones(num_sol, dtype=bool)
    for s in range(num_sol):
        for k in range(num_dim):
            tdoa_comp = (
                np.linalg.norm(z_cart[:, s] - l_rx1[:, k])
                - np.linalg.norm(z_cart[:, s] - l_rx2[:, k])
            ) / c
            abs_diff = abs(tdoa_comp - tdoa[k])
            if not (abs_diff < abs_tol or abs_diff < rel_tol * abs(tdoa[k])):
                keep[s] = False
                break

    # As in the original: never return an empty set if candidates
    # existed.
    if num_sol > 0 and not keep.any():
        keep[0] = True

    return PolyStaticEst(z_cart[:, keep], exit_code)


def range_rate_to_static_pos(
    rr: ArrayLike,
    s_rx: ArrayLike,
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-7,
    max_deg_increases: Optional[int] = None,
    use_motzkin_null: bool = False,
) -> PolyStaticEst:
    """
    Stationary-emitter location from minimal range-rate measurements.

    Given the minimum number of range rates for observability (2 in
    2D, 3 in 3D) from moving receivers, locate a stationary emitter —
    e.g. drones taking Doppler measurements of a stationary phone with
    a known broadcast frequency. None of the receivers may be
    stationary.

    Parameters
    ----------
    rr : array_like
        (dim,) range-rate measurements.
    s_rx : array_like
        (2*dim, dim) stacked receiver position and velocity per
        measurement; ``s_rx[:, i] = [x, y(, z), xdot, ydot(, zdot)]``.
    abs_tol, rel_tol : float, optional
        Tolerances for the numerically-real and sign-consistency
        filters. Defaults 1e-9 and 1e-7.
    max_deg_increases, use_motzkin_null : optional
        Passed through to the polynomial solver.

    Returns
    -------
    result : PolyStaticEst
        Real solutions (the true emitter plus geometric ambiguities)
        and the solver exit code.

    Examples
    --------
    >>> import numpy as np
    >>> u_true = np.array([1e3, 5e3])
    >>> s = np.array([[500.0, 1100.0], [2500.0, 2500.0]])
    >>> s_dot = np.array([[300.0, 300.0], [0.0, 0.0]])
    >>> rr = np.array(
    ...     [
    ...         -s_dot[:, k] @ (u_true - s[:, k]) / np.linalg.norm(u_true - s[:, k])
    ...         for k in range(2)
    ...     ]
    ... )
    >>> res = range_rate_to_static_pos(rr, np.vstack([s, s_dot]))
    >>> bool(
    ...     np.min(np.linalg.norm(res.z_cart - u_true[:, None], axis=0)) < 1e-3
    ... )
    True

    Notes
    -----
    Port of ``rangeRate2StaticPos.m``, implementing concepts of
    D. F. Crouse, "General multivariate polynomial target localization
    and initial estimation," Journal of Advances in Information
    Fusion, vol. 13, no. 1, pp. 68-91, Jun. 2018. The 3D coefficient
    hypermatrices are scaled by 1e-3 exactly as in the original.
    """
    rr = np.asarray(rr, dtype=np.float64).ravel()
    s_rx = np.asarray(s_rx, dtype=np.float64)

    num_dim = s_rx.shape[0] // 2
    l_list = s_rx[:num_dim, :]
    l_dot_list = s_rx[num_dim:, :]

    poly_mats = []
    if num_dim == 2:
        for k in range(2):
            loc = l_list[:, k]
            l_dot = l_dot_list[:, k]
            r_dot = rr[k]
            l_tilde = 2.0 * (l_dot * (loc @ l_dot) - r_dot**2 * loc)
            c_tilde = r_dot**2 * (loc @ loc) - (loc @ l_dot) ** 2
            cm = np.zeros((3, 3))
            cm[2, 0] = r_dot**2 - l_dot[0] ** 2
            cm[0, 2] = r_dot**2 - l_dot[1] ** 2
            cm[1, 1] = -2.0 * l_dot[0] * l_dot[1]
            cm[1, 0] = l_tilde[0]
            cm[0, 1] = l_tilde[1]
            cm[0, 0] = c_tilde
            poly_mats.append(cm)
    elif num_dim == 3:
        for k in range(3):
            loc = l_list[:, k]
            l_dot = l_dot_list[:, k]
            r_dot = rr[k]
            l_tilde = 2.0 * (l_dot * (loc @ l_dot) - r_dot**2 * loc)
            c_tilde = r_dot**2 * (loc @ loc) - (loc @ l_dot) ** 2
            cm = np.zeros((3, 3, 3))
            cm[2, 0, 0] = r_dot**2 - l_dot[0] ** 2
            cm[0, 2, 0] = r_dot**2 - l_dot[1] ** 2
            cm[0, 0, 2] = r_dot**2 - l_dot[2] ** 2
            cm[1, 1, 0] = -2.0 * l_dot[0] * l_dot[1]
            cm[1, 0, 1] = -2.0 * l_dot[0] * l_dot[2]
            cm[0, 1, 1] = -2.0 * l_dot[1] * l_dot[2]
            cm[1, 0, 0] = l_tilde[0]
            cm[0, 1, 0] = l_tilde[1]
            cm[0, 0, 1] = l_tilde[2]
            cm[0, 0, 0] = c_tilde
            poly_mats.append(cm / 1e3)
    else:
        raise ValueError("Invalid dimensionality")

    the_roots, exit_code = poly_roots_multi_dim(
        poly_mats, max_deg_increases, use_motzkin_null
    )
    z_cart = _real_solutions(the_roots, abs_tol, rel_tol)

    num_sol = z_cart.shape[1]
    keep = np.ones(num_sol, dtype=bool)
    for s in range(num_sol):
        for k in range(num_dim):
            diff = z_cart[:, s] - l_list[:, k]
            rr_comp = -l_dot_list[:, k] @ diff / np.linalg.norm(diff)
            abs_diff = abs(rr_comp - rr[k])
            if not (abs_diff < abs_tol or abs_diff < rel_tol * abs(rr[k])):
                keep[s] = False
                break

    return PolyStaticEst(z_cart[:, keep], exit_code)


def range_rate_ratio_to_static_pos_2d(
    f_rat: ArrayLike,
    s_r_ref: ArrayLike,
    s_rx: ArrayLike,
    c: float = SPEED_OF_LIGHT,
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-7,
    max_deg_increases: Optional[int] = None,
    use_motzkin_null: bool = False,
) -> PolyStaticEst:
    """
    2D emitter location from Doppler frequency ratios alone.

    A stationary emitter of UNKNOWN transmission frequency can be
    localized from moving sensors using only the ratios of the
    frequencies each sensor measures: the unknown frequency cancels in
    the ratio. Three sensors are needed — one reference and two
    others.

    Parameters
    ----------
    f_rat : array_like
        (2,) frequency ratios; the numerator is the reference sensor's
        measured frequency, the denominator the i-th other sensor's.
    s_r_ref : array_like
        (4,) reference sensor state ``[x, y, xdot, ydot]``.
    s_rx : array_like
        (4, 2) states of the two other sensors.
    c : float, optional
        Propagation speed of the signal. Default: speed of light.
    abs_tol, rel_tol : float, optional
        Tolerances for the numerically-real and sign-consistency
        filters. Defaults 1e-9 and 1e-7.
    max_deg_increases, use_motzkin_null : optional
        Passed through to the polynomial solver.

    Returns
    -------
    result : PolyStaticEst
        Real 2D solutions (the emitter plus geometric ambiguities) and
        the solver exit code.

    Examples
    --------
    >>> import numpy as np
    >>> u_true = np.array([1e3, 5e3])
    >>> ref = np.array([1000.0, 3000.0, 150.0, -150.0])
    >>> s = np.array([[500.0, 1100.0], [2500.0, 2500.0]])
    >>> s_dot = np.array([[300.0, 300.0], [0.0, 0.0]])
    >>> c = 299792458.0
    >>> rrate = lambda p, v: -v @ (u_true - p) / np.linalg.norm(u_true - p)
    >>> rr_ref = rrate(ref[:2], ref[2:])
    >>> f_rat = np.array(
    ...     [(1 - rr_ref / c) / (1 - rrate(s[:, k], s_dot[:, k]) / c) for k in (0, 1)]
    ... )
    >>> res = range_rate_ratio_to_static_pos_2d(f_rat, ref, np.vstack([s, s_dot]))
    >>> bool(np.min(np.linalg.norm(res.z_cart - u_true[:, None], axis=0)) < 1e-3)
    True

    Notes
    -----
    Port of ``rangeRateRatio2StaticPos2D.m`` (same reference as
    :func:`range_rate_to_static_pos`). The problem is lifted to five
    variables ``[tx, ty, r1, r2, r3]`` — the target position plus the
    range to each sensor — before solving.
    """
    f_rat = np.asarray(f_rat, dtype=np.float64).ravel()
    s_r_ref = np.asarray(s_r_ref, dtype=np.float64).ravel()
    s_rx = np.asarray(s_rx, dtype=np.float64)

    l_rx1 = s_r_ref[:2]
    l_rx1_dot = s_r_ref[2:4]
    l_rx = s_rx[:2, :]
    l_rx_dot = s_rx[2:4, :]

    # Variables are ordered [tx, ty, r1, r2, r3].
    poly_mats = []

    # The r1 range-definition equation.
    l1x, l1y = l_rx1
    cm = np.zeros((3, 3, 3, 3, 3))
    cm[0, 0, 2, 0, 0] = 1.0
    cm[2, 0, 0, 0, 0] = -1.0
    cm[0, 2, 0, 0, 0] = -1.0
    cm[1, 0, 0, 0, 0] = 2.0 * l1x
    cm[0, 1, 0, 0, 0] = 2.0 * l1y
    cm[0, 0, 0, 0, 0] = -(l1x**2) - l1y**2
    poly_mats.append(cm)

    # The r2 and r3 range-definition equations.
    for cur_r in (2, 3):
        ljx, ljy = l_rx[:, cur_r - 2]
        cm = np.zeros((3, 3, 3, 3, 3))
        if cur_r == 2:
            cm[0, 0, 0, 2, 0] = 1.0
        else:
            cm[0, 0, 0, 0, 2] = 1.0
        cm[2, 0, 0, 0, 0] = -1.0
        cm[0, 2, 0, 0, 0] = -1.0
        cm[1, 0, 0, 0, 0] = 2.0 * ljx
        cm[0, 1, 0, 0, 0] = 2.0 * ljy
        cm[0, 0, 0, 0, 0] = -(ljx**2) - ljy**2
        poly_mats.append(cm)

    # The measurement equations.
    l1x_dot, l1y_dot = l_rx1_dot
    for cur_r in (1, 2):
        lj = l_rx[:, cur_r - 1]
        lj_dot = l_rx_dot[:, cur_r - 1]
        ljx_dot, ljy_dot = lj_dot
        f1j = f_rat[cur_r - 1]

        cm = np.zeros((2, 2, 2, 2, 2))
        cm[0, 0, 1, 0, 0] = -f1j * (lj @ lj_dot)

        rj_coeff = l_rx1 @ l_rx1_dot
        if cur_r == 1:
            cm[0, 0, 0, 1, 0] = rj_coeff
        else:
            cm[0, 0, 0, 0, 1] = rj_coeff

        r1rj_coeff = c * (f1j - 1.0)
        if cur_r == 1:
            cm[0, 0, 1, 1, 0] = r1rj_coeff
        else:
            cm[0, 0, 1, 0, 1] = r1rj_coeff

        cm[1, 0, 1, 0, 0] = f1j * ljx_dot
        cm[0, 1, 1, 0, 0] = f1j * ljy_dot

        if cur_r == 1:
            cm[1, 0, 0, 1, 0] = -l1x_dot
            cm[0, 1, 0, 1, 0] = -l1y_dot
        else:
            cm[1, 0, 0, 0, 1] = -l1x_dot
            cm[0, 1, 0, 0, 1] = -l1y_dot

        poly_mats.append(cm)

    the_roots, exit_code = poly_roots_multi_dim(
        poly_mats, max_deg_increases, use_motzkin_null
    )
    z_cart = _real_solutions(the_roots, abs_tol, rel_tol)
    z_cart = z_cart[:2, :]

    num_sol = z_cart.shape[1]
    keep = np.ones(num_sol, dtype=bool)
    for s in range(num_sol):
        diff = z_cart[:, s] - l_rx1
        rr_ref = -l_rx1_dot @ diff / np.linalg.norm(diff)
        for k in range(2):
            diff = z_cart[:, s] - l_rx[:, k]
            rr_cur = -l_rx_dot[:, k] @ diff / np.linalg.norm(diff)
            f_rat_cur = (1.0 - rr_ref / c) / (1.0 - rr_cur / c)
            abs_diff = abs(f_rat_cur - f_rat[k])
            if not (abs_diff < abs_tol or abs_diff < rel_tol * abs(f_rat[k])):
                keep[s] = False
                break

    return PolyStaticEst(z_cart[:, keep], exit_code)


def poly_meas_fim(
    x: ArrayLike,
    sigma2_list: ArrayLike,
    f_tx: Optional[float],
    meas_types: ArrayLike,
    sensor_idx_lists: ArrayLike,
    sensor_states: ArrayLike,
    c: float = SPEED_OF_LIGHT,
    xi: Optional[ArrayLike] = None,
    w: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Fisher information matrix for polynomial-type localization systems.

    Given simultaneous TDOA, bistatic range, emitter range-rate and/or
    received-frequency measurements corrupted by independent Gaussian
    noise, compute the Fisher information matrix (the inverse CRLB) for
    the location of a stationary target, using cubature integration for
    the expectation.

    Parameters
    ----------
    x : array_like
        (num_dim,) true target location.
    sigma2_list : array_like
        (num_meas,) positive variance of each measurement.
    f_tx : float or None
        True (un-shifted) emitter frequency, required when any
        measurement has type 3; pass None otherwise.
    meas_types : array_like
        (num_meas,) type of each measurement: 0 TDOA, 1 bistatic
        range, 2 emitter range rate, 3 received frequency.
    sensor_idx_lists : array_like
        (2, num_meas) zero-based indices into ``sensor_states``
        selecting the sensors of each measurement. For TDOA, row 0 is
        the reference sensor; for bistatic range the order does not
        matter; types 2 and 3 use only row 0 (set the other entry to
        -1 or 0).
    sensor_states : array_like
        (num_dim, num_sensors) sensor positions, or
        (2*num_dim, num_sensors) stacked positions and velocities
        (velocities are required by types 2 and 3).
    c : float, optional
        Signal propagation speed. Default: speed of light.
    xi, w : array_like, optional
        Cubature points (num_points, num_meas) and weights for a unit
        Gaussian, in pytcl's row convention. Default: the fifth-order
        points for num_meas dimensions.

    Returns
    -------
    fim : ndarray
        (num_dim, num_dim) Fisher information matrix, or
        (num_dim+1, num_dim+1) when frequency measurements are present
        (the last row/column concerns the estimate of ``f_tx``).

    Examples
    --------
    Two TDOA pairs and one bistatic range around a 3D target: the FIM
    is symmetric positive definite, so the position is observable.

    >>> import numpy as np
    >>> x = np.array([1e3, 2e3, 3e3])
    >>> sensors = np.array([[0.0, 8e3, -6e3, 2e3],
    ...                     [0.0, 1e3, 5e3, -7e3],
    ...                     [0.0, -2e3, 1e3, 4e3]])
    >>> idx = np.array([[0, 0, 2], [1, 2, 3]])
    >>> fim = poly_meas_fim(x, [1e-14, 1e-14, 100.0], None,
    ...                     [0, 0, 1], idx, sensors)
    >>> bool(np.all(np.linalg.eigvalsh(fim) > 0))
    True

    Notes
    -----
    Port of ``computePolyMeasFIM.m``, implementing the FIM equations of
    D. F. Crouse, "General multivariate polynomial target localization
    and initial estimation," Journal of Advances in Information Fusion,
    vol. 13, no. 1, pp. 68-91, Jun. 2018. Unlike the MATLAB original,
    sensor indices are zero-based and the cubature points use pytcl's
    (num_points, n) row convention.
    """
    from pytcl.mathematical_functions.numerical_integration.cubature_points import (
        fifth_order_cubature_points,
        transform_cubature_points,
    )

    x = np.asarray(x, dtype=np.float64).ravel()
    sigma2_list = np.asarray(sigma2_list, dtype=np.float64).ravel()
    meas_types = np.asarray(meas_types, dtype=np.int64).ravel()
    sensor_idx = np.asarray(sensor_idx_lists, dtype=np.int64)
    sensor_states = np.asarray(sensor_states, dtype=np.float64)

    num_dim = len(x)
    num_meas = len(meas_types)
    has_f_tx = bool(np.any(meas_types == 3))
    if has_f_tx and f_tx is None:
        raise ValueError("f_tx is required with frequency measurements.")

    if xi is None:
        xi_arr, w_arr = fifth_order_cubature_points(num_meas)
    else:
        xi_arr = np.asarray(xi, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64).ravel()

    # Noise-free measurement values.
    meas_true = np.zeros(num_meas)
    for k in range(num_meas):
        l1 = sensor_states[:num_dim, sensor_idx[0, k]]
        if meas_types[k] == 0:
            l2 = sensor_states[:num_dim, sensor_idx[1, k]]
            meas_true[k] = (np.linalg.norm(x - l1) - np.linalg.norm(x - l2)) / c
        elif meas_types[k] == 1:
            l2 = sensor_states[:num_dim, sensor_idx[1, k]]
            meas_true[k] = np.linalg.norm(x - l1) + np.linalg.norm(x - l2)
        elif meas_types[k] == 2:
            l1_dot = sensor_states[num_dim : 2 * num_dim, sensor_idx[0, k]]
            meas_true[k] = -(x - l1) @ l1_dot / np.linalg.norm(x - l1)
        elif meas_types[k] == 3:
            l1_dot = sensor_states[num_dim : 2 * num_dim, sensor_idx[0, k]]
            rr = -(x - l1) @ l1_dot / np.linalg.norm(x - l1)
            meas_true[k] = (1.0 - rr / c) * f_tx
        else:
            raise ValueError("Unknown measurement type specified")

    xi_arr, _ = transform_cubature_points(
        xi_arr, w_arr, meas_true, np.diag(np.sqrt(sigma2_list))
    )

    size = num_dim + (1 if has_f_tx else 0)
    fim = np.zeros((size, size))
    for cub in range(len(w_arr)):
        grad = np.zeros(size)
        for k in range(num_meas):
            l1 = sensor_states[:num_dim, sensor_idx[0, k]]
            s2 = sigma2_list[k]
            z = xi_arr[cub, k]
            if meas_types[k] == 0:
                l2 = sensor_states[:num_dim, sensor_idx[1, k]]
                n1 = np.linalg.norm(x - l1)
                n2 = np.linalg.norm(x - l2)
                grad[:num_dim] -= (
                    (1.0 / (c * s2))
                    * (z - (n1 - n2) / c)
                    * ((l1 - x) / n1 - (l2 - x) / n2)
                )
            elif meas_types[k] == 1:
                l2 = sensor_states[:num_dim, sensor_idx[1, k]]
                n1 = np.linalg.norm(x - l1)
                n2 = np.linalg.norm(x - l2)
                grad[:num_dim] -= (
                    (1.0 / s2) * (z - (n1 + n2)) * ((l1 - x) / n1 + (l2 - x) / n2)
                )
            elif meas_types[k] == 2:
                l1_dot = sensor_states[num_dim : 2 * num_dim, sensor_idx[0, k]]
                n1 = np.linalg.norm(x - l1)
                grad[:num_dim] += (
                    (1.0 / s2)
                    * (z + (x - l1) @ l1_dot / n1)
                    * (l1_dot / n1 + (x - l1) @ l1_dot / n1**3 * (l1 - x))
                )
            else:
                l1_dot = sensor_states[num_dim : 2 * num_dim, sensor_idx[0, k]]
                n1 = np.linalg.norm(x - l1)
                f_diff = z - (1.0 + (x - l1) @ l1_dot / (c * n1)) * f_tx
                grad[:num_dim] += (
                    f_tx
                    / (c * s2)
                    * f_diff
                    * (l1_dot / n1 + (x - l1) @ l1_dot / n1**3 * (l1 - x))
                )
                grad[-1] += (1.0 / s2) * f_diff * (1.0 + (x - l1) @ l1_dot / (c * n1))
        fim += w_arr[cub] * np.outer(grad, grad)
    return fim


class DirectionOnlyLocEst(NamedTuple):
    """Result of :func:`direction_only_static_loc_est`.

    Attributes
    ----------
    t : ndarray
        (num_dim,) estimated target location.
    exit_code : int
        0 on success; for algorithms 1 and 3, nonzero echoes a
        non-convergence status from the quasi-Newton refinement.
    """

    t: NDArray[np.floating]
    exit_code: int


def _suboptimal_ls_triangulation(u, l_rx, w, use_const_alg):
    """Suboptimal least-squares triangulation over t and all ranges.

    Minimizes sum_i (t - l_i - r_i u_i)' W_i (t - l_i - r_i u_i) over t
    and r; the constrained variant enforces r >= 0. Port of the
    ``suboptimalLSTriangulation`` subfunction; the constrained branch
    substitutes a bounds-constrained scipy minimization for the
    original's ``convexQuadProg`` dual active-set solver (identical
    convex objective and constraint set, so the same minimum).
    """
    n = u.shape[1]
    num_dim = u.shape[0]

    if w is None and not use_const_alg:
        # The unweighted closed form.
        A = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(n):
            A[i, i] = 1.0 - 1.0 / n
            for j in range(i + 1, n):
                A[i, j] = -(1.0 / n) * (u[:, i] @ u[:, j])
                A[j, i] = A[i, j]
            b[i] = (1.0 / n) * np.sum(l_rx * u[:, i : i + 1]) - l_rx[:, i] @ u[:, i]
        r = np.linalg.solve(A, b)
        return (1.0 / n) * np.sum(l_rx + r * u, axis=1), 0

    if w is None:
        w = np.tile(np.eye(num_dim)[:, :, np.newaxis], (1, 1, n))

    if not use_const_alg:
        # The weighted closed form.
        A = np.zeros((n, n))
        b = np.zeros(n)
        w_sum_inv = np.linalg.inv(np.sum(w, axis=2))
        wl_sum = sum(w[:, :, i] @ l_rx[:, i] for i in range(n))
        for i in range(n):
            wi_u = w[:, :, i] @ u[:, i]
            A[i, i] = u[:, i] @ wi_u - wi_u @ w_sum_inv @ wi_u
            for j in range(i + 1, n):
                A[i, j] = -wi_u @ w_sum_inv @ (w[:, :, j] @ u[:, j])
                A[j, i] = A[i, j]
            b[i] = wi_u @ w_sum_inv @ wl_sum - u[:, i] @ (w[:, :, i] @ l_rx[:, i])
        r = np.linalg.solve(A, b)
        t = np.zeros(num_dim)
        for i in range(n):
            t = t + w[:, :, i] @ (l_rx[:, i] + r[i] * u[:, i])
        return np.linalg.inv(np.sum(w, axis=2)) @ t, 0

    from scipy.optimize import minimize

    # The quadratic program over z = [t; r] with r >= 0.
    size = num_dim + n
    Q = np.zeros((size, size))
    c_vec = np.zeros(size)
    Q[:num_dim, :num_dim] = np.sum(w, axis=2)
    wl_sum = sum(w[:, :, i] @ l_rx[:, i] for i in range(n))
    c_vec[:num_dim] = -wl_sum
    for i in range(n):
        wi_u = w[:, :, i] @ u[:, i]
        Q[:num_dim, num_dim + i] = -wi_u
        Q[num_dim + i, :num_dim] = -wi_u
        Q[num_dim + i, num_dim + i] = u[:, i] @ wi_u
        c_vec[num_dim + i] = l_rx[:, i] @ wi_u

    t0, _ = _suboptimal_ls_triangulation(u, l_rx, w, False)
    r0 = np.maximum(np.linalg.norm(t0[:, np.newaxis] - l_rx, axis=0), 0.0)
    z0 = np.concatenate([t0, r0])
    res = minimize(
        lambda z: 0.5 * z @ Q @ z + c_vec @ z,
        z0,
        jac=lambda z: Q @ z + c_vec,
        bounds=[(None, None)] * num_dim + [(0.0, None)] * n,
        method="L-BFGS-B",
    )
    return res.x[:num_dim], 0 if res.success else 1


def _triangulate_known_r(r, u, l_rx, r_inv):
    """Explicit solution given target-to-sensor distances.

    Port of ``triangulateKnownR`` with its upstream bug fixed: the
    original overwrites the caller's RInv with ``eye(3)`` inside its
    accumulation loop (``RInv(:,:,i)=eye(3);``), silently discarding
    the documented weighting and crashing every 2D call. Here the
    provided weights are honored.
    """
    num_dim = u.shape[0]
    num_meas = u.shape[1]
    t = np.zeros(num_dim)
    r_inv_sum = np.zeros((num_dim, num_dim))
    for i in range(num_meas):
        r_inv_sum += (1.0 / r[i] ** 2) * r_inv[:, :, i]
        t = t + (1.0 / r[i]) * r_inv[:, :, i] @ ((1.0 / r[i]) * l_rx[:, i] + u[:, i])
    return np.linalg.solve(r_inv_sum, t)


def _direction_cost(t, u, l_rx, r_inv):
    """ML cost and analytic gradient (the ``costFunc`` subfunction)."""
    num_dim = u.shape[0]
    num_meas = u.shape[1]
    val = 0.0
    grad = np.zeros(num_dim)
    for i in range(num_meas):
        tl = t - l_rx[:, i]
        mag = np.linalg.norm(tl)
        diff = tl / mag - u[:, i]
        val += diff @ r_inv[:, :, i] @ diff
        if num_dim == 2:
            A = np.array([[tl[1] ** 2, -tl[0] * tl[1]], [-tl[0] * tl[1], tl[0] ** 2]])
        else:
            A = np.array(
                [
                    [tl[1] ** 2 + tl[2] ** 2, -tl[0] * tl[1], -tl[0] * tl[2]],
                    [-tl[0] * tl[1], tl[0] ** 2 + tl[2] ** 2, -tl[1] * tl[2]],
                    [-tl[0] * tl[2], -tl[1] * tl[2], tl[0] ** 2 + tl[1] ** 2],
                ]
            )
        grad += (1.0 / mag**4) * A @ r_inv[:, :, i] @ tl - (1.0 / mag**3) * A @ r_inv[
            :, :, i
        ] @ u[:, i]
    return val, 2.0 * grad


def direction_only_static_loc_est(
    u: ArrayLike,
    l_rx: ArrayLike,
    algorithm: int = 0,
    w: Optional[ArrayLike] = None,
    use_const_alg: bool = False,
    r: Optional[ArrayLike] = None,
    r_inv: Optional[ArrayLike] = None,
    num_iter: int = 1,
    t_init: Optional[ArrayLike] = None,
) -> DirectionOnlyLocEst:
    """
    Target location from simultaneous direction (bearings) estimates.

    Given unit direction vectors from at least two sensors toward a
    target, estimate the target's Cartesian location in 2D or 3D.

    Parameters
    ----------
    u : array_like
        (num_dim, num_meas) unit direction vectors, in the global
        frame, from each sensor to the target; num_meas >= 2.
    l_rx : array_like
        (num_dim, num_meas) sensor locations.
    algorithm : int, optional
        - 0 (default): suboptimal least-squares triangulation followed
          by ``num_iter`` iterations of the explicit known-range
          solution.
        - 1: the triangulation followed by quasi-Newton maximization
          of the likelihood.
        - 2: the explicit solution for known ranges ``r``.
        - 3: quasi-Newton maximization from ``t_init``.
    w : array_like, optional
        (num_dim, num_dim, num_meas) weights for the suboptimal
        triangulation (algorithms 0, 1). Default: identity.
    use_const_alg : bool, optional
        Enforce nonnegative ranges in the triangulation via a
        constrained solve (algorithms 0, 1). Default False.
    r : array_like, optional
        (num_meas,) known target-to-sensor ranges (algorithm 2).
    r_inv : array_like, optional
        (num_dim, num_dim, num_meas) inverse measurement covariances
        for the refinement stages. Default: identity. (The MATLAB
        original defaults these to all-ones matrices for algorithms 0
        and 1 — an apparent slip; identity is used here uniformly.)
    num_iter : int, optional
        Refinement iterations for algorithms 0 and 2. Default 1.
    t_init : array_like, optional
        (num_dim,) initial estimate (algorithm 3).

    Returns
    -------
    result : DirectionOnlyLocEst
        The location estimate and an exit code.

    Examples
    --------
    Three bearings-only sensors around a 2D target; the noise-free
    directions recover it.

    >>> import numpy as np
    >>> t_true = np.array([500.0, 800.0])
    >>> l_rx = np.array([[0.0, 1000.0, -200.0], [0.0, 100.0, 900.0]])
    >>> u = t_true[:, None] - l_rx
    >>> u = u / np.linalg.norm(u, axis=0)
    >>> res = direction_only_static_loc_est(u, l_rx)
    >>> np.round(res.t, 6)
    array([500., 800.])

    Notes
    -----
    Port of ``directionOnlyStaticLocEst.m``, implementing the
    algorithms of D. F. Crouse, "Bearings-only localization using
    direction cosines," Proc. 19th International Conference on
    Information Fusion, Jul. 2016. Documented deviations from the
    original, which contains several outright defects on these paths:

    - ``triangulateKnownR`` honors ``r_inv`` (the original overwrites
      it with ``eye(3)``, discarding the weighting and crashing in 2D).
    - Algorithm 2's refinement recomputes the ranges from the current
      estimate ``t`` (the original recomputes them from ``r`` itself, a
      typo that makes its iterations meaningless).
    - The quasi-Newton stages use SciPy's BFGS with the original's
      analytic gradient instead of a port of ``quasiNetwonBFGS`` (same
      optimum; different line-search internals).
    - The MATLAB params structs are flattened into keyword arguments.
    """
    from scipy.optimize import minimize

    u = np.asarray(u, dtype=np.float64)
    l_rx = np.asarray(l_rx, dtype=np.float64)
    num_dim, num_meas = u.shape

    if r_inv is None:
        r_inv_arr = np.tile(np.eye(num_dim)[:, :, np.newaxis], (1, 1, num_meas))
    else:
        r_inv_arr = np.asarray(r_inv, dtype=np.float64)

    w_arr = None if w is None else np.asarray(w, dtype=np.float64)

    if algorithm in (0, 1):
        t, code = _suboptimal_ls_triangulation(u, l_rx, w_arr, use_const_alg)
        if code != 0:
            return DirectionOnlyLocEst(t, code)
        if algorithm == 0:
            for _ in range(num_iter):
                ranges = np.linalg.norm(t[:, np.newaxis] - l_rx, axis=0)
                t = _triangulate_known_r(ranges, u, l_rx, r_inv_arr)
            return DirectionOnlyLocEst(t, 0)
        res = minimize(
            lambda tt: _direction_cost(tt, u, l_rx, r_inv_arr),
            t,
            jac=True,
            method="BFGS",
            options={"gtol": 1e-12},
        )
        return DirectionOnlyLocEst(res.x, 0)
    if algorithm == 2:
        if r is None:
            raise ValueError("Algorithm 2 requires the ranges r.")
        ranges = np.asarray(r, dtype=np.float64).ravel()
        t = _triangulate_known_r(ranges, u, l_rx, r_inv_arr)
        for _ in range(max(0, num_iter - 1)):
            ranges = np.linalg.norm(t[:, np.newaxis] - l_rx, axis=0)
            t = _triangulate_known_r(ranges, u, l_rx, r_inv_arr)
        return DirectionOnlyLocEst(t, 0)
    if algorithm == 3:
        if t_init is None:
            raise ValueError("Algorithm 3 requires t_init.")
        res = minimize(
            lambda tt: _direction_cost(tt, u, l_rx, r_inv_arr),
            np.asarray(t_init, dtype=np.float64).ravel(),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-12},
        )
        return DirectionOnlyLocEst(res.x, 0)
    raise ValueError("Unknown algorithm specified")


__all__ = [
    "DirectionOnlyLocEst",
    "PolyStaticEst",
    "RangeOnlyLocEst",
    "ad_hoc_cart_cov",
    "direction_only_static_loc_est",
    "poly_meas_fim",
    "range_only_static_loc_est_np",
    "range_rate_ratio_to_static_pos_2d",
    "range_rate_to_static_pos",
    "rr_only_static_vel_est",
    "tdoa_only_static_loc_est",
    "tdoa_to_cart",
]

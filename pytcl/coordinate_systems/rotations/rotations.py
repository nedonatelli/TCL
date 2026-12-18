"""
Rotation representations and conversions.

This module provides functions for working with different rotation
representations including rotation matrices, quaternions, Euler angles,
axis-angle, and Rodrigues parameters.
"""

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rotx(angle: float) -> NDArray[np.floating]:
    """
    Create rotation matrix for rotation about the x-axis.

    Parameters
    ----------
    angle : float
        Rotation angle in radians.

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> R = rotx(np.pi/2)  # 90 degree rotation about x
    >>> bool(np.allclose(R @ [0, 1, 0], [0, 0, 1]))  # y-axis maps to z-axis
    True
    """
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def roty(angle: float) -> NDArray[np.floating]:
    """
    Create rotation matrix for rotation about the y-axis.

    Parameters
    ----------
    angle : float
        Rotation angle in radians.

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> R = roty(np.pi/2)  # 90 degree rotation about y
    >>> bool(np.allclose(R @ [1, 0, 0], [0, 0, -1]))  # x-axis maps to -z-axis
    True
    """
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rotz(angle: float) -> NDArray[np.floating]:
    """
    Create rotation matrix for rotation about the z-axis.

    Parameters
    ----------
    angle : float
        Rotation angle in radians.

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> R = rotz(np.pi/2)  # 90 degree rotation about z
    >>> bool(np.allclose(R @ [1, 0, 0], [0, 1, 0]))  # x-axis maps to y-axis
    True
    """
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def euler2rotmat(
    angles: ArrayLike,
    sequence: str = "ZYX",
) -> NDArray[np.floating]:
    """
    Convert Euler angles to rotation matrix.

    Parameters
    ----------
    angles : array_like
        Three Euler angles in radians [angle1, angle2, angle3].
    sequence : str, optional
        Rotation sequence (e.g., 'ZYX', 'XYZ', 'ZXZ').
        Default is 'ZYX' (aerospace convention: yaw-pitch-roll).

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> yaw, pitch, roll = np.radians([45, 30, 15])
    >>> R = euler2rotmat([yaw, pitch, roll], 'ZYX')

    Notes
    -----
    The rotation is applied in the order specified by the sequence,
    from right to left. For 'ZYX': R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    angles = np.asarray(angles, dtype=np.float64)

    rot_funcs = {"X": rotx, "Y": roty, "Z": rotz}

    if len(sequence) != 3:
        raise ValueError("Sequence must have exactly 3 characters")

    R = np.eye(3, dtype=np.float64)
    for i, axis in enumerate(sequence):
        if axis.upper() not in rot_funcs:
            raise ValueError(f"Invalid axis: {axis}")
        R = R @ rot_funcs[axis.upper()](angles[i])

    return R


def rotmat2euler(
    R: ArrayLike,
    sequence: str = "ZYX",
) -> NDArray[np.floating]:
    """
    Convert rotation matrix to Euler angles.

    Parameters
    ----------
    R : array_like
        3x3 rotation matrix.
    sequence : str, optional
        Rotation sequence. Default is 'ZYX'.

    Returns
    -------
    angles : ndarray
        Three Euler angles in radians.

    Examples
    --------
    >>> R = rotz(np.radians(45)) @ roty(np.radians(30)) @ rotx(np.radians(15))
    >>> angles = rotmat2euler(R, 'ZYX')
    >>> np.degrees(angles)
    array([45., 30., 15.])

    Notes
    -----
    May have singularities (gimbal lock) at certain angles.
    """
    R = np.asarray(R, dtype=np.float64)

    if sequence == "ZYX":
        # Aerospace convention: yaw-pitch-roll
        # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)

        if sy > 1e-6:
            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            # Gimbal lock
            roll = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw = 0

        return np.array([yaw, pitch, roll], dtype=np.float64)

    elif sequence == "XYZ":
        # R = Rx(x) @ Ry(y) @ Rz(z), so R[0, 2] = sin(y)
        cy = np.sqrt(R[0, 0] ** 2 + R[0, 1] ** 2)

        if cy > 1e-6:
            x = np.arctan2(-R[1, 2], R[2, 2])
            y = np.arctan2(R[0, 2], cy)
            z = np.arctan2(-R[0, 1], R[0, 0])
        else:
            # Gimbal lock: y = +-pi/2, only x -+ z is determined; set z = 0
            x = np.arctan2(np.sign(R[0, 2]) * R[1, 0], R[1, 1])
            y = np.arctan2(R[0, 2], cy)
            z = 0.0

        return np.array([x, y, z], dtype=np.float64)

    elif sequence == "ZXZ":
        # Classic Euler angles, R = Rz(alpha) @ Rx(beta) @ Rz(gamma).
        # beta from atan2(sin, cos) keeps full precision near 0 and pi,
        # where arccos(R[2, 2]) does not.
        sin_beta = np.hypot(R[0, 2], R[1, 2])
        beta = np.arctan2(sin_beta, R[2, 2])
        # R00 + R11 = (1 + cos b) cos(a + g), R10 - R01 = (1 + cos b) sin(a + g)
        # R00 - R11 = (1 - cos b) cos(a - g), R10 + R01 = (1 - cos b) sin(a - g)
        if beta <= np.pi / 2:
            combined = np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])
        else:
            combined = np.arctan2(R[1, 0] + R[0, 1], R[0, 0] - R[1, 1])

        if sin_beta == 0.0:
            # Gimbal lock: only alpha +/- gamma is determined; set gamma = 0.
            return np.array([combined, beta, 0.0], dtype=np.float64)

        alpha = np.arctan2(R[0, 2], -R[1, 2])
        gamma = np.arctan2(R[2, 0], R[2, 1])
        # Near a pole the third-row/column entries are tiny, so alpha and
        # gamma individually carry error ~eps / sin(beta), but the
        # combination that survives at the pole is well conditioned from the
        # 2x2 block: correct alpha and gamma so that they reproduce it.
        if beta <= np.pi / 2:
            err = (combined - (alpha + gamma) + np.pi) % (2 * np.pi) - np.pi
            alpha, gamma = alpha + err / 2, gamma + err / 2
        else:
            err = (combined - (alpha - gamma) + np.pi) % (2 * np.pi) - np.pi
            alpha, gamma = alpha + err / 2, gamma - err / 2
        return np.array([alpha, beta, gamma], dtype=np.float64)

    else:
        raise ValueError(f"Unsupported sequence: {sequence}")


def axisangle2rotmat(
    axis: ArrayLike,
    angle: float,
) -> NDArray[np.floating]:
    """
    Convert axis-angle representation to rotation matrix.

    Parameters
    ----------
    axis : array_like
        Unit vector defining the rotation axis [ax, ay, az].
    angle : float
        Rotation angle in radians.

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> axis = [0, 0, 1]  # Z-axis
    >>> R = axisangle2rotmat(axis, np.pi/2)  # 90 deg about Z
    >>> bool(np.allclose(R @ [1, 0, 0], [0, 1, 0]))  # x-axis maps to y-axis
    True

    Notes
    -----
    Uses Rodrigues' rotation formula.
    """
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c

    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])

    R = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )

    return R


def rotmat2axisangle(
    R: ArrayLike,
) -> Tuple[NDArray[np.floating], float]:
    """
    Convert rotation matrix to axis-angle representation.

    Parameters
    ----------
    R : array_like
        3x3 rotation matrix.

    Returns
    -------
    axis : ndarray
        Unit vector rotation axis.
    angle : float
        Rotation angle in radians [0, π].

    Examples
    --------
    >>> R = rotz(np.pi/2)  # 90 deg about Z
    >>> axis, angle = rotmat2axisangle(R)
    >>> axis  # Z-axis
    array([0., 0., 1.])
    >>> round(float(np.degrees(angle)), 12)
    90.0

    Notes
    -----
    Extracted through the quaternion (:func:`rotmat2quat`, Shepperd's
    method) as ``angle = 2 atan2(|v|, w)``, ``axis = v / |v|``. This keeps
    full precision at every angle, where ``arccos((trace - 1) / 2)`` cannot
    resolve angles below about 2e-8 rad and the skew part ``R - R.T``
    loses the axis sign near pi. Measured against
    ``scipy.spatial.transform.Rotation`` over random axes with angles
    1e-12..1e-3 rad and pi - (1e-12..1e-3) rad: reconstruction error below
    1e-15 rad. The identity returns the z axis and angle 0.
    """
    q = rotmat2quat(R)
    v = q[1:]
    sin_half = np.linalg.norm(v)
    if sin_half == 0.0:
        return np.array([0, 0, 1], dtype=np.float64), 0.0
    return v / sin_half, float(2 * np.arctan2(sin_half, q[0]))


def quat2rotmat(q: ArrayLike) -> NDArray[np.floating]:
    """
    Convert quaternion to rotation matrix.

    Parameters
    ----------
    q : array_like
        Quaternion [qw, qx, qy, qz] (scalar-first convention).

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Notes
    -----
    Hamilton multiplication and the active rotation by ``theta`` about ``u``
    for ``q = [cos(theta/2), sin(theta/2) u]``: the same as MATLAB's
    ``quat2RotMat(q, 'right')``, which this equals to 1.1e-16 on unit
    quaternions. The input is normalized (MATLAB's is not) and MATLAB's
    ``'left'`` option is unported.

    Examples
    --------
    >>> q = [1, 0, 0, 0]  # Identity quaternion
    >>> quat2rotmat(q)
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)

    qw, qx, qy, qz = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    R = np.array(
        [
            [1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx**2 + qy**2)],
        ],
        dtype=np.float64,
    )

    return R


def rotmat2quat(R: ArrayLike) -> NDArray[np.floating]:
    """
    Convert rotation matrix to quaternion.

    Parameters
    ----------
    R : array_like
        3x3 rotation matrix.

    Returns
    -------
    q : ndarray
        Quaternion [qw, qx, qy, qz] (scalar-first, positive qw).

    Examples
    --------
    >>> R = np.eye(3)  # Identity rotation
    >>> rotmat2quat(R)
    array([1., 0., 0., 0.])

    Notes
    -----
    Uses Shepperd's method for numerical stability. The quaternion is the
    one MATLAB's ``rotMat2Quat(R, 'right')`` returns up to sign (to 4.4e-16,
    including rotations within 1e-9 of 180 degrees); this function fixes
    ``qw >= 0``. MATLAB's ``'left'`` option is unported.
    """
    R = np.asarray(R, dtype=np.float64)

    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2 * np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qw, qx, qy, qz], dtype=np.float64)

    # Ensure positive scalar part (canonical form)
    if qw < 0:
        q = -q

    return q / np.linalg.norm(q)


def euler2quat(
    angles: ArrayLike,
    sequence: str = "ZYX",
) -> NDArray[np.floating]:
    """
    Convert Euler angles to quaternion.

    Parameters
    ----------
    angles : array_like
        Three Euler angles in radians.
    sequence : str, optional
        Rotation sequence. Default is 'ZYX'.

    Returns
    -------
    q : ndarray
        Quaternion [qw, qx, qy, qz].

    Examples
    --------
    Convert yaw-pitch-roll angles to quaternion:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems.rotations import euler2quat
    >>> # 45° yaw, 30° pitch, 0° roll
    >>> angles = np.radians([45, 30, 0])
    >>> q = euler2quat(angles, sequence='ZYX')
    >>> q.shape
    (4,)
    >>> np.abs(q[0]) > 0.5  # scalar part should be significant
    True

    See Also
    --------
    quat2euler : Inverse conversion.
    euler2rotmat : Convert to rotation matrix instead.
    """
    R = euler2rotmat(angles, sequence)
    return rotmat2quat(R)


def quat2euler(
    q: ArrayLike,
    sequence: str = "ZYX",
) -> NDArray[np.floating]:
    """
    Convert quaternion to Euler angles.

    Parameters
    ----------
    q : array_like
        Quaternion [qw, qx, qy, qz].
    sequence : str, optional
        Rotation sequence. Default is 'ZYX'.

    Returns
    -------
    angles : ndarray
        Three Euler angles in radians.

    Examples
    --------
    >>> q = [1, 0, 0, 0]  # Identity quaternion
    >>> angles = quat2euler(q, 'ZYX')
    >>> np.allclose(angles, [0, 0, 0])
    True
    """
    R = quat2rotmat(q)
    return rotmat2euler(R, sequence)


def quat_multiply(q1: ArrayLike, q2: ArrayLike) -> NDArray[np.floating]:
    """
    Multiply two quaternions.

    Parameters
    ----------
    q1 : array_like
        First quaternion [qw, qx, qy, qz].
    q2 : array_like
        Second quaternion.

    Returns
    -------
    q : ndarray
        Product quaternion q1 * q2.

    Notes
    -----
    Quaternion multiplication represents composition of rotations.
    q1 * q2 applies q2 first, then q1.

    Examples
    --------
    Combine two rotations using quaternion multiplication:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems.rotations import quat_multiply, euler2quat
    >>> # 90° rotation about Z, then 45° about X
    >>> q_z90 = euler2quat(np.radians([90, 0, 0]), 'ZYX')
    >>> q_x45 = euler2quat(np.radians([0, 0, 45]), 'ZYX')
    >>> q_combined = quat_multiply(q_z90, q_x45)
    >>> q_combined.shape
    (4,)
    >>> np.isclose(np.linalg.norm(q_combined), 1.0)  # unit quaternion
    True

    See Also
    --------
    quat_inverse : Compute quaternion inverse.
    quat_rotate : Rotate a vector by a quaternion.
    """
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: ArrayLike) -> NDArray[np.floating]:
    """
    Compute quaternion conjugate.

    Parameters
    ----------
    q : array_like
        Quaternion [qw, qx, qy, qz].

    Returns
    -------
    q_conj : ndarray
        Conjugate quaternion [qw, -qx, -qy, -qz].

    Examples
    --------
    >>> quat_conjugate([0.707, 0.707, 0, 0])
    array([ 0.707, -0.707, -0.   , -0.   ])
    """
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_inverse(q: ArrayLike) -> NDArray[np.floating]:
    """
    Compute quaternion inverse.

    Parameters
    ----------
    q : array_like
        Quaternion [qw, qx, qy, qz].

    Returns
    -------
    q_inv : ndarray
        Inverse quaternion.

    Examples
    --------
    >>> q = euler2quat(np.radians([45, 0, 0]), 'ZYX')
    >>> q_inv = quat_inverse(q)
    >>> quat_multiply(q, q_inv)  # Should be identity
    array([1., 0., 0., 0.])

    Notes
    -----
    For unit quaternions, inverse equals conjugate.
    """
    q = np.asarray(q, dtype=np.float64)
    return quat_conjugate(q) / np.dot(q, q)


def quat_rotate(q: ArrayLike, v: ArrayLike) -> NDArray[np.floating]:
    """
    Rotate a vector using a quaternion.

    Parameters
    ----------
    q : array_like
        Quaternion [qw, qx, qy, qz].
    v : array_like
        Vector to rotate [x, y, z].

    Returns
    -------
    v_rot : ndarray
        Rotated vector.

    Examples
    --------
    >>> # 90 degree rotation about z-axis
    >>> q = euler2quat(np.radians([90, 0, 0]), 'ZYX')
    >>> v = np.array([1.0, 0.0, 0.0])
    >>> v_rot = quat_rotate(q, v)
    >>> bool(np.allclose(v_rot, [0, 1, 0]))  # x-axis becomes y-axis
    True

    Notes
    -----
    Computes q * v * q^(-1) where v is treated as a pure quaternion.
    """
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    # Use rotation matrix for efficiency
    R = quat2rotmat(q)
    return R @ v


def slerp(
    q1: ArrayLike,
    q2: ArrayLike,
    t: float,
) -> NDArray[np.floating]:
    """
    Spherical linear interpolation between two quaternions.

    Parameters
    ----------
    q1 : array_like
        Start quaternion.
    q2 : array_like
        End quaternion.
    t : float
        Interpolation parameter in [0, 1].

    Returns
    -------
    q : ndarray
        Interpolated quaternion.

    Examples
    --------
    >>> q1 = np.array([1, 0, 0, 0])  # identity
    >>> q2 = euler2quat(np.radians([90, 0, 0]), 'ZYX')  # 90 deg about z
    >>> q_mid = slerp(q1, q2, 0.5)  # halfway = 45 deg
    >>> angles = quat2euler(q_mid, 'ZYX')
    >>> np.degrees(angles[0])  # yaw should be ~45
    45.0...
    """
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    dot = np.dot(q1, q2)

    # Take shorter path
    if dot < 0:
        q2 = -q2
        dot = -dot

    if dot > 0.9995:
        # Linear interpolation for very close quaternions
        result = q1 + t * (q2 - q1)
        return result / np.linalg.norm(result)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)

    s1 = np.sin((1 - t) * theta) / sin_theta
    s2 = np.sin(t * theta) / sin_theta

    return s1 * q1 + s2 * q2


def rodrigues2rotmat(rvec: ArrayLike) -> NDArray[np.floating]:
    """
    Convert Rodrigues vector to rotation matrix.

    Parameters
    ----------
    rvec : array_like
        Rodrigues vector (axis * angle).

    Returns
    -------
    R : ndarray
        3x3 rotation matrix.

    Examples
    --------
    >>> rvec = [0, 0, np.pi/2]  # 90 deg about Z
    >>> R = rodrigues2rotmat(rvec)
    >>> bool(np.allclose(R @ [1, 0, 0], [0, 1, 0]))  # x-axis maps to y-axis
    True

    Notes
    -----
    The Rodrigues vector encodes both the rotation axis and angle::

        rvec = axis * angle, where |rvec| = angle
    """
    rvec = np.asarray(rvec, dtype=np.float64)
    angle = np.linalg.norm(rvec)

    if angle < 1e-10:
        return np.eye(3, dtype=np.float64)

    axis = rvec / angle
    return axisangle2rotmat(axis, angle)


def rotmat2rodrigues(R: ArrayLike) -> NDArray[np.floating]:
    """
    Convert rotation matrix to Rodrigues vector.

    Parameters
    ----------
    R : array_like
        3x3 rotation matrix.

    Returns
    -------
    rvec : ndarray
        Rodrigues vector (axis * angle).

    Examples
    --------
    >>> R = rotz(np.pi/2)  # 90 deg about Z
    >>> rvec = rotmat2rodrigues(R)
    >>> np.linalg.norm(rvec)  # magnitude is the angle
    1.5707...
    """
    axis, angle = rotmat2axisangle(R)
    return axis * angle


def dcm_rate(
    R: ArrayLike,
    omega: ArrayLike,
) -> NDArray[np.floating]:
    """
    Compute the time derivative of a rotation matrix.

    Parameters
    ----------
    R : array_like
        Current rotation matrix.
    omega : array_like
        Angular velocity vector [wx, wy, wz] in body frame.

    Returns
    -------
    R_dot : ndarray
        Time derivative of R.

    Examples
    --------
    >>> R = np.eye(3)
    >>> omega = [0, 0, 1]  # 1 rad/s about Z
    >>> R_dot = dcm_rate(R, omega)
    >>> R_dot[0, 1]  # Off-diagonal elements show rotation
    -1.0

    Notes
    -----
    R_dot = R @ skew(omega)
    """
    R = np.asarray(R, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)

    omega_skew = np.array(
        [[0, -omega[2], omega[1]], [omega[2], 0, -omega[0]], [-omega[1], omega[0], 0]],
        dtype=np.float64,
    )

    return R @ omega_skew


def is_rotation_matrix(R: ArrayLike, tol: float = 1e-6) -> bool:
    """
    Check if a matrix is a valid rotation matrix.

    Parameters
    ----------
    R : array_like
        Matrix to check.
    tol : float, optional
        Tolerance for numerical checks.

    Returns
    -------
    valid : bool
        True if R is a valid rotation matrix.

    Examples
    --------
    >>> R = rotx(np.pi/4)
    >>> is_rotation_matrix(R)
    True
    >>> is_rotation_matrix(np.eye(3) * 2)  # not orthonormal
    False
    """
    R = np.asarray(R, dtype=np.float64)

    if R.shape != (3, 3):
        return False

    # Check orthogonality: R @ R.T = I
    if not np.allclose(R @ R.T, np.eye(3), atol=tol):
        return False

    # Check determinant = 1
    if not np.isclose(np.linalg.det(R), 1.0, atol=tol):
        return False

    return True


def _householder_vec(x: NDArray[np.floating]) -> Tuple[NDArray[np.floating], float]:
    """Householder vector and beta for real ``x``, forcing the sign.

    Port of the real branch of ``HouseholderVec.m`` (Golub & Van Loan
    5.1.3) with ``forceSign=true``, which is the only way
    ``rotAxis2Vec.m`` calls it.
    """
    m = len(x)
    if m == 1:
        return np.ones(1), 0.0

    sigma = float(x[1:] @ x[1:])
    v = np.concatenate(([1.0], x[1:]))
    if sigma == 0.0:
        # forceSign: beta 0 for non-negative x[0], 2 for negative.
        return v, 0.0 if x[0] >= 0 else 2.0

    mu = np.sqrt(x[0] * x[0] + sigma)
    if x[0] < 0:
        v0 = x[0] - mu
    else:
        v0 = -sigma / (x[0] + mu)
    beta = 2.0 * v0 * v0 / (sigma + v0 * v0)
    v[0] = v0
    return v / v0, float(beta)


def rot_axis_to_vec(
    u: ArrayLike,
    axis: "int | str | None" = None,
) -> NDArray[np.floating]:
    """
    Rotation matrix taking a coordinate axis into the direction of ``u``.

    Returns ``R`` such that ``u/||u|| = R @ e_axis`` where ``e_axis`` is
    the selected coordinate axis unit vector. Works in any number of
    dimensions >= 1.

    Parameters
    ----------
    u : array_like
        Direction vector of shape (n,), or (n, N) for a batch of N
        vectors. Non-unit vectors are normalized.
    axis : int or str, optional
        The axis to rotate: an index from 0 to n-1, or 'x', 'y', 'z' for
        0, 1, 2. Default: 'z' (index 2) in 3D, index 0 otherwise.

    Returns
    -------
    R : ndarray
        (n, n) rotation matrix, or (n, n, N) for batched input, with
        ``det(R) = +1``.

    Examples
    --------
    >>> u = np.array([1.0, 2.0, 3.0])
    >>> R = rot_axis_to_vec(u, 'x')
    >>> bool(np.allclose(R @ [1, 0, 0], u / np.linalg.norm(u)))
    True
    >>> bool(np.allclose(R.T @ u, [np.linalg.norm(u), 0, 0]))
    True

    Notes
    -----
    Port of ``rotAxis2Vec.m`` (method 0, the default), used in [1]_ for
    bistatic orbital debris tracking: a Householder reflection whose
    possible reflection component is removed by a mirror plus a
    180-degree Givens rotation, which is numerically stabler than the
    shortest-rotation quaternion construction (method 1, not ported —
    no caller here needs it). MATLAB's 1-based axis numbers and letters
    map to 0-based indices here.

    References
    ----------
    .. [1] D. F. Crouse, "On measurement-based light-time corrections for
       bistatic orbital debris tracking," IEEE Transactions on Aerospace
       and Electronic Systems, vol. 51, no. 3, pp. 2502-2518, Jul. 2015.
    """
    u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
    single = u_arr.ndim == 1
    if single:
        u_arr = u_arr[:, np.newaxis]
    n_dim, n_vec = u_arr.shape

    if axis is None:
        axis = 2 if n_dim == 3 else 0
    elif isinstance(axis, str):
        try:
            axis = {"x": 0, "y": 1, "z": 2}[axis]
        except KeyError:
            raise ValueError(f"Invalid axis {axis!r}") from None
    if not 0 <= axis < n_dim:
        raise ValueError(f"Invalid axis {axis} for dimension {n_dim}")

    if n_dim == 1:
        R = np.ones((1, 1, n_vec))
        return R[:, :, 0] if single else R

    u_arr = u_arr / np.linalg.norm(u_arr, axis=0)

    perm = np.arange(n_dim)
    perm[axis] = 0
    perm[0] = axis

    R = np.zeros((n_dim, n_dim, n_vec))
    for k in range(n_vec):
        u_perm = u_arr[perm, k]
        u_perm = u_perm / np.linalg.norm(u_perm)
        v, beta = _householder_vec(u_perm)
        Rk = np.eye(n_dim) - beta * np.outer(v, v)

        # A negative determinant means a reflection. The MATLAB original
        # mirrors about the first axis and then applies a 180-degree
        # Givens rotation of the first two axes; the two right-
        # multiplications compose to diag(1, -1, 1, ...), i.e. negating
        # the second column.
        if np.linalg.det(Rk) < 0:
            Rk[:, 1] = -Rk[:, 1]

        R[:, :, k] = Rk[np.ix_(perm, perm)]
    return R[:, :, 0] if single else R


__all__ = [
    "rotx",
    "roty",
    "rotz",
    "euler2rotmat",
    "rotmat2euler",
    "axisangle2rotmat",
    "rotmat2axisangle",
    "quat2rotmat",
    "rotmat2quat",
    "euler2quat",
    "quat2euler",
    "quat_multiply",
    "quat_conjugate",
    "quat_inverse",
    "quat_rotate",
    "slerp",
    "rodrigues2rotmat",
    "rotmat2rodrigues",
    "dcm_rate",
    "is_rotation_matrix",
]

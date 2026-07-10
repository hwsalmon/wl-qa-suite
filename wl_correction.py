#!/usr/bin/env python3
"""
Winston-Lutz BB Position Correction Module

Uses IEC 61217 coordinate system:
- X: Lateral (positive to patient's left)
- Y: Longitudinal (positive towards gantry / superior)
- Z: Vertical (positive up)

Finds the 3D BB position relative to the average radiation isocenter
using a minimax (Chebyshev) fit — the BB offset that minimizes the
*worst-case* 2D residual across all views — then reports the true
isocenter walk (max residual) after correcting for that static BB
offset.

A minimax fit is used instead of ordinary least squares because
"isocenter walk" is itself a worst-case (max) metric, not a mean one:
least squares minimizes the average squared error and can therefore
*increase* the single worst residual while improving the average,
which produced isocenter-walk numbers that were worse than the raw,
uncorrected offsets and did not match independent laser-based
isocenter measurements. Minimizing the max residual directly avoids
that failure mode and is the correct objective for this metric.
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class WLMeasurement:
    """A single Winston-Lutz measurement."""
    gantry_deg: float      # Gantry angle in degrees
    collimator_deg: float  # Collimator angle in degrees (not used in BB calc)
    couch_deg: float       # Couch/table angle in degrees
    du: float              # Measured offset in u direction (mm) - image column
    dv: float              # Measured offset in v direction (mm) - image row


@dataclass
class WLCorrectionResult:
    """Result of Winston-Lutz BB position correction."""
    bb_x: float            # BB X position (lateral) in mm
    bb_y: float            # BB Y position (longitudinal) in mm
    bb_z: float            # BB Z position (vertical) in mm
    bb_3d: float           # 3D magnitude of BB offset
    residuals_u: np.ndarray  # Residual u offsets after correction (mm)
    residuals_v: np.ndarray  # Residual v offsets after correction (mm)
    residuals_2d: np.ndarray  # 2D residuals (true isocenter error) (mm)
    mean_residual_2d: float   # Mean 2D residual (mm)
    max_residual_2d: float    # Max 2D residual = isocenter radius (mm)


def project_bb_to_imager(
    bb_xyz: np.ndarray,
    gantry_rad: float,
    couch_rad: float = 0.0
) -> Tuple[float, float]:
    """
    Project 3D BB position onto 2D imager plane.

    The BB is fixed to the couch. As the gantry rotates, different views
    of the BB are obtained. The projection follows IEC 61217 conventions.

    At G=0:   u = X,  v = Y  (beam from above, EPID below)
    At G=90:  u = Z,  v = Y  (beam from patient's left)
    At G=180: u = -X, v = Y  (beam from below, EPID above)
    At G=270: u = -Z, v = Y  (beam from patient's right)

    General formula:
        u = X * cos(G) + Z * sin(G)
        v = Y

    With couch rotation φ, the BB position rotates in the XY plane:
        X' = X * cos(φ) - Y * sin(φ)
        Y' = X * sin(φ) + Y * cos(φ)
        Z' = Z

    Parameters
    ----------
    bb_xyz : np.ndarray
        3D BB position [x, y, z] in room/IEC fixed coordinates (mm)
    gantry_rad : float
        Gantry angle in radians
    couch_rad : float
        Couch angle in radians (default 0)

    Returns
    -------
    Tuple[float, float]
        (du, dv) projection of BB onto imager plane (mm)
    """
    x, y, z = bb_xyz

    # Apply couch rotation (BB rotates with couch around Z axis)
    if couch_rad != 0:
        cos_c = np.cos(couch_rad)
        sin_c = np.sin(couch_rad)
        x_rot = x * cos_c - y * sin_c
        y_rot = x * sin_c + y * cos_c
        x, y = x_rot, y_rot
    # Z is unchanged by couch rotation

    # Project onto imager based on gantry angle
    cos_g = np.cos(gantry_rad)
    sin_g = np.sin(gantry_rad)

    du = x * cos_g + z * sin_g
    dv = y

    return du, dv


def _residuals_2d(
    bb_xyz: np.ndarray,
    measurements: List[WLMeasurement],
    use_couch_angles: bool = False
) -> np.ndarray:
    """
    2D residual magnitude at each measurement for a trial static BB position.

    Parameters
    ----------
    bb_xyz : np.ndarray
        Trial 3D BB position [x, y, z] in mm
    measurements : List[WLMeasurement]
        List of WL measurements with angles and measured offsets
    use_couch_angles : bool
        Whether to use couch angles from measurements (default False)

    Returns
    -------
    np.ndarray
        2D residual magnitude (mm) for each measurement
    """
    residuals = []
    for m in measurements:
        gantry_rad = np.radians(m.gantry_deg)
        couch_rad = np.radians(m.couch_deg) if use_couch_angles else 0.0
        pred_du, pred_dv = project_bb_to_imager(bb_xyz, gantry_rad, couch_rad)
        residuals.append(np.hypot(m.du - pred_du, m.dv - pred_dv))
    return np.array(residuals)


def find_bb_position(
    measurements: List[WLMeasurement],
    use_couch_angles: bool = False
) -> WLCorrectionResult:
    """
    Find the 3D BB position using a minimax (Chebyshev) fit — the static
    BB offset that minimizes the worst-case 2D residual across all views.

    Parameters
    ----------
    measurements : List[WLMeasurement]
        List of WL measurements with angles and measured offsets
    use_couch_angles : bool
        Whether to use couch angles (set False if couch was at 0 for all)

    Returns
    -------
    WLCorrectionResult
        BB position and corrected residuals
    """
    if len(measurements) < 2:
        raise ValueError("Need at least 2 measurements for BB position calculation")

    # Initial guess: BB at origin
    x0 = np.array([0.0, 0.0, 0.0])

    # Minimize the worst-case (max) 2D residual directly, since that is
    # the quantity reported as "isocenter walk".
    result = minimize(
        lambda xyz: float(np.max(_residuals_2d(xyz, measurements, use_couch_angles))),
        x0,
        method='Nelder-Mead',
        options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 5000},
    )

    bb_xyz = result.x
    bb_x, bb_y, bb_z = bb_xyz
    bb_3d = np.linalg.norm(bb_xyz)

    # Calculate residuals (true isocenter error after BB correction)
    residuals_u = []
    residuals_v = []

    for m in measurements:
        gantry_rad = np.radians(m.gantry_deg)
        couch_rad = np.radians(m.couch_deg) if use_couch_angles else 0.0

        pred_du, pred_dv = project_bb_to_imager(bb_xyz, gantry_rad, couch_rad)

        residuals_u.append(m.du - pred_du)
        residuals_v.append(m.dv - pred_dv)

    residuals_u = np.array(residuals_u)
    residuals_v = np.array(residuals_v)
    residuals_2d = np.sqrt(residuals_u**2 + residuals_v**2)

    return WLCorrectionResult(
        bb_x=bb_x,
        bb_y=bb_y,
        bb_z=bb_z,
        bb_3d=bb_3d,
        residuals_u=residuals_u,
        residuals_v=residuals_v,
        residuals_2d=residuals_2d,
        mean_residual_2d=float(np.mean(residuals_2d)),
        max_residual_2d=float(np.max(residuals_2d)),
    )


def correct_wl_measurements(
    gantry_angles: List[float],
    collimator_angles: List[float],
    couch_angles: List[float],
    du_offsets: List[float],
    dv_offsets: List[float],
    use_couch_angles: bool = False,
) -> WLCorrectionResult:
    """
    Convenience function to correct WL measurements from lists.

    Parameters
    ----------
    gantry_angles : List[float]
        Gantry angles in degrees
    collimator_angles : List[float]
        Collimator angles in degrees
    couch_angles : List[float]
        Couch/table angles in degrees
    du_offsets : List[float]
        Measured u offsets in mm
    dv_offsets : List[float]
        Measured v offsets in mm
    use_couch_angles : bool
        Whether to use couch angles in calculation

    Returns
    -------
    WLCorrectionResult
        BB position and corrected residuals
    """
    measurements = [
        WLMeasurement(g, c, t, du, dv)
        for g, c, t, du, dv in zip(
            gantry_angles, collimator_angles, couch_angles, du_offsets, dv_offsets
        )
    ]
    return find_bb_position(measurements, use_couch_angles)


# Example usage and testing
if __name__ == "__main__":
    # Test with sample data
    print("Winston-Lutz BB Position Correction Module")
    print("=" * 50)

    # Sample measurements (typical WL test - couch at 0 for all)
    # Note: The T### in filenames is often NOT the table angle
    measurements = [
        WLMeasurement(0, 0, 0, -0.48, 0.42),
        WLMeasurement(0, 45, 0, 0.03, -0.19),   # Couch=0, not 45
        WLMeasurement(0, 90, 0, -0.16, -1.00),  # Couch=0, not 90
        WLMeasurement(0, 270, 0, -1.26, -0.59), # Couch=0, not 270
        WLMeasurement(0, 315, 0, -0.90, -0.03), # Couch=0, not 315
        WLMeasurement(90, 0, 0, -1.06, -0.21),
        WLMeasurement(180, 0, 0, -0.34, -0.87),
        WLMeasurement(270, 180, 0, -0.16, -0.22),
    ]

    print("\nInput Measurements:")
    print(f"{'Gantry':>8} {'Coll':>8} {'Couch':>8} {'du':>8} {'dv':>8} {'2D':>8}")
    for m in measurements:
        d2d = np.sqrt(m.du**2 + m.dv**2)
        print(f"{m.gantry_deg:8.0f} {m.collimator_deg:8.0f} {m.couch_deg:8.0f} "
              f"{m.du:8.2f} {m.dv:8.2f} {d2d:8.2f}")

    # Find BB position (couch angles = 0 for all)
    result = find_bb_position(measurements, use_couch_angles=False)

    print("\n" + "=" * 50)
    print("BB Position (relative to average radiation isocenter):")
    print(f"  X (Lateral):      {result.bb_x:7.3f} mm")
    print(f"  Y (Longitudinal): {result.bb_y:7.3f} mm")
    print(f"  Z (Vertical):     {result.bb_z:7.3f} mm")
    print(f"  3D Magnitude:     {result.bb_3d:7.3f} mm")

    print("\n" + "=" * 50)
    print("Corrected Residuals (True Isocenter Error):")
    print(f"{'Gantry':>8} {'Coll':>8} {'Couch':>8} {'res_u':>8} {'res_v':>8} {'res_2D':>8}")
    for i, m in enumerate(measurements):
        print(f"{m.gantry_deg:8.0f} {m.collimator_deg:8.0f} {m.couch_deg:8.0f} "
              f"{result.residuals_u[i]:8.3f} {result.residuals_v[i]:8.3f} "
              f"{result.residuals_2d[i]:8.3f}")

    print("\n" + "=" * 50)
    print("Summary:")
    print(f"  Mean 2D Residual:     {result.mean_residual_2d:.3f} mm")
    print(f"  Max 2D Residual:      {result.max_residual_2d:.3f} mm")
    print(f"  Isocenter Walk:       {result.max_residual_2d:.3f} mm")

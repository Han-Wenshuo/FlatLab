import os
import numpy as np
import math
from scipy.interpolate import splprep, splev
from scipy.spatial.transform import Slerp, Rotation


def get_unique_filename(base_filename, extension=".png"):
    counter = 0
    filename = f"{base_filename}_{counter}{extension}"
    while os.path.exists(filename):
        counter += 1
        filename = f"{base_filename}_{counter}{extension}"

    return filename


def float_truncate(num):
    """
    Keep four decimal places.
    """
    result = math.trunc(num * 1e4) / 1e4

    return result


def dense_trajectory_points_generation(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    start_quat: np.ndarray = None,
    end_quat: np.ndarray = None,
    num_points: int = 50,
):
    """
    generate dense trajectory points for inverse kinematics control.
    """

    distance = np.linalg.norm(end_pos - start_pos)

    initial_sample_points_num = 5
    initial_sample_points = np.linspace(start_pos, end_pos, initial_sample_points_num)

    # ---- 2. Fit B-spline to sample points to generate smooth trajectory ----
    tck, u = splprep(initial_sample_points.T, s=0)  # B-spline fitting
    u_new = np.linspace(0, 1, num_points)  # Finer sampling
    interp_pos = np.array(splev(u_new, tck)).T  # Interpolated smooth trajectory

    if start_quat is not None and end_quat is not None:
        rotations = Rotation.from_quat(
            [start_quat, end_quat]
        )  # Convert quaternions to rotation objects
        slerp = Slerp([0, 1], rotations)  # Slerp interpolator
        interp_times = np.linspace(0, 1, num_points)  # Interpolation time points
        interp_rotations = slerp(
            interp_times
        ).as_quat()  # Interpolation result converted to quaternions
        print(interp_rotations.shape)

        return interp_pos, interp_rotations

    return interp_pos

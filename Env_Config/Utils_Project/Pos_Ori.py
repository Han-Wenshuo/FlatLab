# Pos_Ori.py
# -*- coding: utf-8 -*-

from typing import Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R

from typing import Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R


def euler_degrees_to_quaternion(
    roll_deg: float, pitch_deg: float, yaw_deg: float, order: str = "xyz"
) -> np.ndarray:

    # 1. Convert input degrees to radians
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    # 2. Create rotation object from Euler angles
    # Note: from_euler input angle order should match order string,
    # Your library default is 'xyz', so input is [roll, pitch, yaw]
    rotation = R.from_euler(order, [roll, pitch, yaw])

    # 3. Get SciPy default [x, y, z, w] format quaternion
    q_xyzw = rotation.as_quat()

    # 4. Rearrange to [w, x, y, z] format and return
    # q_xyzw[3] is w, q_xyzw[0] is x, q_xyzw[1] is y, q_xyzw[2] is z
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])


def quaternion_to_euler_degrees(
    quaternion: np.ndarray, order: str = "xyz"
) -> np.ndarray:
    """
    Quaternion -> Euler angles (degrees)
    Args:
        quaternion: np.ndarray(4,), format [x, y, z, w]
        order: Euler angle order, default 'xyz'
    Returns:
        Euler angles (degrees) np.ndarray(3,)
    """
    rotation = R.from_quat(np.asarray(quaternion))
    euler_deg = rotation.as_euler(order, degrees=True)
    return euler_deg


def quaternion_to_euler_degrees2(
    quaternion: np.ndarray, order: str = "xyz", input_format: str = "xyzw"
) -> np.ndarray:

    q = np.asarray(quaternion, dtype=float)
    if input_format == "wxyz":
        # Rearrange to [x, y, z, w] expected by scipy
        q = np.array([q[1], q[2], q[3], q[0]])

    rotation = R.from_quat(q)
    euler_deg = rotation.as_euler(order, degrees=True)
    return euler_deg


def normalize_euler_degrees(euler_deg: np.ndarray) -> np.ndarray:
    """
    Normalize Euler angles (degrees) to [-180, 180] range to reduce jumping
    Args:
        euler_deg: Euler angles (degrees) np.ndarray(3,)
    Returns:
        Normalized Euler angles (degrees) np.ndarray(3,)
    """
    e = np.asarray(euler_deg, dtype=float)
    return (e + 180.0) % 360.0 - 180.0


def world_contact_to_local(
    contact_world: np.ndarray,
    initial_board_position: np.ndarray,
    initial_board_euler: np.ndarray,
    order: str = "xyz",
) -> np.ndarray:

    R_B0 = R.from_euler(order, np.radians(initial_board_euler))
    local = R_B0.as_matrix().T @ (
        np.asarray(contact_world) - np.asarray(initial_board_position)
    )
    return local


def local_to_world_contact(
    local: np.ndarray,
    current_board_position: np.ndarray,
    current_board_euler: np.ndarray,
    order: str = "xyz",
) -> np.ndarray:

    R_Bc = R.from_euler(order, np.radians(current_board_euler))
    p_world = R_Bc.as_matrix() @ np.asarray(local) + np.asarray(current_board_position)
    return p_world


def calculate_contact_point_and_orientation(
    local: np.ndarray,
    initial_gripper_orientation_euler: np.ndarray,  # Initial gripper Euler angles [roll, pitch, yaw], unit: degrees
    current_board_position: np.ndarray,
    current_board_euler: np.ndarray,  # Current board Euler angles [roll, pitch, yaw], unit: degrees
    initial_board_euler: np.ndarray = np.array([0.0, 0.0, 0.0]),
    order: str = "xyz",
    normalize_angles: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:

    # Initial and current board rotation
    R_B0 = R.from_euler(order, np.radians(initial_board_euler))
    R_Bc = R.from_euler(order, np.radians(current_board_euler))

    # Board relative rotation
    R_delta = R_Bc * R_B0.inv()

    # New contact point world coordinates
    new_contact_world = R_Bc.as_matrix() @ np.asarray(local) + np.asarray(
        current_board_position
    )

    # Gripper new pose
    R_G0 = R.from_euler(order, np.radians(initial_gripper_orientation_euler))
    R_Gc = R_delta * R_G0
    new_gripper_euler = R_Gc.as_euler(order, degrees=True)

    if normalize_angles:
        new_gripper_euler = normalize_euler_degrees(new_gripper_euler)

    return new_contact_world, new_gripper_euler


# Use this
def calculate_target_from_world_contact(
    contact_world_init: np.ndarray,  # Initial contact point world coordinates measured with cube
    initial_board_position: np.ndarray,  # Initial board position
    initial_board_euler: np.ndarray,
    initial_gripper_orientation_euler: np.ndarray,
    current_board_position: np.ndarray,  # Current board position
    current_board_euler: np.ndarray,
    order: str = "xyz",
    normalize_angles: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:

    local = world_contact_to_local(
        contact_world=contact_world_init,
        initial_board_position=initial_board_position,
        initial_board_euler=initial_board_euler,
        order=order,
    )

    target_position, target_orientation = calculate_contact_point_and_orientation(
        local=local,
        initial_gripper_orientation_euler=initial_gripper_orientation_euler,
        current_board_position=current_board_position,
        current_board_euler=current_board_euler,
        initial_board_euler=initial_board_euler,
        order=order,
        normalize_angles=normalize_angles,
    )

    return target_position, target_orientation


def apply_incremental_euler(
    current_euler_deg: np.ndarray,
    delta_euler_deg: np.ndarray,
    order: str = "xyz",
    frame: str = "world",
    normalize_angles: bool = True,
) -> np.ndarray:

    # Construct current pose rotation
    R_cur = R.from_euler(
        order, np.asarray(current_euler_deg, dtype=float), degrees=True
    )

    f = str(frame).lower()
    if f in (
        "world",
        "global",
        "extrinsic",
        "outer",
        "local",
        "body",
        "intrinsic",
        "inner",
    ):
        # Traditional Euler increment mode: keep compatibility
        R_inc = R.from_euler(
            order, np.asarray(delta_euler_deg, dtype=float), degrees=True
        )

        if f in ("world", "global", "extrinsic", "outer"):
            # Extrinsic: apply increment first, then current -> left multiply
            R_new = R_inc * R_cur
        else:
            # Intrinsic: current first, then increment -> right multiply
            R_new = R_cur * R_inc

    elif f in ("tilt", "table"):
        # Table tilt mode:
        # - Assume table normal is world +Z

        delta = np.asarray(delta_euler_deg, dtype=float).reshape(-1)
        if delta.size < 2:
            raise ValueError(
                "In frame='tilt' mode, delta_euler_deg needs at least 2 components: [tilt_angle_deg, inplane_dir_deg]"
            )

        tilt_angle_deg = float(delta[0])  # Tilt angle
        inplane_dir_deg = float(delta[1])  # Azimuth angle on table

        n = np.array([0.0, 0.0, 1.0], dtype=float)

        theta = np.deg2rad(inplane_dir_deg)
        d = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
        dn = np.linalg.norm(d)
        if dn < 1e-6:
            # Direction close to zero, degenerate to X axis
            d = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            d /= dn

        # This way, rotating will "tilt" normal n towards d.
        axis = np.cross(d, n)
        an = np.linalg.norm(axis)
        if an < 1e-6:
            axis = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            axis /= an

        R_inc = R.from_rotvec(np.deg2rad(tilt_angle_deg) * axis)
        R_new = R_inc * R_cur

    else:
        raise ValueError(
            f"frame must be 'world' / 'local' or 'tilt'/'table', received: {frame}"
        )

    new_euler_deg = R_new.as_euler(order, degrees=True)

    if normalize_angles:
        new_euler_deg = normalize_euler_degrees(new_euler_deg)

    return new_euler_deg


def _quat_angle_error_deg(q_cur, q_goal):
    """
    Calculate minimum rotation angle (degrees) from current quaternion to target quaternion
    q_* format: [x, y, z, w]
    """
    R_cur = R.from_quat(np.asarray(q_cur, dtype=float))
    R_goal = R.from_quat(np.asarray(q_goal, dtype=float))
    R_err = R_goal * R_cur.inv()
    angle_rad = np.linalg.norm(R_err.as_rotvec())
    return np.degrees(angle_rad)


def get_xy_move_from_angle(angle_deg: float, distance: float) -> Tuple[float, float]:

    # 1. Convert input degrees to radians, as np.cos/sin need radians
    angle_rad = np.radians(angle_deg)

    # 2. Calculate x and y components using trigonometric functions
    delta_x = distance * np.cos(angle_rad)
    delta_y = distance * np.sin(angle_rad)

    return (delta_x, delta_y)


def get_y_move_from_angle(angle_deg: float, x_move: float) -> float:

    angle_rad = np.deg2rad(angle_deg)  # Angle to radians
    y_move = np.tan(angle_rad) * x_move
    return y_move


__all__ = [
    "euler_degrees_to_quaternion",
    "quaternion_to_euler_degrees",
    "quaternion_to_euler_degrees2",
    "normalize_euler_degrees",
    "world_contact_to_local",
    "local_to_world_contact",
    "calculate_contact_point_and_orientation",
    "calculate_target_from_world_contact",
    "apply_incremental_euler",
    "_quat_angle_error_deg",
    "get_xy_move_from_angle",
    "get_y_move_from_angle",
]
